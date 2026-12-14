import argparse
import os
import sys
import time
from datetime import date
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.append(str(PROJECT_DIR))

import numpy as np
import pandas as pd
import torch
import xarray as xr
from lightning.fabric import Fabric
from torch.utils.data import DataLoader
from tqdm import tqdm

import eval as base_eval
from vistacast import config, criterion, dataset, masks


DAILY_STEPS = config.N_STEPS - 1
WINDOWS = ((14, 28), (28, 42))
PERIODS = ("week3-4", "week5-6")
BIWEEKLY_STEPS = WINDOWS[-1][1]
BATCH_SIZE = int(os.environ.get("EVAL_BATCH_SIZE", "4"))
NUM_WORKERS = int(os.environ.get("EVAL_NUM_WORKERS", "4"))


def build_loader(eval_years, n_steps, device, fabric=None):
    eval_dataset = dataset.S2SObsDatasetWb2(
        years=sorted(eval_years),
        n_step=n_steps,
        lead_time=1,
        surface_vars=config.SURFACE_PARAMS,
        atmo_vars=None,
        is_normalized=False,
        first_init_date=date(min(eval_years), 1, 1),
    )
    total_size = len(eval_dataset)
    eval_subset, start, end = base_eval.shard_dataset(
        eval_dataset, total_size, fabric=fabric
    )
    loader = DataLoader(
        eval_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=device.type == "cuda",
        num_workers=NUM_WORKERS,
        drop_last=False,
        persistent_workers=NUM_WORKERS > 0,
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
    )
    return eval_dataset, loader, total_size, (start, end)


def validate_inputs(climatology, eval_dataset, eval_years, n_steps):
    channel_names = config.ATMOSPHERIC_CHANNELS + config.SURFACE_PARAMS
    clim_ds = climatology.dataset
    coord = climatology._coord_name()

    spatial_shape = (clim_ds.sizes.get("latitude"), clim_ds.sizes.get("longitude"))
    if spatial_shape != tuple(config.RESOLUTION):
        raise ValueError(
            f"Climatology spatial shape {spatial_shape} does not match {config.RESOLUTION}"
        )
    climatology_days = set(np.asarray(clim_ds[coord].values).astype(int).tolist())
    if not set(range(1, 366)).issubset(climatology_days):
        raise ValueError(f"Climatology coordinate '{coord}' must contain days 1..365")

    sample = climatology.get(
        channel_names,
        [pd.Timestamp(min(eval_years), 1, 1)],
        step_idx=0,
        statistic="mean",
        device=torch.device("cpu"),
    )
    expected_shape = (1, len(channel_names), *config.RESOLUTION)
    if tuple(sample.shape) != expected_shape:
        raise ValueError(
            f"Climatology channel shape {tuple(sample.shape)} does not match {expected_shape}"
        )

    with xr.open_dataset(eval_dataset.file_paths[0], engine="zarr", chunks={}) as era5_ds:
        for coord_name in ("latitude", "longitude"):
            if not np.allclose(
                np.asarray(clim_ds[coord_name].values),
                np.asarray(era5_ds[coord_name].values),
            ):
                raise ValueError(
                    f"Climatology {coord_name} coordinates do not match the ERA5 grid"
                )

    timestamps = np.asarray(eval_dataset.timestamps, dtype="datetime64[D]")
    if len(timestamps) < n_steps + 1 or np.any(np.diff(timestamps).astype(int) != 1):
        raise ValueError("Evaluation ERA5 dates are incomplete or not daily-contiguous")
    if not eval_dataset.current_indices:
        raise ValueError("No evaluation initializations are available")

    first_idx = eval_dataset.current_indices[0]
    last_idx = eval_dataset.current_indices[-1]
    first_init = pd.Timestamp(timestamps[first_idx]).date()
    last_init = pd.Timestamp(timestamps[last_idx]).date()
    last_target = pd.Timestamp(timestamps[last_idx + n_steps]).date()
    return first_init, last_init, last_target


def metric_state(channel_names, device):
    valid_mask = masks.get_channel_valid_mask(channel_names)
    if valid_mask is not None:
        valid_mask = torch.from_numpy(valid_mask).to(device=device, dtype=torch.float32)
    context = {
        "predicted_target_indices": list(range(len(channel_names))),
        "predicted_channel_names": channel_names,
        "eval_channel_names": channel_names,
    }
    return context, {"metric_valid_mask": valid_mask}


class ClimatologyMetricAccumulator:
    def __init__(self, context, metrics, state, device):
        self.metrics = tuple(metrics)
        self.batched_metrics = tuple(
            name for name in self.metrics if name in {"ssim", "sdiv", "sres"}
        )
        base_metrics = tuple(name for name in self.metrics if name not in self.batched_metrics)
        self.base = base_eval.DeterministicMetricAccumulator(
            context, base_metrics, state, device
        )
        self.valid_mask = state["metric_valid_mask"]
        self.n_channels = len(context["eval_channel_names"])
        self.ssim = criterion.MS_SSIM() if "ssim" in self.batched_metrics else None
        self.spectral = (
            criterion.SpectralDiv()
            if any(name in self.batched_metrics for name in ("sdiv", "sres"))
            else None
        )
        self.sums = {
            name: torch.zeros(
                (DAILY_STEPS, self.n_channels), device=device, dtype=torch.float64
            )
            for name in self.batched_metrics
        }
        self.counts = {name: torch.zeros_like(values) for name, values in self.sums.items()}

    def update(self, step_idx, timestamps, predictions, targets):
        self.base.update(step_idx, timestamps, predictions, targets)
        if not self.batched_metrics:
            return

        predictions = masks.mask_torch_values(predictions, self.valid_mask)
        targets = masks.mask_torch_values(targets, self.valid_mask)
        batch_size = predictions.size(0)
        shape = (batch_size * self.n_channels, 1, *config.RESOLUTION)

        if "ssim" in self.batched_metrics:
            values = self.ssim.sample_values(
                predictions.reshape(shape).squeeze(1),
                targets.reshape(shape).squeeze(1),
            ).reshape(batch_size, self.n_channels)
            self.sums["ssim"][step_idx] += (
                torch.nanmean(values, dim=0).to(torch.float64) * batch_size
            )
            self.counts["ssim"][step_idx] += batch_size

        if self.spectral is None:
            return
        pred_spectrum = self.spectral._spectrum(predictions.reshape(shape))
        target_spectrum = self.spectral._spectrum(targets.reshape(shape))

        if "sdiv" in self.batched_metrics:
            ratio = target_spectrum / pred_spectrum.clamp_min(1e-12)
            values = torch.nansum(
                target_spectrum * torch.log(torch.clamp(ratio, min=1e-9)), dim=1
            ).reshape(batch_size, self.n_channels)
            self.sums["sdiv"][step_idx] += torch.nanmean(values, dim=0).to(torch.float64) * batch_size
            self.counts["sdiv"][step_idx] += batch_size

        if "sres" in self.batched_metrics:
            values = torch.sqrt(
                torch.nanmean(torch.square(pred_spectrum - target_spectrum), dim=1)
            ).reshape(batch_size, self.n_channels)
            self.sums["sres"][step_idx] += torch.nanmean(values, dim=0).to(torch.float64) * batch_size
            self.counts["sres"][step_idx] += batch_size

    def reduce(self, fabric=None):
        self.base.reduce(fabric)
        if fabric is None:
            return
        for name in self.batched_metrics:
            self.sums[name] = fabric.all_reduce(self.sums[name], reduce_op="sum")
            self.counts[name] = fabric.all_reduce(self.counts[name], reduce_op="sum")

    def finalize(self):
        results = self.base.finalize()
        for name in self.batched_metrics:
            values = torch.full_like(self.sums[name], torch.nan)
            valid = self.counts[name] > 0
            values[valid] = self.sums[name][valid] / self.counts[name][valid]
            results[name] = values.cpu().numpy()
        return results


def evaluate_daily(loader, channel_names, climatology, metrics, device, fabric=None):
    context, state = metric_state(channel_names, device)
    accumulated_metrics = tuple(name for name in metrics if name != "acc")
    accumulator = ClimatologyMetricAccumulator(
        context, accumulated_metrics, state, device
    )

    with torch.inference_mode():
        for timestamps, _, truth_y in tqdm(
            loader,
            total=len(loader),
            disable=fabric is not None and fabric.global_rank != 0,
        ):
            for step_idx in range(DAILY_STEPS):
                predictions = climatology.get(
                    channel_names,
                    timestamps,
                    step_idx,
                    "mean",
                    device=device,
                )
                targets = truth_y[:, step_idx].to(device, non_blocking=True)
                accumulator.update(step_idx, timestamps, predictions, targets)

    accumulator.reduce(fabric)
    accumulated_results = accumulator.finalize()
    return {
        name: (
            np.zeros((DAILY_STEPS, len(channel_names)), dtype=np.float64)
            if name == "acc"
            else accumulated_results[name]
        )
        for name in metrics
    }


def evaluate_biweekly(loader, channel_names, climatology, device, fabric=None):
    _, state = metric_state(channel_names, device)
    valid_mask = state["metric_valid_mask"]
    lat_weights = criterion.RMSE().weights
    target_indices = torch.arange(len(channel_names), device=device)
    sum_squared_error = torch.zeros(
        (len(WINDOWS), len(channel_names)), device=device, dtype=torch.float64
    )
    valid_count = torch.zeros_like(sum_squared_error)

    with torch.inference_mode():
        for timestamps, _, truth_y in tqdm(
            loader,
            total=len(loader),
            disable=fabric is not None and fabric.global_rank != 0,
        ):
            shape = (truth_y.size(0), len(channel_names), *config.RESOLUTION)
            prediction_sum = torch.zeros(shape, device=device, dtype=torch.float32)
            target_sum = torch.zeros_like(prediction_sum)
            window_idx = 0

            for step_idx in range(BIWEEKLY_STEPS):
                if step_idx < WINDOWS[0][0]:
                    continue

                predictions = climatology.get(
                    channel_names,
                    timestamps,
                    step_idx,
                    "mean",
                    device=device,
                )
                targets = truth_y[:, step_idx].to(device, non_blocking=True)
                prediction_sum += predictions
                target_sum += targets

                start, end = WINDOWS[window_idx]
                if step_idx + 1 == end:
                    predictions_mean = prediction_sum / (end - start)
                    targets_mean = target_sum / (end - start)
                    squared_error = (predictions_mean - targets_mean).to(torch.float64).pow(2)
                    base_eval.accumulate_metric(
                        metric_sum=sum_squared_error,
                        valid_count=valid_count,
                        step_idx=window_idx,
                        target_indices=target_indices,
                        values=base_eval.apply_latitude_weights(squared_error, lat_weights),
                        valid_mask=valid_mask,
                        weights=lat_weights,
                    )
                    prediction_sum.zero_()
                    target_sum.zero_()
                    window_idx += 1

    return base_eval.reduce_metric(
        sum_squared_error,
        valid_count,
        reduction="rmse",
        fabric=fabric,
    )


def save_results(daily_results, biweekly_rmse, channel_names):
    eval_dir = Path("logs/climatology/eval")
    eval_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []

    for metric_name, values in daily_results.items():
        output_path = eval_dir / f"{metric_name}_climatology.csv"
        pd.DataFrame(values, columns=channel_names).to_csv(output_path, index=False)
        output_paths.append(output_path)

    biweekly_path = eval_dir / "rmse_biweekly_climatology.csv"
    biweekly = pd.DataFrame(biweekly_rmse, columns=channel_names)
    biweekly.insert(0, "period", PERIODS)
    biweekly.to_csv(biweekly_path, index=False)
    output_paths.append(biweekly_path)
    return output_paths


def run_eval(args, fabric=None):
    device = fabric.device if fabric is not None else config.device
    metrics = base_eval.resolve_metrics(args.metrics)
    channel_names = config.ATMOSPHERIC_CHANNELS + config.SURFACE_PARAMS
    climatology = criterion.DailyClimatology()

    daily_dataset, daily_loader, daily_size, daily_range = build_loader(
        args.eval_years, DAILY_STEPS, device, fabric=fabric
    )
    first_init, last_init, last_target = validate_inputs(
        climatology, daily_dataset, args.eval_years, DAILY_STEPS
    )
    if args.eval_years == [2022] and (daily_size != 321 or last_init != date(2022, 11, 17)):
        raise ValueError(
            f"Expected 321 daily initializations through 2022-11-17, got {daily_size} through {last_init}"
        )

    base_eval.log(f"Climatology: {climatology.path}", fabric=fabric)
    base_eval.log(
        f"Daily evaluation: {daily_size} initializations, {first_init} to {last_init}, "
        f"last target {last_target}, rank slice {daily_range[0]}:{daily_range[1]}, "
        f"metrics={', '.join(metrics)}",
        fabric=fabric,
    )
    start_time = time.time()
    daily_results = evaluate_daily(
        daily_loader, channel_names, climatology, metrics, device, fabric=fabric
    )

    biweekly_dataset, biweekly_loader, biweekly_size, biweekly_range = build_loader(
        args.eval_years, BIWEEKLY_STEPS, device, fabric=fabric
    )
    first_init, last_init, last_target = validate_inputs(
        climatology, biweekly_dataset, args.eval_years, BIWEEKLY_STEPS
    )
    if args.eval_years == [2022] and (biweekly_size != 323 or last_init != date(2022, 11, 19)):
        raise ValueError(
            f"Expected 323 biweekly initializations through 2022-11-19, got {biweekly_size} through {last_init}"
        )
    base_eval.log(
        f"Biweekly evaluation: {biweekly_size} initializations, {first_init} to {last_init}, "
        f"last target {last_target}, rank slice {biweekly_range[0]}:{biweekly_range[1]}",
        fabric=fabric,
    )
    biweekly_rmse = evaluate_biweekly(
        biweekly_loader, channel_names, climatology, device, fabric=fabric
    )

    if fabric is None or fabric.global_rank == 0:
        output_paths = save_results(daily_results, biweekly_rmse, channel_names)
        base_eval.log(
            f"Climatology evaluation completed in {(time.time() - start_time) / 60.0:.2f} min. "
            f"Saved: {', '.join(str(path) for path in output_paths)}",
            fabric=fabric,
        )
    if fabric is not None:
        fabric.barrier()


def main(args):
    devices = args.devices if args.devices == "auto" else int(args.devices)
    if devices == "auto" or devices > 1:
        fabric = Fabric(accelerator=args.accelerator, devices=devices, strategy="ddp")
        fabric.launch()
        run_eval(args, fabric=fabric)
        return
    run_eval(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_years", nargs="+", type=int, required=True)
    parser.add_argument("--metrics", nargs="+", default=["all"])
    parser.add_argument("--devices", default="1")
    parser.add_argument("--accelerator", default="auto")
    main(parser.parse_args())
