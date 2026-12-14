import argparse
import os
import sys
import time
import warnings
from datetime import date
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.append(str(PROJECT_DIR))

import pandas as pd
import torch
from lightning.fabric import Fabric
import lightning.pytorch as pl
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from vistacast import config, criterion, dataset, masks, model, utils

"""
Example usage:
    1) `python eval/eval.py --model_name vistacast_base_1.5deg --eval_years 2022 --version_num 35 --devices 8`
"""

pl.seed_everything(3407)
warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision('high')


EVAL_STEPS = config.N_STEPS - 1
DEFAULT_EVAL_BATCH_SIZE = int(os.environ.get("EVAL_BATCH_SIZE", "2"))
DEFAULT_EVAL_NUM_WORKERS = int(os.environ.get("EVAL_NUM_WORKERS", "0"))
DETERMINISTIC_METRICS = ("rmse", "bias", "acc", "ssim", "sdiv", "sres")
METRIC_GROUPS = {
    "deterministic": ("rmse", "bias", "acc", "ssim"),
    "physics": ("sdiv", "sres"),
    "chaosbench": DETERMINISTIC_METRICS,
    "all": DETERMINISTIC_METRICS,
}


def log(message, fabric=None):
    if fabric is None or fabric.global_rank == 0:
        print(message)


def resolve_metrics(metrics, available=DETERMINISTIC_METRICS, groups=METRIC_GROUPS):
    selected = []
    for metric in metrics or ("rmse",):
        key = metric.lower()
        expanded = groups.get(key, (key,))
        for name in expanded:
            if name not in available:
                raise ValueError(f"Unknown metric '{metric}'. Available metrics: {available}; groups: {tuple(groups)}")
            if name not in selected:
                selected.append(name)
    return tuple(selected)


def load_eval_context(args, device):
    base_model_name = config.get_base_model_name(args.model_name)
    resolved_model_name = config.qualify_model_name(base_model_name)
    log_dir = Path("logs") / resolved_model_name
    checkpoint_dir = log_dir / f"lightning_logs/version_{args.version_num}/checkpoints"
    ckpt_filepath = utils.select_eval_checkpoint(checkpoint_dir)
    print(f"Evaluation checkpoint: {ckpt_filepath}")

    eval_model = model.VistaCastDeterministic.load_from_checkpoint(ckpt_filepath).to(device).set_inference_year()
    eval_model.eval()

    eval_channel_names = config.ATMOSPHERIC_CHANNELS + config.SURFACE_PARAMS
    predicted_channel_names = list(eval_model.channel_names)
    missing_eval_channels = [name for name in predicted_channel_names if name not in eval_channel_names]
    if missing_eval_channels:
        raise ValueError(
            f"Predicted channels are missing from the evaluation schema: {missing_eval_channels}"
        )

    return {
        "resolved_model_name": resolved_model_name,
        "log_dir": log_dir,
        "checkpoint": str(ckpt_filepath),
        "model": eval_model,
        "atmo_vars": list(eval_model.atmo_vars),
        "surface_vars": list(eval_model.surface_vars),
        "predicted_channel_names": predicted_channel_names,
        "predicted_target_indices": [eval_channel_names.index(name) for name in predicted_channel_names],
        "eval_channel_names": eval_channel_names,
    }


def shard_dataset(base_dataset, total_size, fabric=None):
    if fabric is None:
        return Subset(base_dataset, range(total_size)), 0, total_size

    start = total_size * fabric.global_rank // fabric.world_size
    end = total_size * (fabric.global_rank + 1) // fabric.world_size
    return Subset(base_dataset, range(start, end)), start, end


def build_eval_loaders(context, args, device, fabric=None, n_steps=EVAL_STEPS):
    eval_years = sorted(args.eval_years)
    first_init_date = date(eval_years[0], 1, 1)
    dataloader_kwargs = {
        "batch_size": DEFAULT_EVAL_BATCH_SIZE,
        "shuffle": False,
        "pin_memory": device.type == "cuda",
        "num_workers": DEFAULT_EVAL_NUM_WORKERS,
        "drop_last": False,
    }
    if DEFAULT_EVAL_NUM_WORKERS > 0:
        dataloader_kwargs["persistent_workers"] = True
        dataloader_kwargs["prefetch_factor"] = context["model"].model_args["prefetch_factor"]

    input_dataset = dataset.S2SObsDatasetWb2(
        years=eval_years,
        n_step=1,
        lead_time=1,
        surface_vars=context["surface_vars"],
        is_normalized=True,
        atmo_vars=context["atmo_vars"],
        first_init_date=first_init_date,
    )
    output_dataset = dataset.S2SObsDatasetWb2(
        years=eval_years,
        n_step=n_steps,
        lead_time=1,
        surface_vars=config.SURFACE_PARAMS,
        is_normalized=False,
        atmo_vars=None,
        first_init_date=first_init_date,
    )
    total_size = min(len(input_dataset), len(output_dataset))
    input_subset, start, end = shard_dataset(input_dataset, total_size, fabric=fabric)
    output_subset, _, _ = shard_dataset(output_dataset, total_size, fabric=fabric)
    return {
        "total_size": total_size,
        "local_range": (start, end),
        "input_loader": DataLoader(input_subset, **dataloader_kwargs),
        "output_loader": DataLoader(output_subset, **dataloader_kwargs),
    }


def build_normalization_state(context, device):
    pred_mean, pred_std = utils.get_channel_denormalization_stats(context["predicted_channel_names"])
    valid_mask = masks.get_channel_valid_mask(context["predicted_channel_names"])
    state = {
        "pred_mean": torch.from_numpy(pred_mean).to(device=device, dtype=torch.float32),
        "pred_std": torch.from_numpy(pred_std).to(device=device, dtype=torch.float32),
        "metric_valid_mask": None,
    }
    if valid_mask is not None:
        state["metric_valid_mask"] = torch.from_numpy(valid_mask).to(device=device, dtype=torch.float32)
    return state


def sanitize_predictions(preds, fabric=None):
    if torch.isnan(preds).any():
        nan_count = torch.isnan(preds).sum().item()
        total_count = preds.numel()
        log(f"Warning: NaN values found in predictions ({nan_count} / {total_count}); replacing with zeros.", fabric=fabric)
        preds = torch.nan_to_num(preds, nan=0.0)
    return preds


def apply_latitude_weights(values, weights):
    if weights is None:
        return values

    weights = weights.to(device=values.device, dtype=values.dtype)
    weights = weights.view(*([1] * (values.ndim - weights.ndim)), *weights.shape)
    return weights.size(-2) * (weights / torch.sum(weights)) * values


def accumulate_metric(
    metric_sum,
    valid_count,
    step_idx,
    target_indices,
    values,
    valid_mask=None,
    weights=None,
):
    step_sum, step_count = criterion.masked_sum_count(
        values.to(torch.float64), valid_mask, dim=(0, 2, 3), weights=weights
    )
    metric_sum[step_idx, target_indices] += step_sum
    valid_count[step_idx, target_indices] += step_count


class DeterministicMetricAccumulator:
    def __init__(self, context, metrics, normalization_state, device):
        self.metrics = tuple(metrics)
        self.device = device
        self.target_indices = torch.tensor(context["predicted_target_indices"], device=device, dtype=torch.long)
        self.channel_names = context["predicted_channel_names"]
        self.eval_channel_names = context["eval_channel_names"]
        self.valid_mask = normalization_state["metric_valid_mask"]
        self.lat_weights = criterion.RMSE().weights
        shape = (EVAL_STEPS, len(self.eval_channel_names))
        self.sums = {}
        self.counts = {}
        for name in ("rmse", "bias"):
            if name in self.metrics:
                self.sums[name] = torch.zeros(shape, device=device, dtype=torch.float64)
                self.counts[name] = torch.zeros(shape, device=device, dtype=torch.float64)
        if "acc" in self.metrics:
            self.sums["acc_num"] = torch.zeros(shape, device=device, dtype=torch.float64)
            self.sums["acc_pred2"] = torch.zeros(shape, device=device, dtype=torch.float64)
            self.sums["acc_targ2"] = torch.zeros(shape, device=device, dtype=torch.float64)
            self.climatology = criterion.DailyClimatology()
        else:
            self.climatology = None
        self.direct_metrics = {}
        for name, cls in (("ssim", criterion.MS_SSIM), ("sdiv", criterion.SpectralDiv), ("sres", criterion.SpectralRes)):
            if name in self.metrics:
                self.direct_metrics[name] = cls()
                self.sums[name] = torch.zeros(shape, device=device, dtype=torch.float64)
                self.counts[name] = torch.zeros(shape, device=device, dtype=torch.float64)

    def _accumulate(self, name, step_idx, values):
        step_sum, step_count = criterion.masked_sum_count(
            values.to(torch.float64), self.valid_mask, dim=(0, 2, 3), weights=self.lat_weights
        )
        self.sums[name][step_idx, self.target_indices] += step_sum
        self.counts[name][step_idx, self.target_indices] += step_count

    def _accumulate_acc(self, step_idx, timestamps, predictions, targets):
        climatology = self.climatology.get(
            self.channel_names,
            timestamps,
            step_idx,
            "mean",
            device=self.device,
            dtype=predictions.dtype,
        )
        pred_anom = predictions - climatology
        target_anom = targets - climatology
        pred_anom = masks.mask_torch_values(pred_anom, self.valid_mask)
        target_anom = masks.mask_torch_values(target_anom, self.valid_mask)
        valid = torch.isfinite(pred_anom) & torch.isfinite(target_anom)
        pred_anom = torch.where(valid, pred_anom, torch.zeros_like(pred_anom))
        target_anom = torch.where(valid, target_anom, torch.zeros_like(target_anom))
        dims = (0, 2, 3)
        cross = apply_latitude_weights(pred_anom * target_anom, self.lat_weights)
        pred_energy = apply_latitude_weights(pred_anom.square(), self.lat_weights)
        target_energy = apply_latitude_weights(target_anom.square(), self.lat_weights)
        self.sums["acc_num"][step_idx, self.target_indices] += torch.sum(cross, dim=dims).to(torch.float64)
        self.sums["acc_pred2"][step_idx, self.target_indices] += torch.sum(pred_energy, dim=dims).to(torch.float64)
        self.sums["acc_targ2"][step_idx, self.target_indices] += torch.sum(target_energy, dim=dims).to(torch.float64)

    def _accumulate_direct(self, name, step_idx, predictions, targets):
        metric = self.direct_metrics[name]
        weight = float(predictions.size(0))
        for channel_idx, target_idx in enumerate(self.target_indices.tolist()):
            channel_mask = None if self.valid_mask is None else self.valid_mask[:, channel_idx : channel_idx + 1]
            if name == "ssim":
                value = metric(predictions[:, channel_idx], targets[:, channel_idx], valid_mask=channel_mask)
            else:
                value = metric(
                    predictions[:, channel_idx : channel_idx + 1],
                    targets[:, channel_idx : channel_idx + 1],
                    valid_mask=channel_mask,
                )
            self.sums[name][step_idx, target_idx] += value.to(torch.float64) * weight
            self.counts[name][step_idx, target_idx] += weight

    def update(self, step_idx, timestamps, predictions, targets):
        if "rmse" in self.metrics:
            self._accumulate("rmse", step_idx, apply_latitude_weights((predictions - targets).pow(2), self.lat_weights))
        if "bias" in self.metrics:
            self._accumulate("bias", step_idx, apply_latitude_weights(predictions - targets, self.lat_weights))
        if "acc" in self.metrics:
            self._accumulate_acc(step_idx, timestamps, predictions, targets)
        for name in self.direct_metrics:
            self._accumulate_direct(name, step_idx, predictions, targets)

    def reduce(self, fabric=None):
        if fabric is None:
            return
        for name in list(self.sums):
            self.sums[name] = fabric.all_reduce(self.sums[name], reduce_op="sum")
        for name in list(self.counts):
            self.counts[name] = fabric.all_reduce(self.counts[name], reduce_op="sum")

    def finalize(self):
        results = {}
        for name in self.metrics:
            values = torch.full((EVAL_STEPS, len(self.eval_channel_names)), torch.nan, device=self.device, dtype=torch.float64)
            if name == "rmse":
                valid = self.counts[name] > 0
                values[valid] = torch.sqrt(self.sums[name][valid] / self.counts[name][valid])
            elif name == "acc":
                denom = torch.sqrt(self.sums["acc_pred2"] * self.sums["acc_targ2"])
                valid = denom > 0
                values[valid] = self.sums["acc_num"][valid] / denom[valid]
            else:
                valid = self.counts[name] > 0
                values[valid] = self.sums[name][valid] / self.counts[name][valid]
            results[name] = values.cpu().numpy()
        return results


def evaluate_deterministic(context, loaders, normalization_state, metrics, fabric=None):
    device = context["device"]
    eval_model = context["model"]
    target_indices = torch.tensor(context["predicted_target_indices"], device=device, dtype=torch.long)
    input_loader = loaders["input_loader"]
    output_loader = loaders["output_loader"]
    accumulator = DeterministicMetricAccumulator(context, metrics, normalization_state, device)

    with torch.inference_mode():
        for input_batch, output_batch in tqdm(
            zip(input_loader, output_loader),
            total=min(len(input_loader), len(output_loader)),
            disable=fabric is not None and fabric.global_rank != 0,
        ):
            timestamps, next_input, _ = input_batch
            _, _, truth_y = output_batch
            next_input = next_input.to(device, non_blocking=True)
            truth_y = truth_y.to(device, non_blocking=True)
            for step_idx in range(truth_y.size(1)):
                preds = eval_model(next_input, timestamps=timestamps, step_idx=step_idx)
                preds = sanitize_predictions(preds, fabric=fabric)
                predictions_denorm = (preds * normalization_state["pred_std"]) + normalization_state["pred_mean"]
                targets = truth_y[:, step_idx, target_indices]
                accumulator.update(step_idx, timestamps, predictions_denorm, targets)
                next_input = preds
                if normalization_state["metric_valid_mask"] is not None:
                    next_input = masks.apply_torch_input_mask(next_input, normalization_state["metric_valid_mask"])

    accumulator.reduce(fabric)
    return accumulator.finalize()


def reduce_metric(sum_tensor, count_tensor, reduction, fabric=None):
    if fabric is not None:
        sum_tensor = fabric.all_reduce(sum_tensor, reduce_op="sum")
        count_tensor = fabric.all_reduce(count_tensor, reduce_op="sum")

    reduced = torch.full_like(sum_tensor, torch.nan)
    valid_mask = count_tensor > 0
    if reduction == "rmse":
        reduced[valid_mask] = torch.sqrt(sum_tensor[valid_mask] / count_tensor[valid_mask])
    elif reduction == "mean":
        reduced[valid_mask] = sum_tensor[valid_mask] / count_tensor[valid_mask]
    else:
        raise ValueError(f"Unknown reduction '{reduction}'")
    return reduced.cpu().numpy()


def save_results(context, metrics):
    eval_dir = context["log_dir"] / "eval" / f"version_{context['version_num']}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "checkpoint.txt").write_text(context["checkpoint"] + "\n")
    output_paths = {}

    for metric_name, metric_values in metrics.items():
        output_path = eval_dir / f"{metric_name}_{context['resolved_model_name']}.csv"
        pd.DataFrame(metric_values, columns=context["eval_channel_names"]).to_csv(output_path, index=False)
        output_paths[metric_name] = output_path

    return output_paths


def run_eval(args, fabric=None):
    device = fabric.device if fabric is not None else config.device
    context = load_eval_context(args, device)
    context["device"] = device
    context["version_num"] = args.version_num
    context["eval_years"] = args.eval_years
    metrics = resolve_metrics(args.metrics)

    loaders = build_eval_loaders(context, args, device, fabric=fabric)
    normalization_state = build_normalization_state(context, device)

    if loaders["total_size"] <= 0:
        raise ValueError("No evaluation samples are available. Check eval years and horizon settings.")

    log(f"Evaluating reanalysis against {context['resolved_model_name']}...", fabric=fabric)
    log(
        f"Evaluating {EVAL_STEPS} steps over {loaders['total_size']} samples "
        f"(rank slice {loaders['local_range'][0]}:{loaders['local_range'][1]}); "
        f"metrics={', '.join(metrics)}",
        fabric=fabric,
    )

    start_time = time.time()
    metric_state = evaluate_deterministic(
        context=context,
        loaders=loaders,
        normalization_state=normalization_state,
        metrics=metrics,
        fabric=fabric,
    )
    elapsed = time.time() - start_time

    if fabric is None or fabric.global_rank == 0:
        output_paths = save_results(context, metric_state)
        saved_metrics = ", ".join(f"{name}: {path}" for name, path in sorted(output_paths.items()))
        log(f"Evaluation completed in {elapsed / 60.0:.2f} min. Results saved to {saved_metrics}", fabric=fabric)

    if fabric is not None:
        fabric.barrier()


def main(args):
    devices = args.devices if args.devices == "auto" else int(args.devices)
    if devices == "auto" or devices > 1:
        fabric = Fabric(accelerator=args.accelerator, devices=devices, strategy="ddp")
        fabric.launch()
        run_eval(args, fabric=fabric)
        return

    run_eval(args, fabric=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", help="Name of the model specified in your config file")
    parser.add_argument("--eval_years", nargs="+", type=int, help="Provide the evaluation years")
    parser.add_argument("--version_num", default=0, type=int, help="Version number of the model")
    parser.add_argument("--devices", default="auto", help="Number of devices to use for evaluation")
    parser.add_argument("--accelerator", default="auto", help="Fabric accelerator to use when devices > 1")
    parser.add_argument("--metrics", nargs="+", default=["rmse"], help="Metrics to evaluate or groups: deterministic, physics, chaosbench, all")

    main(parser.parse_args())
