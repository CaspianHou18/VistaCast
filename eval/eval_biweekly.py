import argparse
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.append(str(PROJECT_DIR))

import pandas as pd
import torch
from lightning.fabric import Fabric
from tqdm import tqdm

import eval as base_eval
from vistacast import config, criterion, masks


WINDOWS = ((14, 28), (28, 42))  # Zero-based, end-exclusive forecast indices.
PERIODS = ("week3-4", "week5-6")
FORECAST_STEPS = WINDOWS[-1][1]
BIWEEKLY_METRICS = ("rmse", "acc", "sdiv")


class BiweeklyMetricAccumulator:
    def __init__(self, context, metrics, normalization_state, device):
        self.metrics = tuple(metrics)
        self.device = device
        self.target_indices = torch.tensor(
            context["predicted_target_indices"], device=device, dtype=torch.long
        )
        self.channel_names = context["predicted_channel_names"]
        self.valid_mask = normalization_state["metric_valid_mask"]
        self.lat_weights = criterion.RMSE().weights
        shape = (len(WINDOWS), len(context["eval_channel_names"]))
        self.sums = {}
        self.counts = {}

        if "rmse" in self.metrics:
            self.sums["rmse"] = torch.zeros(shape, device=device, dtype=torch.float64)
            self.counts["rmse"] = torch.zeros_like(self.sums["rmse"])
        if "acc" in self.metrics:
            for name in ("acc_num", "acc_pred2", "acc_targ2"):
                self.sums[name] = torch.zeros(shape, device=device, dtype=torch.float64)
            self.climatology = criterion.DailyClimatology()
        else:
            self.climatology = None
        if "sdiv" in self.metrics:
            self.spectral_divergence = criterion.SpectralDiv()
            self.sums["sdiv"] = torch.zeros(shape, device=device, dtype=torch.float64)
            self.counts["sdiv"] = torch.zeros_like(self.sums["sdiv"])

    def daily_climatology(self, timestamps, step_idx, dtype):
        if self.climatology is None:
            return None
        return self.climatology.get(
            self.channel_names,
            timestamps,
            step_idx,
            "mean",
            device=self.device,
            dtype=dtype,
        )

    def update(self, window_idx, predictions, targets, climatology=None):
        if "rmse" in self.metrics:
            squared_error = (predictions - targets).to(torch.float64).pow(2)
            base_eval.accumulate_metric(
                metric_sum=self.sums["rmse"],
                valid_count=self.counts["rmse"],
                step_idx=window_idx,
                target_indices=self.target_indices,
                values=base_eval.apply_latitude_weights(squared_error, self.lat_weights),
                valid_mask=self.valid_mask,
                weights=self.lat_weights,
            )

        if "acc" in self.metrics:
            pred_anom = masks.mask_torch_values(predictions - climatology, self.valid_mask)
            target_anom = masks.mask_torch_values(targets - climatology, self.valid_mask)
            valid = torch.isfinite(pred_anom) & torch.isfinite(target_anom)
            pred_anom = torch.where(valid, pred_anom, torch.zeros_like(pred_anom))
            target_anom = torch.where(valid, target_anom, torch.zeros_like(target_anom))
            dims = (0, 2, 3)
            values = {
                "acc_num": pred_anom * target_anom,
                "acc_pred2": pred_anom.square(),
                "acc_targ2": target_anom.square(),
            }
            for name, value in values.items():
                weighted = base_eval.apply_latitude_weights(value, self.lat_weights)
                self.sums[name][window_idx, self.target_indices] += torch.sum(
                    weighted, dim=dims
                ).to(torch.float64)

        if "sdiv" in self.metrics:
            batch_size = predictions.size(0)
            for channel_idx, target_idx in enumerate(self.target_indices.tolist()):
                channel_mask = (
                    None
                    if self.valid_mask is None
                    else self.valid_mask[:, channel_idx : channel_idx + 1]
                )
                value = self.spectral_divergence(
                    predictions[:, channel_idx : channel_idx + 1],
                    targets[:, channel_idx : channel_idx + 1],
                    valid_mask=channel_mask,
                )
                self.sums["sdiv"][window_idx, target_idx] += (
                    value.to(torch.float64) * batch_size
                )
                self.counts["sdiv"][window_idx, target_idx] += batch_size

    def finalize(self, fabric=None):
        if fabric is not None:
            for name in self.sums:
                self.sums[name] = fabric.all_reduce(self.sums[name], reduce_op="sum")
            for name in self.counts:
                self.counts[name] = fabric.all_reduce(self.counts[name], reduce_op="sum")

        results = {}
        for name in self.metrics:
            source = self.sums["acc_num"] if name == "acc" else self.sums[name]
            values = torch.full_like(source, torch.nan)
            if name == "rmse":
                valid = self.counts[name] > 0
                values[valid] = torch.sqrt(self.sums[name][valid] / self.counts[name][valid])
            elif name == "acc":
                denominator = torch.sqrt(self.sums["acc_pred2"] * self.sums["acc_targ2"])
                valid = denominator > 0
                values[valid] = self.sums["acc_num"][valid] / denominator[valid]
            else:
                valid = self.counts[name] > 0
                values[valid] = self.sums[name][valid] / self.counts[name][valid]
            results[name] = values.cpu().numpy()
        return results


def evaluate_biweekly(context, loaders, normalization_state, metrics, fabric=None):
    device = context["device"]
    eval_model = context["model"]
    accumulator = BiweeklyMetricAccumulator(context, metrics, normalization_state, device)
    target_indices = torch.tensor(context["predicted_target_indices"], device=device, dtype=torch.long)

    batches = zip(loaders["input_loader"], loaders["output_loader"])
    total = min(len(loaders["input_loader"]), len(loaders["output_loader"]))

    with torch.inference_mode():
        for batch in tqdm(
            batches,
            total=total,
            disable=fabric is not None and fabric.global_rank != 0,
        ):
            input_batch, output_batch = batch
            timestamps, next_input, _ = input_batch
            _, _, truth_y = output_batch
            next_input = next_input.to(device, non_blocking=True)
            truth_y = truth_y.to(device, non_blocking=True)

            shape = (
                truth_y.size(0),
                len(target_indices),
                truth_y.size(-2),
                truth_y.size(-1),
            )
            prediction_sum = torch.zeros(shape, device=device, dtype=truth_y.dtype)
            target_sum = torch.zeros_like(prediction_sum)
            climatology_sum = torch.zeros_like(prediction_sum) if "acc" in metrics else None
            window_idx = 0

            for step_idx in range(FORECAST_STEPS):
                preds = eval_model(next_input, timestamps=timestamps, step_idx=step_idx)

                preds = base_eval.sanitize_predictions(preds, fabric=fabric)
                predictions = (
                    preds * normalization_state["pred_std"]
                ) + normalization_state["pred_mean"]
                targets = truth_y[:, step_idx, target_indices]

                if step_idx >= WINDOWS[0][0]:
                    prediction_sum += predictions
                    target_sum += targets
                    if climatology_sum is not None:
                        climatology_sum += accumulator.daily_climatology(
                            timestamps, step_idx, predictions.dtype
                        )

                    start, end = WINDOWS[window_idx]
                    if step_idx + 1 == end:
                        predictions_mean = prediction_sum / (end - start)
                        targets_mean = target_sum / (end - start)
                        climatology_mean = (
                            climatology_sum / (end - start)
                            if climatology_sum is not None
                            else None
                        )
                        accumulator.update(
                            window_idx, predictions_mean, targets_mean, climatology_mean
                        )
                        prediction_sum.zero_()
                        target_sum.zero_()
                        if climatology_sum is not None:
                            climatology_sum.zero_()
                        window_idx += 1

                next_input = preds
                if normalization_state["metric_valid_mask"] is not None:
                    next_input = masks.apply_torch_input_mask(
                        next_input, normalization_state["metric_valid_mask"]
                    )

    return accumulator.finalize(fabric=fabric)


def run_eval(args, fabric=None):
    device = fabric.device if fabric is not None else config.device
    context = base_eval.load_eval_context(args, device)
    context["device"] = device
    metrics = base_eval.resolve_metrics(
        args.metrics,
        available=BIWEEKLY_METRICS,
        groups={"all": BIWEEKLY_METRICS},
    )

    loaders = base_eval.build_eval_loaders(
        context, args, device, fabric=fabric, n_steps=FORECAST_STEPS
    )
    normalization_state = base_eval.build_normalization_state(context, device)
    if loaders["total_size"] <= 0:
        raise ValueError("No evaluation samples are available. Check eval years and horizon settings.")

    base_eval.log(
        f"Evaluating biweekly metrics over {loaders['total_size']} samples "
        f"(rank slice {loaders['local_range'][0]}:{loaders['local_range'][1]}); "
        f"metrics={', '.join(metrics)}",
        fabric=fabric,
    )
    start_time = time.time()
    metric_results = evaluate_biweekly(
        context, loaders, normalization_state, metrics, fabric=fabric
    )

    if fabric is None or fabric.global_rank == 0:
        eval_dir = context["log_dir"] / "eval" / f"version_{args.version_num}"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "checkpoint_biweekly.txt").write_text(context["checkpoint"] + "\n")
        output_paths = []
        for metric_name, values in metric_results.items():
            output_path = eval_dir / (
                f"{metric_name}_biweekly_{context['resolved_model_name']}.csv"
            )
            results = pd.DataFrame(values, columns=context["eval_channel_names"])
            results.insert(0, "period", PERIODS)
            results.to_csv(output_path, index=False)
            output_paths.append(output_path)
        base_eval.log(
            f"Biweekly evaluation completed in {(time.time() - start_time) / 60.0:.2f} min. "
            f"Results saved to {', '.join(map(str, output_paths))}",
            fabric=fabric,
        )

    if fabric is not None:
        fabric.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", help="Name of the model specified in your config file")
    parser.add_argument("--eval_years", nargs="+", type=int, help="Provide the evaluation years")
    parser.add_argument("--version_num", default=0, type=int, help="Version number of the model")
    parser.add_argument("--devices", default="auto", help="Number of devices to use for evaluation")
    parser.add_argument("--accelerator", default="auto", help="Fabric accelerator to use when devices > 1")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(BIWEEKLY_METRICS),
        help="Biweekly metrics to evaluate: rmse, acc, sdiv, or all",
    )
    args = parser.parse_args()

    devices = args.devices if args.devices == "auto" else int(args.devices)
    if devices == "auto" or devices > 1:
        fabric = Fabric(accelerator=args.accelerator, devices=devices, strategy="ddp")
        fabric.launch()
        run_eval(args, fabric=fabric)
    else:
        run_eval(args)
