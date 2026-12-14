"""Evaluate a residual-flow ensemble rolled out from one flow checkpoint.

With several GPUs the init dates are split across ranks, each rank accumulates its own
metric sums, and the sums are added once at the end. The init dates can also be split
across separate single-GPU jobs (SHARDS, SHARD), which save their sums for the last one
to add up; such jobs are much easier to schedule than one multi-GPU job. Every metric is a ratio of such
sums and the member noise is seeded by init date, so the result does not depend on the
number of GPUs.
"""

import argparse
import os
import sys
import time
import warnings
from collections import deque
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.append(str(PROJECT_DIR))

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import yaml
from lightning.fabric import Fabric
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from vistacast import config, criterion, dataset, flow_matching, masks, utils

# ----------------------------------------------------------------- options
MODEL_SPEC = ""                   # model_name:version of a rollout flow checkpoint
ENSEMBLE_NAME = "vistacast_ens_colored"
EVAL_VERSION = -1
EVAL_YEARS = [2022]
INIT_STRIDE = 5                  # evaluate every Nth init date
MEMBERS_PER_MODEL = 10
NUM_SAMPLING_STEPS = 1
EVAL_LEADS = list(range(1, 45))
BIWEEKLY = False                  # adds daily leads 15..42 and wk3-4 / wk5-6 aggregates
DEVICES = 1                      # init dates are split across this many GPUs
SHARDS = 1                       # or across this many separate jobs, SHARD = 0 .. SHARDS - 1
SHARD = 0
BATCH_SIZE = 1
NUM_WORKERS = 8
# ---------------------------------------------------------------------------

MODEL_SPEC = os.environ.get("MODEL_SPEC", MODEL_SPEC)
ENSEMBLE_NAME = os.environ.get("ENSEMBLE_NAME", ENSEMBLE_NAME)
EVAL_VERSION = int(os.environ.get("EVAL_VERSION", EVAL_VERSION))
EVAL_YEARS = [int(x) for x in os.environ.get("EVAL_YEARS_TEXT", " ".join(map(str, EVAL_YEARS))).split()]
INIT_STRIDE = int(os.environ.get("INIT_STRIDE", INIT_STRIDE))
MEMBERS_PER_MODEL = int(os.environ.get("MEMBERS_PER_MODEL", MEMBERS_PER_MODEL))
NUM_SAMPLING_STEPS = int(os.environ.get("NUM_SAMPLING_STEPS", NUM_SAMPLING_STEPS))
BIWEEKLY = os.environ.get("BIWEEKLY", str(BIWEEKLY)).lower() in {"1", "true", "yes", "on"}
DEVICES = int(os.environ.get("DEVICES", DEVICES))
SHARDS = int(os.environ.get("SHARDS", SHARDS))
SHARD = int(os.environ.get("SHARD", SHARD))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", BATCH_SIZE))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", NUM_WORKERS))
# Perturbation gain 1.05 on the atmosphere below degree 10, ramped linearly to lead 44;
# PERTURBATION_GAIN=1.0 leaves the flow model as trained.
PERTURBATION_GAIN = float(os.environ.get("PERTURBATION_GAIN", 1.05))
PERTURBATION_GAIN_SURFACE = float(os.environ.get("PERTURBATION_GAIN_SURFACE", 1.0))
PERTURBATION_GAIN_DEGREE = int(os.environ.get("PERTURBATION_GAIN_DEGREE", 10))
PERTURBATION_GAIN_RAMP = int(os.environ.get("PERTURBATION_GAIN_RAMP", 44))    # lead at which the full gain is reached
# Scale beta on the cross-member residual mean, one up to RESIDUAL_MEAN_START and falling
# linearly to the scale at RESIDUAL_MEAN_END; 1.0 leaves the flow model as trained.
RESIDUAL_MEAN_SCALE = float(os.environ.get("RESIDUAL_MEAN_SCALE", 1.0))
RESIDUAL_MEAN_SCALE_SURFACE = float(os.environ.get("RESIDUAL_MEAN_SCALE_SURFACE", 1.0))
RESIDUAL_MEAN_START = int(os.environ.get("RESIDUAL_MEAN_START", 14))
RESIDUAL_MEAN_END = int(os.environ.get("RESIDUAL_MEAN_END", 21))
# Override the AR(1) source-noise persistence of a trained colored model; unset keeps
# the values it was trained with. Only the day-to-day correlation changes, not the
# marginal draw, so the one-step residual model sees the same inputs.
AR1_RHO_DEGREE = os.environ.get("AR1_RHO_DEGREE")
AR1_CUTOFF_DEGREE = os.environ.get("AR1_CUTOFF_DEGREE")
# Ablations of the source at inference, both keeping the marginal draw of every day:
# "noar1" draws a trained AR(1) model's source independently every day (spatial coloring
# kept, temporal memory removed); "ar1" gives a model trained without the chain the AR(1)
# chain of AR1_SOURCE_SPEC (its fixed share and correlation), on the model's own spectrum.
NOISE_ABLATION = os.environ.get("NOISE_ABLATION", "")
AR1_SOURCE_SPEC = os.environ.get("AR1_SOURCE_SPEC", "vistacast_flow_colored_1.5deg:14")
AR1_KEYS = ("ar1_rho_scale", "ar1_cutoff_degree", "ar1_rho_degree", "ar1_shared_scale", "ar1_taper_degree",
            "ar1_independent_channels", "noise_stats_file")
# Adds the unperturbed deterministic rollout as one more member of the flow ensemble,
# the way an operational control forecast joins the perturbed members.
CONTROL_MEMBER = os.environ.get("CONTROL_MEMBER", "true").lower() in {"1", "true", "yes", "on"}
# Nested sub-ensembles scored from the same rollout: the first k perturbed members plus the
# control, for every k here (e.g. "3 5 10 20"), written to m<total>/ inside the output folder.
# Member seeds depend only on the member index, but the gain inflates the deviations from the
# mean of all perturbed members, so a subset differs slightly from a separate k-member run.
MEMBER_SUBSETS = [int(k) for k in os.environ.get("MEMBER_SUBSETS", "").split()]
SUBSET_SKIPPED_METRICS = ("ssim", "sdiv", "sres")  # costly scores of the ensemble mean alone

warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision("high")

WEEK34 = list(range(15, 29))
WEEK56 = list(range(29, 43))
WINDOWS = ("week34", "week56")
ENSEMBLE_METRICS = ("rmse", "bias", "acc", "ssim", "sdiv", "sres", "crps", "crpss", "spread", "ssr")
CHAOSBENCH_METRICS = ("rmse", "bias", "acc", "ssim", "crps", "crpss", "spread", "ssr")
# "all" adds the spectral metrics of the ensemble mean (about 15 percent extra time)
DEFAULT_METRICS = CHAOSBENCH_METRICS + ("sdiv", "sres")
METRIC_GROUPS = {
    "deterministic": ("rmse", "bias", "acc", "ssim"),
    "physics": ("sdiv", "sres"),
    "probabilistic": ("crps", "crpss", "spread", "ssr"),
    "chaosbench": CHAOSBENCH_METRICS,
    "all": DEFAULT_METRICS,
}

BASE_SEED = 42


def parse_model_spec(text):
    model_name, _, version = text.strip().rpartition(":")
    if not model_name or not version.isdigit():
        raise ValueError(f"Set MODEL_SPEC to model_name:version, got '{text}'")
    return model_name, int(version)


def load_checkpoint_path(model_name, version):
    ckpt_dir = Path("logs") / model_name / f"lightning_logs/version_{version}/checkpoints"
    return utils.select_eval_checkpoint(ckpt_dir)


def resolve_metrics(metrics):
    selected = []
    for metric in metrics or ("rmse",):
        key = metric.lower()
        expanded = METRIC_GROUPS.get(key, (key,))
        for name in expanded:
            if name not in ENSEMBLE_METRICS:
                raise ValueError(f"Unknown metric '{metric}'. Available metrics: {ENSEMBLE_METRICS}; groups: {tuple(METRIC_GROUPS)}")
            if name not in selected:
                selected.append(name)
    return tuple(selected)


def all_reduce_sum(tensors):
    if dist.is_initialized():
        for tensor in tensors:
            dist.all_reduce(tensor)


class EnsembleMetricAccumulator:
    def __init__(self, rows, channel_names, metrics, device, valid_mask=None):
        self.rows = list(rows)
        self.channel_names = list(channel_names)
        self.metrics = tuple(metrics)
        self.device = device
        self.valid_mask = valid_mask
        self.lat_weights = criterion.RMSE().weights
        shape = (len(self.rows), len(self.channel_names))
        self.sums = {}
        self.counts = {}
        for name in ("rmse", "bias", "crps", "spread"):
            if name in self.metrics or (name in {"rmse", "spread"} and "ssr" in self.metrics):
                self.sums[name] = torch.zeros(shape, device=device, dtype=torch.float64)
                self.counts[name] = torch.zeros(shape, device=device, dtype=torch.float64)
        if "acc" in self.metrics:
            self.sums["acc_num"] = torch.zeros(shape, device=device, dtype=torch.float64)
            self.sums["acc_pred2"] = torch.zeros(shape, device=device, dtype=torch.float64)
            self.sums["acc_targ2"] = torch.zeros(shape, device=device, dtype=torch.float64)
        if "crpss" in self.metrics:
            self.sums["crps_ref"] = torch.zeros(shape, device=device, dtype=torch.float64)
            self.counts["crps_ref"] = torch.zeros(shape, device=device, dtype=torch.float64)
            if "crps" not in self.sums:
                self.sums["crps"] = torch.zeros(shape, device=device, dtype=torch.float64)
                self.counts["crps"] = torch.zeros(shape, device=device, dtype=torch.float64)
        for name, cls in (("ssim", criterion.MS_SSIM), ("sdiv", criterion.SpectralDiv), ("sres", criterion.SpectralRes)):
            if name in self.metrics:
                self.sums[name] = torch.zeros(shape, device=device, dtype=torch.float64)
                self.counts[name] = torch.zeros(shape, device=device, dtype=torch.float64)
                setattr(self, f"{name}_metric", cls())
        self.climatology = criterion.DailyClimatology() if ("acc" in self.metrics or "crpss" in self.metrics) else None

    def _accumulate(self, name, row_idx, values):
        step_sum, step_count = criterion.masked_sum_count(
            values.to(torch.float64), self.valid_mask, dim=(0, 2, 3), weights=self.lat_weights
        )
        self.sums[name][row_idx] += step_sum
        self.counts[name][row_idx] += step_count

    def _accumulate_vector(self, name, row_idx, values, weight=1.0):
        self.sums[name][row_idx] += values.to(torch.float64) * float(weight)
        self.counts[name][row_idx] += float(weight)

    def _accumulate_acc(self, row_idx, timestamps, lead_idx, mean_pred, truth):
        climatology = self.climatology.get(
            self.channel_names,
            timestamps,
            lead_idx,
            "mean",
            device=self.device,
            dtype=truth.dtype,
        )
        pred_anom = mean_pred - climatology
        target_anom = truth - climatology
        pred_anom = masks.mask_torch_values(pred_anom, self.valid_mask)
        target_anom = masks.mask_torch_values(target_anom, self.valid_mask)
        valid = torch.isfinite(pred_anom) & torch.isfinite(target_anom)
        pred_anom = torch.where(valid, pred_anom, torch.zeros_like(pred_anom))
        target_anom = torch.where(valid, target_anom, torch.zeros_like(target_anom))
        dims = (0, 2, 3)
        cross = eval_apply_latitude_weights(pred_anom * target_anom, self.lat_weights)
        pred_energy = eval_apply_latitude_weights(pred_anom.square(), self.lat_weights)
        target_energy = eval_apply_latitude_weights(target_anom.square(), self.lat_weights)
        self.sums["acc_num"][row_idx] += torch.sum(cross, dim=dims).to(torch.float64)
        self.sums["acc_pred2"][row_idx] += torch.sum(pred_energy, dim=dims).to(torch.float64)
        self.sums["acc_targ2"][row_idx] += torch.sum(target_energy, dim=dims).to(torch.float64)

    def _accumulate_crpss_ref(self, row_idx, timestamps, lead_idx, truth):
        clim_mean = self.climatology.get(self.channel_names, timestamps, lead_idx, "mean", self.device, truth.dtype)
        clim_sigma = self.climatology.get(self.channel_names, timestamps, lead_idx, "sigma", self.device, truth.dtype)
        ref = criterion.CRPSS.gaussian_crps(truth, clim_mean, clim_sigma)
        ref = eval_apply_latitude_weights(ref, self.lat_weights)
        ref = criterion._masked_nanmean(ref, valid_mask=self.valid_mask, dim=(0, 2, 3), weights=self.lat_weights)
        self._accumulate_vector("crps_ref", row_idx, ref, weight=truth.size(0))

    def _accumulate_direct(self, name, row_idx, predictions, truth):
        metric = getattr(self, f"{name}_metric")
        weight = float(predictions.size(0))
        for channel_idx in range(len(self.channel_names)):
            channel_mask = None if self.valid_mask is None else self.valid_mask[:, channel_idx : channel_idx + 1]
            if name == "ssim":
                value = metric(predictions[:, channel_idx], truth[:, channel_idx], valid_mask=channel_mask)
            else:
                value = metric(
                    predictions[:, channel_idx : channel_idx + 1],
                    truth[:, channel_idx : channel_idx + 1],
                    valid_mask=channel_mask,
                )
            self.sums[name][row_idx, channel_idx] += value.to(torch.float64) * weight
            self.counts[name][row_idx, channel_idx] += weight

    def update(self, row_idx, timestamps, lead_idx, members, truth):
        mean_pred = members.mean(dim=1)
        if "rmse" in self.metrics or "ssr" in self.metrics:
            self._accumulate("rmse", row_idx, eval_apply_latitude_weights((mean_pred - truth).pow(2), self.lat_weights))
        if "bias" in self.metrics:
            self._accumulate("bias", row_idx, eval_apply_latitude_weights(mean_pred - truth, self.lat_weights))
        if "acc" in self.metrics:
            self._accumulate_acc(row_idx, timestamps, lead_idx, mean_pred, truth)
        if "crps" in self.metrics or "crpss" in self.metrics:
            crps = criterion.CRPS(lat_adjusted=True)(members, truth, valid_mask=self.valid_mask, reduce_dims=(0, 2, 3))
            self._accumulate_vector("crps", row_idx, crps, weight=truth.size(0))
        if "crpss" in self.metrics:
            self._accumulate_crpss_ref(row_idx, timestamps, lead_idx, truth)
        if "spread" in self.metrics or "ssr" in self.metrics:
            spread_variance = criterion.Spread(lat_adjusted=True)(
                members,
                valid_mask=self.valid_mask,
                reduce_dims=(0, 2, 3),
                return_variance=True,
            )
            self._accumulate_vector("spread", row_idx, spread_variance, weight=truth.size(0))
        for name in ("ssim", "sdiv", "sres"):
            if name in self.metrics:
                self._accumulate_direct(name, row_idx, mean_pred, truth)

    def tensors(self):
        return [*self.sums.values(), *self.counts.values()]

    def reduce(self):
        all_reduce_sum(self.tensors())

    def finalize(self):
        results = {}
        for name in self.metrics:
            values = torch.full((len(self.rows), len(self.channel_names)), torch.nan, device=self.device, dtype=torch.float64)
            if name == "rmse":
                valid = self.counts["rmse"] > 0
                values[valid] = torch.sqrt(self.sums["rmse"][valid] / self.counts["rmse"][valid])
            elif name == "acc":
                denom = torch.sqrt(self.sums["acc_pred2"] * self.sums["acc_targ2"])
                valid = denom > 0
                values[valid] = self.sums["acc_num"][valid] / denom[valid]
            elif name == "crpss":
                crps_valid = self.counts["crps"] > 0
                ref_valid = self.counts["crps_ref"] > 0
                crps = torch.full_like(values, torch.nan)
                ref = torch.full_like(values, torch.nan)
                crps[crps_valid] = self.sums["crps"][crps_valid] / self.counts["crps"][crps_valid]
                ref[ref_valid] = self.sums["crps_ref"][ref_valid] / self.counts["crps_ref"][ref_valid]
                valid = torch.isfinite(crps) & torch.isfinite(ref) & (ref > 0)
                values[valid] = 1.0 - crps[valid] / ref[valid]
            elif name == "ssr":
                rmse_valid = self.counts["rmse"] > 0
                spread_valid = self.counts["spread"] > 0
                rmse = torch.full_like(values, torch.nan)
                spread = torch.full_like(values, torch.nan)
                rmse[rmse_valid] = torch.sqrt(self.sums["rmse"][rmse_valid] / self.counts["rmse"][rmse_valid])
                spread[spread_valid] = torch.sqrt(
                    self.sums["spread"][spread_valid] / self.counts["spread"][spread_valid]
                )
                valid = torch.isfinite(rmse) & torch.isfinite(spread) & (rmse > 0)
                values[valid] = spread[valid] / rmse[valid]
            elif name == "spread":
                valid = self.counts["spread"] > 0
                values[valid] = torch.sqrt(self.sums["spread"][valid] / self.counts["spread"][valid])
            else:
                valid = self.counts[name] > 0
                values[valid] = self.sums[name][valid] / self.counts[name][valid]
            results[name] = values.cpu().numpy()
        return results


class TemporalMetricAccumulator:
    def __init__(self, max_lead, channel_names, device, valid_mask=None):
        shape = (max_lead, len(channel_names))
        self.max_lead = max_lead
        self.device = device
        self.valid_mask = valid_mask
        self.weights = criterion.RMSE().weights
        self.increment_sum = torch.zeros(shape, device=device, dtype=torch.float64)
        self.increment_count = torch.zeros(shape, device=device, dtype=torch.float64)
        self.lag_num = {lag: torch.zeros(shape, device=device, dtype=torch.float64) for lag in (1, 7)}
        self.lag_left = {lag: torch.zeros(shape, device=device, dtype=torch.float64) for lag in (1, 7)}
        self.lag_right = {lag: torch.zeros(shape, device=device, dtype=torch.float64) for lag in (1, 7)}
        self.member_history = deque(maxlen=7)
        self.previous_mean = None
        self.previous_truth = None

    def update(self, lead, members, truth):
        if lead == 1:
            self.member_history = deque(maxlen=7)
            self.previous_mean = None
            self.previous_truth = None
        row = lead - 1
        mean = members.mean(dim=1)
        if self.previous_mean is not None:
            error = (mean - self.previous_mean) - (truth - self.previous_truth)
            values = eval_apply_latitude_weights(error.square(), self.weights)
            total, count = criterion.masked_sum_count(
                values.double(), self.valid_mask, dim=(0, 2, 3), weights=self.weights
            )
            self.increment_sum[row] += total
            self.increment_count[row] += count

        anomaly = masks.mask_torch_values(members - mean.unsqueeze(1), self.valid_mask)
        for lag in (1, 7):
            if len(self.member_history) < lag:
                continue
            previous = self.member_history[-lag]
            valid = torch.isfinite(anomaly) & torch.isfinite(previous)
            current = torch.where(valid, anomaly, torch.zeros_like(anomaly))
            previous = torch.where(valid, previous, torch.zeros_like(previous))
            cross = eval_apply_latitude_weights(current * previous, self.weights)
            left = eval_apply_latitude_weights(previous.square(), self.weights)
            right = eval_apply_latitude_weights(current.square(), self.weights)
            dims = (0, 1, 3, 4)
            self.lag_num[lag][row] += torch.sum(cross, dim=dims).double()
            self.lag_left[lag][row] += torch.sum(left, dim=dims).double()
            self.lag_right[lag][row] += torch.sum(right, dim=dims).double()

        self.member_history.append(anomaly)
        self.previous_mean = mean
        self.previous_truth = truth

    def tensors(self):
        return [
            self.increment_sum, self.increment_count,
            *self.lag_num.values(), *self.lag_left.values(), *self.lag_right.values(),
        ]

    def reduce(self):
        all_reduce_sum(self.tensors())

    def finalize(self):
        increment = torch.full_like(self.increment_sum, torch.nan)
        valid = self.increment_count > 0
        increment[valid] = torch.sqrt(self.increment_sum[valid] / self.increment_count[valid])
        results = {"daily_increment_rmse": increment.cpu().numpy()}
        for lag in (1, 7):
            denom = torch.sqrt(self.lag_left[lag] * self.lag_right[lag])
            values = torch.full_like(denom, torch.nan)
            valid = denom > 0
            values[valid] = self.lag_num[lag][valid] / denom[valid]
            results[f"member_anomaly_lag{lag}_corr"] = values.cpu().numpy()
        return results


def eval_apply_latitude_weights(values, weights):
    if weights is None:
        return values
    weights = weights.to(device=values.device, dtype=values.dtype)
    weights = weights.view(*([1] * (values.ndim - weights.ndim)), *weights.shape)
    return weights.size(-2) * (weights / torch.sum(weights)) * values


def load_flow_model(model_name, version, device):
    checkpoint = load_checkpoint_path(model_name, version)
    print(f"Evaluation checkpoint: {checkpoint}")
    hparams = torch.load(checkpoint, map_location="cpu", weights_only=False)["hyper_parameters"]
    data_args = hparams["data_args"]
    trained_mode = data_args.get("training_mode", "pretrain")
    if NOISE_ABLATION not in {"", "noar1", "ar1"}:
        raise ValueError(f"NOISE_ABLATION must be empty, 'noar1' or 'ar1', got {NOISE_ABLATION!r}")
    overrides = {}
    if NOISE_ABLATION == "ar1":
        if hparams["model_args"].get("ar1_noise", False):
            raise ValueError(f"{model_name} version {version} already has an AR(1) chain")
        source = torch.load(load_checkpoint_path(*parse_model_spec(AR1_SOURCE_SPEC)), map_location="cpu",
                            weights_only=False)["hyper_parameters"]["model_args"]
        chain = {key: source[key] for key in AR1_KEYS if key in source}
        overrides["model_args"] = dict(hparams["model_args"], ar1_noise=True, **chain)
        print(f"AR(1) chain of {AR1_SOURCE_SPEC} added: {chain}")
    # a pretraining checkpoint is rolled out without fine-tuning, loaded as the first rollout stage loads it
    flow_model = flow_matching.FlowResidualModel.load_from_checkpoint(
        checkpoint, data_args=dict(data_args, training_mode="rollout"), strict=trained_mode == "rollout", **overrides
    ).to(device)
    if NOISE_ABLATION == "noar1":
        if not getattr(flow_model, "ar1_noise", False):
            raise ValueError(f"{model_name} version {version} has no AR(1) chain to remove")
        flow_model.ar1_noise = False
        print("AR(1) chain removed: independent daily draws of the trained source")
    flow_model.trained_mode = trained_mode
    flow_model.eval()
    flow_model.perturbation_gain = PERTURBATION_GAIN
    flow_model.perturbation_gain_surface = PERTURBATION_GAIN_SURFACE
    flow_model.perturbation_gain_degree = PERTURBATION_GAIN_DEGREE
    flow_model.perturbation_gain_ramp = PERTURBATION_GAIN_RAMP
    flow_model.residual_mean_scale = RESIDUAL_MEAN_SCALE
    flow_model.residual_mean_scale_surface = RESIDUAL_MEAN_SCALE_SURFACE
    flow_model.residual_mean_start = RESIDUAL_MEAN_START
    flow_model.residual_mean_end = RESIDUAL_MEAN_END
    if AR1_RHO_DEGREE is not None or AR1_CUTOFF_DEGREE is not None:
        if not getattr(flow_model, "ar1_noise", False) or flow_model.noise_sampler is None:
            raise ValueError(f"{model_name} version {version} has no AR(1) chain to override")
        sampler = flow_model.noise_sampler
        sampler.set_ar1_scales(
            sampler.ar1_rho_scale,
            float(AR1_CUTOFF_DEGREE) if AR1_CUTOFF_DEGREE is not None else sampler.ar1_cutoff_degree,
            sampler.ar1_shared_scale,
            sampler.ar1_taper_degree,
            float(AR1_RHO_DEGREE) if AR1_RHO_DEGREE is not None else sampler.ar1_rho_degree,
        )
        print(f"AR(1) override: cutoff_degree={sampler.ar1_cutoff_degree}, rho_degree={sampler.ar1_rho_degree}")
    return flow_model


def flow_latents(flow_model, template, timestamps, n_members, forecast_day, chains=None):
    """Per-member source noise for one forecast day, seeded so members are reproducible.

    With ar1_noise the per-member chain state is carried between days; `chains` is None on
    the first day and is returned alongside the latents for the next call.
    """
    ar1 = getattr(flow_model, "ar1_noise", False)
    latents, next_chains = [], []
    for batch_idx, timestamp in enumerate(timestamps):
        for member_idx in range(n_members):
            seed = (
                int(timestamp) // 86_400_000_000_000
                + 1_000_003 * BASE_SEED
                + 10_007 * member_idx
                + 101 * int(forecast_day)
            ) % (2**31)
            generator = torch.Generator(device=template.device).manual_seed(seed)
            template_idx = batch_idx * n_members + member_idx
            if ar1:
                index = batch_idx * n_members + member_idx
                field, chain = flow_model.noise_sampler.ar1_field(
                    1, None if chains is None else chains[index], generator=generator,
                    dtype=template.dtype,
                )
                latents.append(field)
                next_chains.append(chain)
            else:
                latents.append(flow_model._source_noise(template[template_idx : template_idx + 1], generator))
    return torch.cat(latents, dim=0), (next_chains if ar1 else None)


def run(args, fabric):
    if EVAL_VERSION < 0:
        raise ValueError("Set EVAL_VERSION for the aggregate evaluation output")
    if MEMBERS_PER_MODEL < 2:
        raise ValueError(f"Flow evaluation requires at least 2 members, got {MEMBERS_PER_MODEL}")
    if any(k < 2 or k >= MEMBERS_PER_MODEL for k in MEMBER_SUBSETS):
        raise ValueError(f"MEMBER_SUBSETS must lie in 2..{MEMBERS_PER_MODEL - 1}, got {MEMBER_SUBSETS}")

    model_name, version = parse_model_spec(MODEL_SPEC)
    device = fabric.device
    rank = fabric.global_rank
    flow_model = load_flow_model(model_name, version, device)
    det_model = flow_model.det_model
    members_per_init = MEMBERS_PER_MODEL + int(CONTROL_MEMBER)
    channel_names = list(det_model.channel_names)
    n_channels = len(channel_names)

    leads = sorted(set(EVAL_LEADS) | (set(WEEK34 + WEEK56) if BIWEEKLY else set()))
    max_lead = max(leads)
    atmo_mean, atmo_std, surf_mean, surf_std = dataset._load_normalization_arrays(
        Path(config.NORMALIZATION_FILE_DIR), det_model.atmo_vars, det_model.surface_vars
    )
    if surf_mean is not None:
        atmo_mean = np.concatenate([atmo_mean, surf_mean], axis=1)
        atmo_std = np.concatenate([atmo_std, surf_std], axis=1)
    state_mean = torch.from_numpy(atmo_mean).to(device)
    state_std = torch.from_numpy(atmo_std).to(device)
    valid_mask = masks.get_channel_valid_mask(channel_names)
    if valid_mask is not None:
        valid_mask = torch.from_numpy(valid_mask).to(device)

    eval_years = sorted(EVAL_YEARS)
    ds = dataset.S2SAtmoDatasetWb2(
        years=eval_years,
        n_step=max_lead,
        lead_time=1,
        atmo_vars=det_model.atmo_vars,
        surface_vars=det_model.surface_vars,
        is_normalized=False,
        first_init_date=pd.Timestamp(f"{eval_years[0]}-01-01"),
    )
    indices = list(range(0, len(ds), INIT_STRIDE))[SHARD::SHARDS]
    local_indices = indices[rank :: fabric.world_size]
    loader = DataLoader(
        Subset(ds, local_indices),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
    )
    metrics = resolve_metrics(args.metrics)
    if rank == 0:
        print(
            f"Evaluating {len(indices)} init dates on {fabric.world_size} GPU(s) with {members_per_init} members"
            f"{' including a control member' if CONTROL_MEMBER else ''}; "
            f"leads up to {max_lead}; metrics={', '.join(metrics)}"
        )

    lead_acc = EnsembleMetricAccumulator(EVAL_LEADS, channel_names, metrics, device, valid_mask=valid_mask)
    week_metrics = tuple(name for name in metrics if name not in {"acc", "crpss"})
    week_acc = (
        EnsembleMetricAccumulator(WINDOWS, channel_names, week_metrics, device, valid_mask=valid_mask)
        if BIWEEKLY and week_metrics
        else None
    )
    temporal_acc = TemporalMetricAccumulator(max_lead, channel_names, device, valid_mask)
    subset_metrics = tuple(name for name in metrics if name not in SUBSET_SKIPPED_METRICS)
    subset_week_metrics = tuple(name for name in week_metrics if name in subset_metrics)
    subset_accs = {  # k: (lead accumulator, biweekly accumulator or None)
        k: (
            EnsembleMetricAccumulator(EVAL_LEADS, channel_names, subset_metrics, device, valid_mask=valid_mask),
            EnsembleMetricAccumulator(WINDOWS, channel_names, subset_week_metrics, device, valid_mask=valid_mask)
            if week_acc is not None and subset_week_metrics else None,
        )
        for k in MEMBER_SUBSETS
    }

    # forecast seconds (members and control, every lead), wall seconds per batch, init dates timed;
    # the first batch of each rank is left out as warm-up
    timing = torch.zeros(3, dtype=torch.float64, device=device)
    with torch.inference_mode():
        for batch_number, batch in enumerate(tqdm(loader, disable=rank != 0)):
            torch.cuda.synchronize(device)
            batch_start = time.perf_counter()
            forecast_seconds = 0.0
            timestamps = batch["timestamp"]
            x = batch["x"].to(device, non_blocking=True)
            truth_y = batch["y"].to(device, non_blocking=True)
            x_norm = masks.apply_torch_input_mask((x - state_mean) / state_std, valid_mask)
            batch_size = x_norm.size(0)

            state = x_norm.repeat_interleave(MEMBERS_PER_MODEL, dim=0)
            member_timestamps = timestamps.repeat_interleave(MEMBERS_PER_MODEL)

            latent_chains = None
            week_members = {}
            week_truth = {}
            control = x_norm if CONTROL_MEMBER else None
            if week_acc is not None:
                week_members = {
                    window: torch.zeros(
                        batch_size, members_per_init, n_channels, *x_norm.shape[-2:], device=device
                    )
                    for window in WINDOWS
                }
                week_truth = {
                    window: torch.zeros(batch_size, n_channels, *x_norm.shape[-2:], device=device)
                    for window in WINDOWS
                }

            for step_idx in range(max_lead):
                step_start = time.perf_counter()
                latents, latent_chains = flow_latents(
                    flow_model, state, timestamps, MEMBERS_PER_MODEL, step_idx + 1, latent_chains
                )
                state = flow_model.daily_flow_transition(
                    state, member_timestamps, step_idx,
                    nfe=NUM_SAMPLING_STEPS, latents=latents, members=MEMBERS_PER_MODEL,
                )
                if control is not None:
                    control = flow_model.control_step(control, timestamps, step_idx)
                torch.cuda.synchronize(device)
                forecast_seconds += time.perf_counter() - step_start

                lead = step_idx + 1
                if lead not in leads:
                    continue
                members = state.reshape(batch_size, MEMBERS_PER_MODEL, n_channels, *state.shape[-2:])
                if control is not None:
                    members = torch.cat([members, control.unsqueeze(1)], dim=1)
                members = members * state_std.unsqueeze(1) + state_mean.unsqueeze(1)

                truth = truth_y[:, lead - 1]
                temporal_acc.update(lead, members, truth)
                if lead in EVAL_LEADS:
                    row = EVAL_LEADS.index(lead)
                    lead_acc.update(row, timestamps, lead - 1, members, truth)
                    for k, (sub_lead, _) in subset_accs.items():
                        sub_lead.update(row, timestamps, lead - 1, member_subset(members, k), truth)
                for window, days in (("week34", WEEK34), ("week56", WEEK56)):
                    if week_acc is not None and lead in days:
                        week_members[window] += members / len(days)
                        week_truth[window] += truth / len(days)

            if week_acc is not None:
                for window_idx, window in enumerate(WINDOWS):
                    center_lead = WEEK34[len(WEEK34) // 2] if window == "week34" else WEEK56[len(WEEK56) // 2]
                    week_acc.update(window_idx, timestamps, center_lead - 1, week_members[window], week_truth[window])
                    for k, (_, sub_week) in subset_accs.items():
                        if sub_week is not None:
                            sub_week.update(window_idx, timestamps, center_lead - 1,
                                            member_subset(week_members[window], k), week_truth[window])
            torch.cuda.synchronize(device)
            if batch_number > 0:
                timing += torch.tensor([forecast_seconds, time.perf_counter() - batch_start, batch_size],
                                       dtype=torch.float64, device=device)

    accumulators = [acc for acc in (lead_acc, temporal_acc, week_acc) if acc is not None]
    accumulators += [acc for pair in subset_accs.values() for acc in pair if acc is not None]
    for acc in accumulators:
        acc.reduce()
    all_reduce_sum([timing])
    if rank != 0:
        return

    out_dir = Path("logs") / ENSEMBLE_NAME / "eval_ensemble" / f"version_{EVAL_VERSION}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if SHARDS > 1:
        # every shard saves its sums; whichever finishes last adds them up and writes the metrics
        shard_dir = out_dir / "shards"
        shard_dir.mkdir(exist_ok=True)
        own = [tensor.cpu() for acc in accumulators for tensor in acc.tensors()]
        torch.save(own, shard_dir / f"shard_{SHARD}_of_{SHARDS}.pt")
        files = sorted(shard_dir.glob(f"shard_*_of_{SHARDS}.pt"))
        if len(files) < SHARDS:
            print(f"Saved shard {SHARD} of {SHARDS}; {len(files)} of {SHARDS} done, the last one writes the metrics")
            return
        for path in files:
            if path.name != f"shard_{SHARD}_of_{SHARDS}.pt":
                for mine, theirs in zip([t for acc in accumulators for t in acc.tensors()], torch.load(path)):
                    mine += theirs.to(mine.device)
        print(f"Added the sums of {SHARDS} shards")
    write_scores(out_dir, lead_acc, week_acc, channel_names)
    for name, values in temporal_acc.finalize().items():
        frame = pd.DataFrame(values, index=range(1, max_lead + 1), columns=channel_names)
        frame.index.name = "lead_days"
        frame.to_csv(out_dir / f"{name}.csv")

    manifest = {
        "ensemble_name": ENSEMBLE_NAME,
        "eval_version": EVAL_VERSION,
        "model_specs": [
            {"model_name": model_name, "version": version, "checkpoint": str(load_checkpoint_path(model_name, version))}
        ],
        "members_per_model": members_per_init,
        "control_member": CONTROL_MEMBER,
        "total_members": members_per_init,
        "eval_years": EVAL_YEARS,
        "init_stride": INIT_STRIDE,
        "shards": SHARDS,
        "nfe": NUM_SAMPLING_STEPS,
        "base_seed": BASE_SEED,
        "flow_training_mode": flow_model.trained_mode,
        "flow_injection_days": list(range(1, max_lead + 1)),
        "spatial_noise": flow_model.spatial_noise,
        "ar1_noise": bool(getattr(flow_model, "ar1_noise", False)),
        "noise_ablation": NOISE_ABLATION or None,
        "ar1_source": AR1_SOURCE_SPEC if NOISE_ABLATION == "ar1" else None,
        "ar1_chain": None if flow_model.noise_sampler is None else {
            "rho_scale": flow_model.noise_sampler.ar1_rho_scale,
            "cutoff_degree": flow_model.noise_sampler.ar1_cutoff_degree,
            "rho_degree": flow_model.noise_sampler.ar1_rho_degree,
            "shared_scale": flow_model.noise_sampler.ar1_shared_scale,
            "taper_degree": flow_model.noise_sampler.ar1_taper_degree,
        },
        "perturbation_gain": {
            "atmosphere": PERTURBATION_GAIN, "surface": PERTURBATION_GAIN_SURFACE,
            "degree": PERTURBATION_GAIN_DEGREE, "ramp_lead": PERTURBATION_GAIN_RAMP,
        },
        "residual_mean_scale": {
            "atmosphere": RESIDUAL_MEAN_SCALE, "surface": RESIDUAL_MEAN_SCALE_SURFACE,
            "start_lead": RESIDUAL_MEAN_START, "end_lead": RESIDUAL_MEAN_END,
        },
        "spread_definition": "finite-ensemble-corrected RMS spread",
        "metrics": list(metrics),
        "timing": {
            # this job's ranks only (with SHARDS the shard that writes the metrics)
            "gpu": torch.cuda.get_device_name(device),
            "batch_size": BATCH_SIZE,
            "timed_init_dates": int(timing[2].item()),
            "forecast_seconds_per_init": round(timing[0].item() / max(timing[2].item(), 1.0), 2),
            "wall_seconds_per_init": round(timing[1].item() / max(timing[2].item(), 1.0), 2),
        },
    }
    with open(out_dir / "manifest.yaml", "w") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False)
    print(f"Timing on {manifest['timing']['gpu']}: {manifest['timing']}")
    print(f"Saved ensemble metrics and manifest to {out_dir}")

    for k, (sub_lead, sub_week) in subset_accs.items():
        total = k + int(CONTROL_MEMBER)
        sub_dir = out_dir / f"m{total}"
        sub_dir.mkdir(exist_ok=True)
        write_scores(sub_dir, sub_lead, sub_week, channel_names)
        sub_manifest = {key: value for key, value in manifest.items() if key != "timing"}  # no rollout of its own
        sub_manifest.update(members_per_model=total, total_members=total, metrics=list(subset_metrics),
                            subset_of=f"first {k} of the {MEMBERS_PER_MODEL} perturbed members of {ENSEMBLE_NAME}")
        with open(sub_dir / "manifest.yaml", "w") as handle:
            yaml.safe_dump(sub_manifest, handle, sort_keys=False)
        print(f"Saved the {total}-member subset to {sub_dir}")


def member_subset(members, k):
    """First k perturbed members and the control, which follows all perturbed members."""
    return torch.cat([members[:, :k], members[:, MEMBERS_PER_MODEL:]], dim=1)


def write_scores(out_dir, lead_acc, week_acc, channel_names):
    for name, values in lead_acc.finalize().items():
        frame = pd.DataFrame(values, index=EVAL_LEADS, columns=channel_names)
        frame.index.name = "lead_days"
        frame.to_csv(out_dir / f"{name}.csv")
    if week_acc is not None:
        rows = {}
        for name, values in week_acc.finalize().items():
            for window_idx, window in enumerate(WINDOWS):
                rows[f"{window}_{name}"] = values[window_idx]
        pd.DataFrame(rows, index=channel_names).T.to_csv(out_dir / "biweekly.csv")


def main(args):
    fabric = Fabric(accelerator="gpu", devices=DEVICES, strategy="ddp")
    fabric.launch()
    run(args, fabric)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["rmse"],
        help="Metrics or groups: deterministic, physics, probabilistic, chaosbench, all",
    )
    main(parser.parse_args())
