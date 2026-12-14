# SPDX-License-Identifier: GPL-3.0-only
# Modified for VistaCast (2026-12-14). The MS-SSIM, spectral and CRPS metrics
# adapt code from https://github.com/leap-stc/ChaosBench.
# Changes include channel masks, shared spectral calculations and sorted ensemble CRPS.

import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xarray as xr
from torch import amp

from makani.utils import comm
from makani.utils.losses.base_loss import SpectralBaseLoss
from physicsnemo.distributed.mappings import reduce_from_parallel_region

from vistacast import config, masks


def get_adjusting_weights():
    pole = config.LAT_WEIGHT_POLE
    step = config.LAT_WEIGHT_STEP
    latitudes = torch.arange(-pole, pole + step, step)
    weights = torch.cos(torch.deg2rad(latitudes))
    return weights[None, :, None].to(config.device)


def _apply_latitude_weights(values, weights):
    if weights is None:
        return values

    weights = weights.to(device=values.device, dtype=values.dtype)
    weights = weights.view(*([1] * (values.ndim - weights.ndim)), *weights.shape)
    return weights.size(-2) * (weights / torch.sum(weights)) * values


def masked_sum_count(values, valid_mask=None, dim=None, weights=None):
    """Sum already latitude-weighted values and their matching valid weights."""
    values = masks.mask_torch_values(values, valid_mask)
    finite = torch.isfinite(values)
    clean_values = torch.where(finite, values, torch.zeros_like(values))
    valid_weights = _apply_latitude_weights(finite.to(values.dtype), weights)
    return clean_values.sum(dim=dim), valid_weights.sum(dim=dim)


def _masked_nanmean(values, valid_mask=None, dim=None, weights=None):
    total, count = masked_sum_count(values, valid_mask, dim, weights)
    mean = total / count.clamp_min(torch.finfo(values.dtype).tiny)
    return torch.where(count > 0, mean, torch.full_like(mean, torch.nan))


class RMSE(nn.Module):
    def __init__(self, lat_adjusted=True):
        super().__init__()
        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None

    def forward(self, predictions, targets, reduce_dims=None, valid_mask=None):
        squared_diff = (predictions - targets) ** 2
        squared_diff = _apply_latitude_weights(squared_diff, self.weights)
        mse = _masked_nanmean(squared_diff, valid_mask=valid_mask, dim=reduce_dims, weights=self.weights)
        return torch.sqrt(mse)


class MSE(nn.Module):
    def __init__(self, lat_adjusted=False):
        super().__init__()
        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None

    def forward(self, predictions, targets, valid_mask=None, reduce_dims=None):
        squared_diff = (predictions - targets) ** 2
        squared_diff = _apply_latitude_weights(squared_diff, self.weights)
        return _masked_nanmean(squared_diff, valid_mask=valid_mask, dim=reduce_dims, weights=self.weights)


class AdaptiveMSE(nn.Module):
    """MeanFlow's magnitude-based loss weighting.

    Each sample's squared error is divided by its own magnitude, taken as a constant, so
    that the heavy-tailed derivative term in the iMF target cannot dominate the gradient.
    With power one half the objective behaves like an L2 norm rather than its square.
    """

    def __init__(self, lat_adjusted=True, power=0.5, eps=1e-3):
        super().__init__()
        self.mse = MSE(lat_adjusted=lat_adjusted)
        self.power = power
        self.eps = eps

    def forward(self, predictions, targets, valid_mask=None):
        per_sample = self.mse(predictions, targets, valid_mask=valid_mask, reduce_dims=(1, 2, 3))
        weight = (per_sample.detach() + self.eps).pow(-self.power)
        return (weight * per_sample).mean()


# Evaluation metrics adapt ChaosBench's criterion definitions to this project's channel layout, land/sea masks, and lead-wise CSV aggregation.
class Bias(nn.Module):
    """Mean forecast bias"""

    def __init__(self, lat_adjusted=True):
        super().__init__()
        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None

    def forward(self, predictions, targets, valid_mask=None, reduce_dims=None):
        bias = _apply_latitude_weights(predictions - targets, self.weights)
        return _masked_nanmean(bias, valid_mask=valid_mask, dim=reduce_dims, weights=self.weights)


def _as_timestamp_list(timestamps):
    if isinstance(timestamps, torch.Tensor):
        values = timestamps.detach().cpu().reshape(-1).tolist()
    elif hasattr(timestamps, "reshape") and hasattr(timestamps, "tolist"):
        values = timestamps.reshape(-1).tolist()
    else:
        values = list(timestamps)
    return [
        pd.Timestamp(int(value)) if isinstance(value, (int, np.integer)) else pd.Timestamp(value)
        for value in values
    ]


def _noleap_dayofyear(timestamp) -> int:
    ts = pd.Timestamp(timestamp)
    if ts.is_leap_year and ts.month == 2 and ts.day == 29:
        return 59
    doy = ts.dayofyear
    if ts.is_leap_year and ts.month > 2:
        doy -= 1
    return int(doy)


def _channel_mean_key(channel_name):
    if "-" in channel_name:
        short_name, level = channel_name.split("-", 1)
        return f"{config.SHORT_TO_LONG_NAME_MAP[short_name]}_mean", int(level)
    if channel_name == "total_precipitation_24hr":
        return "total_precipitation_mean", None
    return f"{channel_name}_mean", None


def _channel_sigma_keys(channel_name):
    if "-" in channel_name:
        short_name, level = channel_name.split("-", 1)
        long_name = config.SHORT_TO_LONG_NAME_MAP[short_name]
        return [f"{long_name}_sigma", f"{long_name}_std"], int(level)
    if channel_name == "total_precipitation_24hr":
        return ["total_precipitation_sigma", "total_precipitation_std"], None
    return [f"{channel_name}_sigma", f"{channel_name}_std"], None


class DailyClimatology:
    """Daily spatial climatology for ACC and CRPSS."""

    def __init__(self, path=None):
        self.path = Path(config.DAILY_CLIM_PATH if path is None else path)
        self.dataset = xr.open_dataset(self.path, engine="zarr")

    def _coord_name(self):
        for name in ("doy", "dayofyear", "day_of_year"):
            if name in self.dataset.coords or name in self.dataset.dims:
                return name
        raise KeyError(f"{self.path} has no doy/dayofyear/day_of_year coordinate")

    def _select_unified(self, channel_names, doys, statistic):
        data_name = "sigma" if statistic == "sigma" else "mean"
        if data_name not in self.dataset:
            return None
        data = self.dataset[data_name]
        if "param" not in data.dims and "variable" not in data.dims:
            return None
        param_dim = "param" if "param" in data.dims else "variable"
        coord = self._coord_name()
        values = [
            data.sel({param_dim: name, coord: doys}).transpose(coord, "latitude", "longitude").values
            for name in channel_names
        ]
        return np.stack(values, axis=1)

    def _select_project_fields(self, channel_names, doys, statistic):
        coord = self._coord_name()
        values = []
        for name in channel_names:
            if statistic == "mean":
                data_name, level = _channel_mean_key(name)
                candidate_names = [data_name]
            else:
                candidate_names, level = _channel_sigma_keys(name)
            data = None
            for candidate in candidate_names:
                if candidate in self.dataset:
                    data = self.dataset[candidate]
                    break
            if data is None:
                raise KeyError(f"Missing daily climatology {statistic} for channel '{name}' in {self.path}")
            if level is not None:
                data = data.sel(level=level)
            values.append(data.sel({coord: doys}).transpose(coord, "latitude", "longitude").values)
        return np.stack(values, axis=1)

    def get(self, channel_names, timestamps, step_idx, statistic, device, dtype=torch.float32):
        doys = [
            _noleap_dayofyear(timestamp + pd.Timedelta(days=int(step_idx) + 1))
            for timestamp in _as_timestamp_list(timestamps)
        ]
        values = self._select_unified(channel_names, doys, statistic)
        if values is None:
            values = self._select_project_fields(channel_names, doys, statistic)
        return torch.from_numpy(values.astype(np.float32, copy=False)).to(device=device, dtype=dtype)


class ACC(nn.Module):
    """Anomaly correlation coefficient"""

    def __init__(self, lat_adjusted=True):
        super().__init__()
        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None

    def forward(self, predictions, targets, climatology, valid_mask=None):
        pred_anom = predictions - climatology
        target_anom = targets - climatology
        pred_anom = masks.mask_torch_values(pred_anom, valid_mask)
        target_anom = masks.mask_torch_values(target_anom, valid_mask)
        valid = torch.isfinite(pred_anom) & torch.isfinite(target_anom)
        pred_anom = torch.where(valid, pred_anom, torch.zeros_like(pred_anom))
        target_anom = torch.where(valid, target_anom, torch.zeros_like(target_anom))
        numerator = torch.sum(_apply_latitude_weights(pred_anom * target_anom, self.weights))
        pred_energy = torch.sum(_apply_latitude_weights(pred_anom.square(), self.weights))
        target_energy = torch.sum(_apply_latitude_weights(target_anom.square(), self.weights))
        denominator = torch.sqrt(pred_energy * target_energy)
        return numerator / denominator.clamp_min(1e-10)


class MS_SSIM(nn.Module):
    """Multi-scale structural similarity, adapted from ChaosBench."""

    def __init__(
        self,
        data_range=255.0,
        kernel_size=11,
        sigma=1.5,
        weights=(0.0448, 0.2856, 0.3001, 0.2363, 0.1333),
        k1=0.01,
        k2=0.03,
    ):
        super().__init__()
        self.data_range = float(data_range)
        self.kernel_size = int(kernel_size)
        self.sigma = float(sigma)
        self.weights = tuple(weights)
        self.k1 = float(k1)
        self.k2 = float(k2)

    def rescale(self, values):
        values = values.unsqueeze(1)
        out = torch.zeros_like(values)
        for idx in range(values.size(0)):
            sample = values[idx]
            finite = torch.isfinite(sample)
            if not finite.any():
                continue
            sample_min = sample[finite].min()
            sample_max = sample[finite].max()
            out[idx] = self.data_range * (sample - sample_min) / (sample_max - sample_min).clamp_min(1e-6)
        return out

    def gaussian_1d(self, device, dtype):
        coords = torch.arange(self.kernel_size, device=device, dtype=dtype)
        coords -= self.kernel_size // 2
        kernel = torch.exp(-(coords ** 2) / (2 * self.sigma ** 2))
        kernel /= torch.nansum(kernel)
        return kernel.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def gaussian_filter(values, kernel):
        out = values
        for idx, size in enumerate(values.shape[2:]):
            if size >= kernel.shape[-1]:
                out = F.conv2d(
                    out,
                    weight=kernel.transpose(2 + idx, -1),
                    stride=1,
                    padding=0,
                    groups=values.shape[1],
                )
        return out

    def ssim(self, predictions, targets, kernel):
        c1 = (self.k1 * self.data_range) ** 2
        c2 = (self.k2 * self.data_range) ** 2
        mu_pred = self.gaussian_filter(predictions, kernel)
        mu_target = self.gaussian_filter(targets, kernel)
        sigma_pred = self.gaussian_filter(predictions * predictions, kernel) - mu_pred.pow(2)
        sigma_target = self.gaussian_filter(targets * targets, kernel) - mu_target.pow(2)
        sigma_cross = self.gaussian_filter(predictions * targets, kernel) - mu_pred * mu_target
        cs_map = (2 * sigma_cross + c2) / (sigma_pred + sigma_target + c2)
        ssim_map = ((2 * mu_pred * mu_target + c1) / (mu_pred.pow(2) + mu_target.pow(2) + c1)) * cs_map
        return torch.nanmean(ssim_map.flatten(2), dim=-1), torch.nanmean(cs_map.flatten(2), dim=-1)

    def sample_values(self, predictions, targets, valid_mask=None):
        predictions = masks.mask_torch_values(predictions, valid_mask)
        targets = masks.mask_torch_values(targets, valid_mask)
        pred_mean = torch.nanmean(predictions, dim=(-2, -1), keepdim=True)
        target_mean = torch.nanmean(targets, dim=(-2, -1), keepdim=True)
        predictions = torch.where(torch.isnan(predictions), pred_mean, predictions)
        targets = torch.where(torch.isnan(targets), target_mean, targets)
        predictions = self.rescale(predictions)
        targets = self.rescale(targets)
        kernel = self.gaussian_1d(predictions.device, predictions.dtype)
        kernel = kernel.repeat([predictions.shape[1]] + [1] * (predictions.dim() - 1))
        weights = predictions.new_tensor(self.weights)
        cs_values = []
        for idx in range(len(self.weights)):
            ssim_value, cs = self.ssim(predictions, targets, kernel)
            if idx < len(self.weights) - 1:
                cs_values.append(torch.relu(cs))
                padding = [size % 2 for size in predictions.shape[2:]]
                predictions = F.avg_pool2d(predictions, kernel_size=2, padding=padding)
                targets = F.avg_pool2d(targets, kernel_size=2, padding=padding)
        values = torch.stack(cs_values + [torch.relu(ssim_value)], dim=0)
        return torch.prod(values ** weights.view(-1, 1, 1), dim=0)

    def forward(self, predictions, targets, valid_mask=None):
        return torch.nanmean(self.sample_values(predictions, targets, valid_mask=valid_mask))


def _require_torchist():
    try:
        import torchist
    except ImportError as exc:
        raise ImportError("SpectralDiv/SpectralRes require torchist==1.0.1.") from exc
    return torchist


class _SpectralMetric(nn.Module):
    def __init__(self, percentile=0.9, input_shape=None, is_train=False):
        super().__init__()
        self.percentile = float(percentile)
        self.is_train = bool(is_train)
        input_shape = tuple(config.RESOLUTION if input_shape is None else input_shape)
        kx = torch.fft.fftfreq(input_shape[0]) * input_shape[0]
        ky = torch.fft.fftfreq(input_shape[1]) * input_shape[1]
        kx, ky = torch.meshgrid(kx, ky, indexing="ij")
        self.register_buffer("k", torch.sqrt(kx**2 + ky**2).reshape(-1), persistent=False)
        self.k_low = 0.5
        self.k_upp = torch.max(self.k).item()
        self.k_nbin = torch.arange(self.k_low, self.k_upp, 1).size(0)
        self.k_percentile_idx = int(self.k_nbin * self.percentile)

    def _spectrum(self, values):
        values = values.reshape(values.shape[0], -1, values.shape[-2], values.shape[-1])
        means = torch.nanmean(values, dim=(-2, -1), keepdim=True)
        values = torch.where(torch.isnan(values), means, values)
        power = torch.abs(torch.fft.fft2(values)) ** 2
        if self.is_train:
            return power / torch.nansum(power, dim=(-2, -1), keepdim=True).clamp_min(1e-12)

        torchist = _require_torchist()
        channels = power.size(1)
        flat_k = self.k.to(power.device).repeat(channels)
        counts = torchist.histogram(flat_k, self.k_nbin, self.k_low, self.k_upp)
        spectra = []
        for sample_power in power:
            bins = torchist.histogram(
                flat_k,
                self.k_nbin,
                self.k_low,
                self.k_upp,
                weights=sample_power.reshape(-1),
            )
            spectrum = bins[self.k_percentile_idx:] / counts[self.k_percentile_idx:].clamp_min(1e-12)
            spectra.append(spectrum / torch.nansum(spectrum).clamp_min(1e-12))
        return torch.stack(spectra)

    def _prepare(self, predictions, targets, valid_mask=None):
        predictions = masks.mask_torch_values(predictions, valid_mask)
        targets = masks.mask_torch_values(targets, valid_mask)
        return self._spectrum(predictions), self._spectrum(targets)


class SpectralDiv(_SpectralMetric):
    """High-wavenumber spectral divergence, adapted from ChaosBench."""

    def forward(self, predictions, targets, valid_mask=None):
        pred_spectrum, target_spectrum = self._prepare(predictions, targets, valid_mask=valid_mask)
        ratio = target_spectrum / pred_spectrum.clamp_min(1e-12)
        dims = tuple(range(1, target_spectrum.ndim))
        values = torch.nansum(target_spectrum * torch.log(torch.clamp(ratio, min=1e-9)), dim=dims)
        return torch.nanmean(values)


class SpectralRes(_SpectralMetric):
    """High-wavenumber spectral residual, adapted from ChaosBench."""

    def forward(self, predictions, targets, valid_mask=None):
        pred_spectrum, target_spectrum = self._prepare(predictions, targets, valid_mask=valid_mask)
        dims = tuple(range(1, target_spectrum.ndim))
        values = torch.sqrt(torch.nanmean(torch.square(pred_spectrum - target_spectrum), dim=dims))
        return torch.nanmean(values)


class CRPS(nn.Module):
    """Continuous ranked probability score, adapted from ChaosBench."""

    def __init__(self, lat_adjusted=True):
        super().__init__()
        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None

    def forward(self, predictions, targets, valid_mask=None, reduce_dims=None):
        predictions = _apply_latitude_weights(predictions, self.weights)
        targets = _apply_latitude_weights(targets, self.weights)
        predictions = masks.mask_torch_values(predictions, valid_mask)
        targets = masks.mask_torch_values(targets, valid_mask)
        n_members = predictions.size(1)
        sorted_predictions = torch.sort(predictions, dim=1).values
        ranks = torch.arange(1, n_members + 1, device=predictions.device, dtype=predictions.dtype)
        coeffs = (2 * ranks - n_members - 1).view(1, n_members, 1, 1, 1)
        term1 = torch.nanmean(torch.abs(predictions - targets.unsqueeze(1)), dim=1)
        term2 = torch.nansum(coeffs * sorted_predictions, dim=1) / float(n_members ** 2)
        return _masked_nanmean(term1 - term2, valid_mask=valid_mask, dim=reduce_dims, weights=self.weights)


class CRPSS(nn.Module):
    """CRPS skill score against Gaussian daily climatology."""

    def __init__(self, lat_adjusted=True):
        super().__init__()
        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None
        self.crps = CRPS(lat_adjusted=lat_adjusted)

    @staticmethod
    def gaussian_crps(targets, mean, sigma):
        sigma = sigma.clamp_min(1e-6)
        z = (targets - mean) / sigma
        normal_cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
        normal_pdf = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
        return sigma * (z * (2.0 * normal_cdf - 1.0) + 2.0 * normal_pdf - 1.0 / math.sqrt(math.pi))

    def forward(self, predictions, targets, climatology_mean, climatology_sigma, valid_mask=None):
        crps_forecast = self.crps(predictions, targets, valid_mask=valid_mask)
        crps_reference = _masked_nanmean(
            _apply_latitude_weights(self.gaussian_crps(targets, climatology_mean, climatology_sigma), self.weights),
            valid_mask, weights=self.weights,
        )
        return 1.0 - crps_forecast / crps_reference.clamp_min(1e-12)


class Spread(nn.Module):
    """Finite-ensemble-corrected RMS spread."""

    def __init__(self, lat_adjusted=True):
        super().__init__()
        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None

    def forward(
        self,
        predictions,
        targets=None,
        valid_mask=None,
        reduce_dims=None,
        return_variance=False,
    ):
        del targets
        n_members = predictions.size(1)
        if n_members < 2:
            raise ValueError("Spread requires at least two ensemble members")

        variance = torch.var(predictions, dim=1, correction=1)
        variance = variance * (n_members + 1.0) / n_members
        variance = _apply_latitude_weights(variance, self.weights)
        mean_variance = _masked_nanmean(variance, valid_mask=valid_mask, dim=reduce_dims, weights=self.weights)
        return mean_variance if return_variance else torch.sqrt(mean_variance)


class SSR(nn.Module):
    """Spread-skill ratio"""

    def __init__(self, lat_adjusted=True):
        super().__init__()
        self.spread = Spread(lat_adjusted=lat_adjusted)
        self.skill = RMSE(lat_adjusted=lat_adjusted)

    def forward(self, predictions, targets, valid_mask=None):
        skill = self.skill(predictions.mean(dim=1), targets, valid_mask=valid_mask)
        return self.spread(predictions, valid_mask=valid_mask) / skill.clamp_min(1e-12)


class AlmostFairEnsembleCRPS(nn.Module):
    """Differentiable almost-fair CRPS for finite training ensembles."""

    def __init__(self, alpha=0.95, lat_adjusted=True):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"Almost-fair CRPS alpha must be in [0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None

    def forward(self, predictions, targets, valid_mask=None):
        if predictions.dim() != 5:
            raise ValueError(
                f"AlmostFairEnsembleCRPS expects predictions with 5 dims [B, M, C, H, W], got {predictions.shape}"
            )
        if targets.dim() != 4:
            raise ValueError(
                f"AlmostFairEnsembleCRPS expects targets with 4 dims [B, C, H, W], got {targets.shape}"
            )

        n_members = predictions.size(1)
        if n_members < 2:
            raise ValueError("AlmostFairEnsembleCRPS requires at least two ensemble members")

        abs_error = torch.abs(predictions - targets.unsqueeze(1))
        term1 = torch.mean(abs_error, dim=1)

        coeffs = (
            2 * torch.arange(1, n_members + 1, device=predictions.device, dtype=predictions.dtype)
            - n_members
            - 1
        ).view(1, n_members, 1, 1, 1)
        sorted_predictions = torch.sort(predictions, dim=1).values
        finite_ensemble_correction = 1.0 + self.alpha / (n_members - 1)
        term2 = (
            finite_ensemble_correction
            * torch.sum(coeffs * sorted_predictions, dim=1)
            / float(n_members ** 2)
        )

        crps = _apply_latitude_weights(term1 - term2, self.weights)
        return _masked_nanmean(crps, valid_mask=valid_mask, weights=self.weights)


class SpectralAMSELoss(SpectralBaseLoss):
    """Adjusted spectral MSE loss from arXiv:2501.19374."""

    def __init__(
        self,
        img_shape: Tuple[int, int],
        crop_shape: Tuple[int, int],
        crop_offset: Tuple[int, int],
        channel_names: List[str],
        grid_type: str,
        spatial_distributed: Optional[bool] = False,
        **kwargs,
    ):
        super().__init__(
            img_shape=img_shape,
            crop_shape=crop_shape,
            crop_offset=crop_offset,
            channel_names=channel_names,
            grid_type=grid_type,
            spatial_distributed=spatial_distributed,
        )

    def forward(
        self,
        prd: torch.Tensor,
        tar: torch.Tensor,
        wgt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        prd = prd.float()
        tar = tar.float()
        with amp.autocast(device_type="cuda", enabled=False):
            xcoeffs = self.sht(prd)
            ycoeffs = self.sht(tar)

        xcoeffssq = torch.square(torch.abs(xcoeffs))
        ycoeffssq = torch.square(torch.abs(ycoeffs))
        xycohcoeffssq = torch.real(xcoeffs * ycoeffs.conj())

        if wgt is not None:
            xcoeffssq = xcoeffssq * wgt
            ycoeffssq = ycoeffssq * wgt
            xycohcoeffssq = xycohcoeffssq * wgt

        if comm.get_rank("w") == 0:
            xnorm2 = xcoeffssq[..., 0] + 2 * torch.sum(xcoeffssq[..., 1:], dim=-1)
            ynorm2 = ycoeffssq[..., 0] + 2 * torch.sum(ycoeffssq[..., 1:], dim=-1)
            xycoh = xycohcoeffssq[..., 0] + 2 * torch.sum(xycohcoeffssq[..., 1:], dim=-1)
        else:
            xnorm2 = 2 * torch.sum(xcoeffssq, dim=-1)
            ynorm2 = 2 * torch.sum(ycoeffssq, dim=-1)
            xycoh = 2 * torch.sum(xycohcoeffssq, dim=-1)

        if self.spatial_distributed and comm.get_size("w") > 1:
            xnorm2 = reduce_from_parallel_region(xnorm2, "w")
            ynorm2 = reduce_from_parallel_region(ynorm2, "w")
            xycoh = reduce_from_parallel_region(xycoh, "w")

        xnorm = torch.sqrt(xnorm2)
        ynorm = torch.sqrt(ynorm2)
        xycoh = xycoh / (xnorm * ynorm)

        loss = torch.square(xnorm - ynorm) + 2 * torch.maximum(xnorm2, ynorm2) * (1 - xycoh)
        loss = torch.sum(loss, dim=-1)
        if self.spatial_distributed and comm.get_size("h") > 1:
            loss = reduce_from_parallel_region(loss, "h")

        return loss
