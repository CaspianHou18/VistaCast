"""Estimate one-step residual spectra for the colored flow source distribution."""

import json
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch
import torch_harmonics as th
from scipy.optimize import curve_fit
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))

from vistacast import config, dataset, masks, pred_dataset

# ----------------------------------------------------------------- options
YEARS = list(range(1979, 2020))
INIT_STRIDE = 1
DUMP_DIR = config.ONE_STEP_DUMP_DIR
SIGMA_FILE = DUMP_DIR / "residual_stats.h5"
# The variance map is kept at grid resolution.
OUT_FILE = DUMP_DIR / "residual_spectral_stats.h5"
ATMO_VARS = ["z", "q", "t", "u", "v"]
SURFACE_VARS = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "mean_sea_level_pressure",
    "total_column_water_vapour",
    "mean_top_net_long_wave_radiation_flux",
    "sea_surface_temperature",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
]
MAX_TEMPORAL_LAG = 7
PREFETCH_WORKERS = 7
SHT_LMAX = config.RESOLUTION[0]
SHT_MMAX = config.RESOLUTION[1] // 2 + 1
DEVICE = config.device
# ---------------------------------------------------------------------------


def _read_residual(task, era5_paths, atmo_long_names, normalization, n_atmo, sigma, valid_mask):
    file_path, timestamp = task
    valid_time = timestamp + np.timedelta64(1, "D")
    if valid_time not in era5_paths:
        return timestamp, None
    with h5py.File(file_path, "r") as f:
        pred = f["preds"][0].astype(np.float32)
    truth = pred_dataset.read_state(era5_paths[valid_time], atmo_long_names, SURFACE_VARS)
    atmo_mean, atmo_std, surf_mean, surf_std = normalization
    truth[:n_atmo] = (truth[:n_atmo] - atmo_mean[0]) / atmo_std[0]
    truth[n_atmo:] = (truth[n_atmo:] - surf_mean[0]) / surf_std[0]
    truth = np.nan_to_num(truth, nan=0.0, posinf=0.0, neginf=0.0)
    if valid_mask is not None:
        truth = truth * valid_mask[0]
    residual = (truth - pred) / sigma[:, None, None]
    return timestamp, residual.astype(np.float32, copy=False)


def _fit_temporal_model(correlations):
    gaps = np.arange(1, correlations.shape[0] + 1, dtype=np.float64)
    rho = np.zeros(correlations.shape[1], dtype=np.float32)
    shared = np.zeros_like(rho)

    def model(gap, rho_value, shared_value):
        return shared_value + (1.0 - shared_value) * rho_value**gap

    for degree in range(correlations.shape[1]):
        values = correlations[:, degree]
        valid = np.isfinite(values)
        if valid.sum() < 2:
            rho[degree] = np.clip(values[valid][0] if valid.any() else 0.0, 0.0, 0.999)
            continue
        try:
            params, _ = curve_fit(
                model,
                gaps[valid],
                values[valid],
                p0=(np.clip(values[valid][0], 0.0, 0.95), 0.0),
                bounds=((0.0, 0.0), (0.999, 1.0)),
                maxfev=5000,
            )
            rho[degree], shared[degree] = params
        except RuntimeError:
            rho[degree] = np.clip(values[valid][0], 0.0, 0.999)
    return rho, shared


def main():
    dump = pred_dataset.PredTransitionDump(DUMP_DIR, YEARS)
    era5_paths = pred_dataset.scan_era5_paths(YEARS + [max(YEARS) + 1])
    atmo_vars = config.normalize_atmo_vars(ATMO_VARS)
    atmo_long_names = config.get_atmo_long_names(atmo_vars)
    channel_names = config.build_atmospheric_channels(atmo_vars) + SURFACE_VARS
    if dump.channel_names != channel_names:
        raise ValueError("Dump channels do not match residual-spectra channels")
    valid_mask = masks.get_channel_valid_mask(channel_names)
    normalization = dataset._load_normalization_arrays(
        Path(config.NORMALIZATION_FILE_DIR), atmo_vars, SURFACE_VARS
    )
    n_atmo = normalization[0].shape[1]
    _, sigma = pred_dataset.load_residual_stats(SIGMA_FILE, channel_names)
    n_channels = len(channel_names)

    sht = th.RealSHT(*config.RESOLUTION, lmax=SHT_LMAX, mmax=SHT_MMAX, grid="equiangular").float().to(DEVICE)
    degree_count, order_count = sht.lmax, sht.mmax
    m_weight = torch.ones(order_count, dtype=torch.float64, device=DEVICE)
    m_weight[1:] = 2.0

    V_sum = torch.zeros(degree_count, n_channels, n_channels, dtype=torch.float64, device=DEVICE)
    var_sum = torch.zeros(n_channels, *config.RESOLUTION, dtype=torch.float64, device=DEVICE)
    pair_num = torch.zeros(MAX_TEMPORAL_LAG, degree_count, n_channels, dtype=torch.float64, device=DEVICE)
    pair_left = torch.zeros_like(pair_num)
    pair_right = torch.zeros_like(pair_num)
    pair_count = torch.zeros(MAX_TEMPORAL_LAG, dtype=torch.float64, device=DEVICE)
    history = deque(maxlen=MAX_TEMPORAL_LAG)
    sample_count = 0

    tasks = [
        (dump.files[i], dump.timestamps[i])
        for i in range(0, len(dump.files), INIT_STRIDE)
    ]
    reader_args = (era5_paths, atmo_long_names, normalization, n_atmo, sigma, valid_mask)
    with ThreadPoolExecutor(max_workers=PREFETCH_WORKERS) as pool:
        results = pool.map(lambda task: _read_residual(task, *reader_args), tasks)
        for timestamp, residual in tqdm(results, total=len(tasks)):
            if residual is None:
                continue
            values = torch.from_numpy(residual).to(DEVICE)
            var_sum += values.double().square()
            coeffs = sht(values).reshape(n_channels, degree_count, order_count)
            real, imag = coeffs.real.double(), coeffs.imag.double()
            V_sum += torch.einsum("clm,dlm,m->lcd", real, real, m_weight)
            V_sum += torch.einsum("clm,dlm,m->lcd", imag, imag, m_weight)

            current_power = torch.einsum("clm,clm,m->lc", real, real, m_weight)
            current_power += torch.einsum("clm,clm,m->lc", imag, imag, m_weight)
            for previous_timestamp, previous_real, previous_imag, previous_power in history:
                lag = int((timestamp - previous_timestamp) / np.timedelta64(1, "D"))
                if not 1 <= lag <= MAX_TEMPORAL_LAG:
                    continue
                cross = torch.einsum("clm,clm,m->lc", previous_real, real, m_weight)
                cross += torch.einsum("clm,clm,m->lc", previous_imag, imag, m_weight)
                pair_num[lag - 1] += cross
                pair_left[lag - 1] += previous_power
                pair_right[lag - 1] += current_power
                pair_count[lag - 1] += 1
            history.append((timestamp, real, imag, current_power))
            sample_count += 1

    degree_norm = (2.0 * torch.arange(degree_count, device=DEVICE, dtype=torch.float64) + 1.0)
    V = (V_sum / (degree_norm[:, None, None] * max(sample_count, 1))).cpu().numpy()

    # The variance map is kept at grid resolution. A spectral truncation rings at the
    # coastlines and the ice edge, which leaves holes and overshoots in the maps of the
    # land- and sea-only channels; 41 years of days per grid point need no smoothing.
    var_map = var_sum / max(sample_count, 1)
    lat = np.arange(
        -config.LAT_WEIGHT_POLE,
        config.LAT_WEIGHT_POLE + config.LAT_WEIGHT_STEP,
        config.LAT_WEIGHT_STEP,
    )
    lat_weight = torch.from_numpy(np.cos(np.deg2rad(lat))).to(DEVICE).view(1, -1, 1)
    channel_mean = (var_map * lat_weight).sum(dim=(-2, -1)) / (lat_weight.sum() * var_map.shape[-1])
    var_map = (var_map / channel_mean.clamp_min(1e-12)[:, None, None]).float().cpu().numpy()

    # The temporal model is fitted to the correlations pooled over the channels; the
    # per-channel ones are saved beside it as a diagnostic.
    missing = pair_count.cpu().numpy() == 0
    correlations = (pair_num.sum(-1) / (pair_left.sum(-1) * pair_right.sum(-1)).clamp_min(1e-24).sqrt()).cpu().numpy()
    correlations[missing] = np.nan
    channel_correlations = (pair_num / (pair_left * pair_right).clamp_min(1e-24).sqrt()).cpu().numpy()
    channel_correlations[missing] = np.nan
    rho_l, shared_l = _fit_temporal_model(correlations)

    with h5py.File(OUT_FILE, "w") as f:
        f.create_dataset("V", data=V.astype(np.float32))
        f.create_dataset("var_map", data=var_map.astype(np.float32))
        f.create_dataset("rho_l", data=rho_l)
        f.create_dataset("shared_l", data=shared_l)
        f.create_dataset("corr_raw", data=correlations.astype(np.float32))
        f.create_dataset("corr_raw_channel", data=channel_correlations.astype(np.float32))    # (lag, degree, channel)
        f.create_dataset("corr_gaps", data=np.arange(1, MAX_TEMPORAL_LAG + 1, dtype=np.int64))
        f.attrs["channels"] = json.dumps(channel_names)
        f.attrs["years"] = json.dumps(YEARS)
        f.attrs["init_stride"] = INIT_STRIDE
        f.attrs["sample_count"] = sample_count
        f.attrs["sht_lmax"] = degree_count
        f.attrs["sht_mmax"] = order_count
    print(f"Saved one-step residual spectral stats to {OUT_FILE}")


if __name__ == "__main__":
    main()
