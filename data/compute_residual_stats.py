"""Compute channel statistics of normalized-space one-step forecast residuals."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))

from vistacast import config, dataset, masks, pred_dataset

# ----------------------------------------------------------------- options
YEARS = list(range(1979, 2020))
INIT_STRIDE = 1
NUM_WORKERS = 7
CHUNKSIZE = 4
DUMP_DIR = config.ONE_STEP_DUMP_DIR
OUT_FILE = DUMP_DIR / "residual_stats.h5"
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
# ---------------------------------------------------------------------------

_worker = {}


def _init_worker(era5_paths, atmo_long_names, surface_vars, means, stds, n_atmo, weight_map):
    _worker.update(
        era5_paths=era5_paths,
        atmo_long_names=atmo_long_names,
        surface_vars=surface_vars,
        means=means,
        stds=stds,
        n_atmo=n_atmo,
        weight_map=weight_map,
    )


def _normalized_truth(timestamp):
    state = pred_dataset.read_state(
        _worker["era5_paths"][timestamp], _worker["atmo_long_names"], _worker["surface_vars"]
    )
    n_atmo = _worker["n_atmo"]
    atmo_mean, surf_mean = _worker["means"]
    atmo_std, surf_std = _worker["stds"]
    state[:n_atmo] = (state[:n_atmo] - atmo_mean[0]) / atmo_std[0]
    state[n_atmo:] = (state[n_atmo:] - surf_mean[0]) / surf_std[0]
    return np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_sample(task):
    file_path, timestamp = task
    valid_time = timestamp + np.timedelta64(1, "D")
    if valid_time not in _worker["era5_paths"]:
        return None
    with h5py.File(file_path, "r") as f:
        pred = f["preds"][0].astype(np.float32)
    residual = _normalized_truth(valid_time) - pred
    weighted = _worker["weight_map"] * residual
    return (
        weighted.reshape(weighted.shape[0], -1).sum(axis=1),
        (weighted * residual).reshape(weighted.shape[0], -1).sum(axis=1),
    )


def main():
    dump = pred_dataset.PredTransitionDump(DUMP_DIR, YEARS)
    era5_paths = pred_dataset.scan_era5_paths(YEARS + [max(YEARS) + 1])
    atmo_vars = config.normalize_atmo_vars(ATMO_VARS)
    atmo_long_names = config.get_atmo_long_names(atmo_vars)
    channel_names = config.build_atmospheric_channels(atmo_vars) + SURFACE_VARS
    if dump.channel_names != channel_names:
        raise ValueError("Dump channels do not match residual-stat channels")
    atmo_mean, atmo_std, surf_mean, surf_std = dataset._load_normalization_arrays(
        Path(config.NORMALIZATION_FILE_DIR), atmo_vars, SURFACE_VARS
    )
    n_atmo = atmo_mean.shape[1]

    lat = np.arange(
        -config.LAT_WEIGHT_POLE,
        config.LAT_WEIGHT_POLE + config.LAT_WEIGHT_STEP,
        config.LAT_WEIGHT_STEP,
    )
    lat_weights = np.cos(np.deg2rad(lat))[:, None]
    weight_map = np.broadcast_to(lat_weights, config.RESOLUTION)[None].repeat(len(channel_names), axis=0)
    valid_mask = masks.get_channel_valid_mask(channel_names)
    if valid_mask is not None:
        weight_map = weight_map * valid_mask[0]
    weight_total = weight_map.reshape(len(channel_names), -1).sum(axis=1)

    tasks = [
        (dump.files[i], dump.timestamps[i])
        for i in range(0, len(dump.files), INIT_STRIDE)
    ]
    worker_args = (
        era5_paths,
        atmo_long_names,
        SURFACE_VARS,
        (atmo_mean, surf_mean),
        (atmo_std, surf_std),
        n_atmo,
        weight_map,
    )
    sum_r = np.zeros(len(channel_names), dtype=np.float64)
    sum_r2 = np.zeros(len(channel_names), dtype=np.float64)
    count = 0

    if NUM_WORKERS > 1:
        with ProcessPoolExecutor(max_workers=NUM_WORKERS, initializer=_init_worker, initargs=worker_args) as pool:
            results = pool.map(_compute_sample, tasks, chunksize=CHUNKSIZE)
            for result in tqdm(results, total=len(tasks)):
                if result is not None:
                    sum_r += result[0]
                    sum_r2 += result[1]
                    count += 1
    else:
        _init_worker(*worker_args)
        for task in tqdm(tasks):
            result = _compute_sample(task)
            if result is not None:
                sum_r += result[0]
                sum_r2 += result[1]
                count += 1

    total_weight = weight_total * max(count, 1)
    mean = sum_r / total_weight
    var = sum_r2 / total_weight - mean**2
    std = np.sqrt(np.clip(var, 0.0, None))
    with h5py.File(OUT_FILE, "w") as f:
        f.create_dataset("residual_mean", data=mean.astype(np.float32))
        f.create_dataset("residual_std", data=std.astype(np.float32))
        f.attrs["channels"] = json.dumps(channel_names)
        f.attrs["years"] = json.dumps(YEARS)
        f.attrs["init_stride"] = INIT_STRIDE
        f.attrs["init_count"] = count

    print(f"Saved residual stats to {OUT_FILE}")
    print(f"Channel-mean one-step residual std = {std.mean():.4f} (n={count})")


if __name__ == "__main__":
    main()
