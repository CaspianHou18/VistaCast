import math
import re
import json
from pathlib import Path
from typing import List, Optional

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import xarray as xr

from vistacast import calendar_features, config, dataset, masks


SCHEMA = "daily_transition_v1"
DUMP_DEPTHS = (1, 2, 3, 4)    # rollout depths stored per init date by data/dump_forecasts.py


def scan_era5_paths(years):
    paths = {}
    for year in sorted(set(int(y) for y in years)):
        year_dir = Path(config.DATA_DIR) / str(year)
        if not year_dir.exists():
            continue
        pattern = rf".*{year}\d{{4}}\.zarr$"
        for path in year_dir.glob("*.zarr"):
            if re.match(pattern, path.name):
                paths[pd.to_datetime(path.stem).to_datetime64()] = path
    return paths


def read_state(path, atmo_long_names, surface_vars):
    with xr.open_dataset(path, engine="zarr", chunks={}) as ds:
        atmo = ds[atmo_long_names].sel(level=config.PRESSURE_LEVELS).to_array()
        atmo = atmo.transpose("level", "variable", "latitude", "longitude").values
        parts = [atmo.reshape(-1, *atmo.shape[-2:])]
        if surface_vars:
            surf = ds[surface_vars].to_array()
            parts.append(surf.transpose("variable", "latitude", "longitude").values)
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def load_residual_stats(stats_file, channel_names=None):
    with h5py.File(stats_file, "r") as f:
        stats_channels = json.loads(f.attrs.get("channels", "[]"))
        mean = f["residual_mean"][:].astype(np.float32)
        std = f["residual_std"][:].astype(np.float32)
    if channel_names is not None and stats_channels != list(channel_names):
        raise ValueError("Residual-stat channels do not match the model channels")
    return mean, np.clip(std, 1e-6, None)


def doy_phase(timestamp):
    return 2.0 * math.pi * calendar_features._no_leap_doy_index(pd.Timestamp(timestamp)) / 365.0


class PredTransitionDump:
    def __init__(self, dump_dir, years):
        self.dump_dir = Path(dump_dir)
        self.files = []
        for year in sorted(set(int(y) for y in years)):
            year_dir = self.dump_dir / str(year)
            if year_dir.exists():
                self.files.extend(sorted(year_dir.glob("*.h5")))
        if not self.files:
            raise FileNotFoundError(f"No daily-transition dump files found under {self.dump_dir} for years {years}")

        with h5py.File(self.files[0], "r") as f:
            if f.attrs.get("schema") != SCHEMA:
                raise ValueError(f"{self.files[0]} is not a {SCHEMA} dump")
            self.channel_names = json.loads(f.attrs["channels"])
            self.model_name = str(f.attrs["model_name"])
            self.version_num = int(f.attrs["version_num"])
            if json.loads(f.attrs.get("depths", "[]")) != list(DUMP_DEPTHS):
                raise ValueError(f"{self.files[0]} does not contain the depth {list(DUMP_DEPTHS)} predictions")
        self.timestamps = [pd.to_datetime(path.stem).to_datetime64() for path in self.files]

    def read(self, file_idx):
        with h5py.File(self.files[file_idx], "r") as f:
            return f["preds"][:].astype(np.float32)


class PredResidualDataset(Dataset):
    """Deterministic transition residuals at the dumped depths (1--4) for iMF pretraining."""

    def __init__(
        self,
        years: List[int],
        dump_dir,
        stats_file=None,
        atmo_vars: Optional[List[str]] = None,
        surface_vars: List[str] = [],
        depths=(1,),
    ):
        self.dump = PredTransitionDump(dump_dir, years)
        stats_file = stats_file or (Path(dump_dir) / "residual_stats.h5")

        self.atmo_vars_short = config.normalize_atmo_vars(atmo_vars)
        self.atmo_long_names = config.get_atmo_long_names(self.atmo_vars_short)
        self.surface_vars = list(surface_vars)
        self.depths = tuple(int(depth) for depth in depths)
        if not set(self.depths).issubset(DUMP_DEPTHS):
            raise ValueError(f"depths must be drawn from {DUMP_DEPTHS}; got {self.depths}")
        self.atmo_mean, self.atmo_std, self.surface_mean, self.surface_std = dataset._load_normalization_arrays(
            Path(config.NORMALIZATION_FILE_DIR), self.atmo_vars_short, self.surface_vars
        )
        self.channel_names = config.build_atmospheric_channels(self.atmo_vars_short) + self.surface_vars
        _, self.sigma = load_residual_stats(stats_file, self.channel_names)
        if self.dump.channel_names != self.channel_names:
            raise ValueError("Dump channels do not match the flow dataset channels")
        expected_shape = (len(self.channel_names),)
        if self.sigma.shape != expected_shape:
            raise ValueError(f"Expected residual std shape {expected_shape}, got {self.sigma.shape}")
        self.valid_mask = masks.get_channel_valid_mask(self.channel_names)

        self.era5_paths = scan_era5_paths(list(years) + [max(years) + 1])
        day = np.timedelta64(1, "D")
        self.samples = [
            (file_idx, depth)
            for file_idx, timestamp in enumerate(self.dump.timestamps)
            for depth in self.depths
            if timestamp in self.era5_paths and timestamp + depth * day in self.era5_paths
        ]

    def __len__(self):
        return len(self.samples)

    def _read_normalized_state(self, timestamp):
        state = read_state(self.era5_paths[timestamp], self.atmo_long_names, self.surface_vars)
        n_atmo = self.atmo_mean.shape[1]
        state[:n_atmo] = (state[:n_atmo] - self.atmo_mean[0]) / self.atmo_std[0]
        if self.surface_vars:
            state[n_atmo:] = (state[n_atmo:] - self.surface_mean[0]) / self.surface_std[0]
        if self.valid_mask is not None:
            state = state * self.valid_mask[0]
        return np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)

    def __getitem__(self, idx):
        file_idx, depth = self.samples[idx]
        timestamp = self.dump.timestamps[file_idx]
        next_timestamp = timestamp + np.timedelta64(depth, "D")
        preds = self.dump.read(file_idx)
        state = self._read_normalized_state(timestamp) if depth == 1 else preds[depth - 2]
        truth = self._read_normalized_state(next_timestamp)
        pred = preds[depth - 1]
        residual = (truth - pred) / self.sigma[:, None, None]
        if self.valid_mask is not None:
            residual = residual * self.valid_mask[0]

        phase = doy_phase(next_timestamp)
        item = {
            "timestamp": timestamp.astype("datetime64[ns]").astype(np.int64),
            "depth": depth,
            "doy_sin": np.float32(math.sin(phase)),
            "doy_cos": np.float32(math.cos(phase)),
            "state": torch.from_numpy(state),
            "pred": torch.from_numpy(pred),
            "target": torch.from_numpy(residual.astype(np.float32, copy=False)),
        }
        return item
