import torch
from torch.utils.data import Dataset
from typing import List, Optional
from pathlib import Path
import xarray as xr
import numpy as np
import re
import pandas as pd

from vistacast import config, masks


def select_initialization_indices(
    timestamps,
    first_idx,
    lead_time,
    n_step,
    first_init_date=None,
    last_target_date=None,
):
    if first_init_date is not None:
        first_init_date = pd.Timestamp(first_init_date).to_datetime64()
    if last_target_date is not None:
        last_target_date = pd.Timestamp(last_target_date).to_datetime64()
    return [
        idx
        for idx in range(first_idx, len(timestamps) - lead_time - n_step + 1)
        if (first_init_date is None or timestamps[idx] >= first_init_date)
        and (
            last_target_date is None
            or timestamps[idx + lead_time + n_step - 1] <= last_target_date
        )
    ]


def _load_normalization_arrays(
    normalization_file: Path,
    atmo_vars: List[str],
    surface_vars: List[str],
):
    atmo_long_names = config.get_atmo_long_names(atmo_vars)
    atmo_mean_vars = [f'{var}_mean' for var in atmo_long_names]
    atmo_std_vars = [f'{var}_std' for var in atmo_long_names]

    normalization = xr.open_zarr(normalization_file)
    try:
        atmo_mean = normalization[atmo_mean_vars].sel(level=config.PRESSURE_LEVELS).to_array(dim='variable')
        atmo_std = normalization[atmo_std_vars].sel(level=config.PRESSURE_LEVELS).to_array(dim='variable')

        # Channel order matches config.build_atmospheric_channels:
        # pressure level is the outer loop, variable is the inner loop.
        atmo_mean = atmo_mean.transpose('level', 'variable').values.reshape(1, -1, 1, 1).astype(np.float32)
        atmo_std = atmo_std.transpose('level', 'variable').values.reshape(1, -1, 1, 1).astype(np.float32)

        surface_mean = None
        surface_std = None
        if surface_vars:
            surface_mean_vars = [f'{var}_mean' for var in surface_vars]
            surface_std_vars = [f'{var}_std' for var in surface_vars]
            surface_mean = normalization[surface_mean_vars].to_array(dim='variable').values.reshape(1, -1, 1, 1).astype(np.float32)
            surface_std = normalization[surface_std_vars].to_array(dim='variable').values.reshape(1, -1, 1, 1).astype(np.float32)
    finally:
        normalization.close()

    return atmo_mean, atmo_std, surface_mean, surface_std


def _read_state_steps(file_paths, step_indices, atmo_vars, surface_vars):
    atmo_steps = []
    surface_steps = [] if surface_vars else None

    for step_idx in step_indices:
        with xr.open_dataset(file_paths[step_idx], engine="zarr", chunks={}) as ds:
            atmo = ds[atmo_vars].sel(level=config.PRESSURE_LEVELS).to_array()
            atmo = atmo.transpose("level", "variable", "latitude", "longitude").values
            atmo_steps.append(atmo.reshape(-1, *atmo.shape[-2:]))

            if surface_vars:
                surf = ds[surface_vars].to_array()
                surf = surf.transpose("variable", "latitude", "longitude").values
                surface_steps.append(surf)

    atmo_data = np.stack(atmo_steps, axis=0).astype(np.float32, copy=False)
    surface_data = None
    if surface_vars:
        surface_data = np.stack(surface_steps, axis=0).astype(np.float32, copy=False)

    return atmo_data, surface_data


class S2SObsDatasetWb2(Dataset):
    """
    Dataset object to handle input reanalysis.
    
    Params:
        years <List[int]>      : list of years to load and process,
        n_step <int>           : number of contiguous timesteps included in the data (default: 1)
        lead_time <int>        : delta_t ahead in time, useful for direct prediction (default: 1)
        surface_vars <List[str]>  : list of land variables to include (default: empty)`
        is_normalized <bool>   : flag to indicate whether we should perform normalization or not (default: True)
    """
    
    def __init__(
        self, 
        years: List[int],
        n_step: int = 1,
        lead_time: int = 1,
        surface_vars: List[str] = [],
        atmo_vars: Optional[List[str]] = None,
        is_normalized: bool = True,
        first_init_date=None,
        last_target_date=None,
    ) -> None:
        
        self.data_dir = Path(config.DATA_DIR)
        self.normalization_file = Path(config.NORMALIZATION_FILE_DIR) 
        
        self.years = [str(year) for year in years]
        self.n_step = n_step
        self.lead_time = lead_time
        self.is_normalized = is_normalized

        # Subset files that match with patterns (eg. years specified)
        file_paths = list()
        for year in self.years:
            year_dir = self.data_dir / year
            pattern = rf'.*{year}\d{{4}}\.zarr$'
            curr_files = list(year_dir.glob('*.zarr'))

            file_paths.extend([f for f in curr_files if re.match(pattern, str(f.name))])
            
        file_paths.sort()
        self.file_paths = file_paths

        self.atmo_vars_short = config.normalize_atmo_vars(atmo_vars)
        self.atmo_vars = config.get_atmo_long_names(self.atmo_vars_short)
        self.surface_vars = list(surface_vars)
        self.timestamps = [pd.to_datetime(f.stem).to_datetime64() for f in self.file_paths]
        self.current_indices = select_initialization_indices(
            self.timestamps,
            first_idx=0,
            lead_time=self.lead_time,
            n_step=self.n_step,
            first_init_date=first_init_date,
            last_target_date=last_target_date,
        )
        
        # Retrieve climatology (i.e., mean and sigma) to normalize
        if self.is_normalized:
            (
                self.atmo_mean,
                self.atmo_std,
                self.surface_mean,
                self.surface_std,
            ) = _load_normalization_arrays(
                self.normalization_file,
                self.atmo_vars_short,
                self.surface_vars,
            )

    def __len__(self):
        return len(self.current_indices)

    def __getitem__(self, idx):
        current_idx = self.current_indices[idx]
        step_indices = [current_idx] + [
            target_idx
            for target_idx in range(
                current_idx + self.lead_time,
                current_idx + self.lead_time + self.n_step,
            )
        ]
        
        atmo_data, surface_data = _read_state_steps(
            self.file_paths,
            step_indices,
            self.atmo_vars,
            self.surface_vars,
        )
        
        if self.is_normalized:
            atmo_data = (atmo_data - self.atmo_mean) / self.atmo_std
            if self.surface_vars:
                surface_data = (surface_data - self.surface_mean) / self.surface_std

        if surface_data is not None and self.is_normalized:
            surface_data = masks.apply_channel_input_mask(surface_data, self.surface_vars)

        tensors = []
        atmo_tensor = torch.from_numpy(atmo_data)
        if atmo_tensor.nelement() > 0:
            tensors.append(atmo_tensor)

        if surface_data is not None:
            surface_tensor = torch.from_numpy(surface_data)
            if surface_tensor.nelement() > 0:
                tensors.append(surface_tensor)

        if not tensors:
            raise ValueError('No atmospheric or surface channels were loaded for this sample.')

        data = torch.cat(tensors, dim=1) if len(tensors) > 1 else tensors[0]
        
        x, y = data[0], data[1:]
        timestamp = self.timestamps[current_idx].item()

        return timestamp, x, y


def _concat_state_channels(atmo_data: np.ndarray, surface_data: Optional[np.ndarray]) -> np.ndarray:
    if surface_data is None:
        return atmo_data.astype(np.float32, copy=False)

    return np.concatenate([atmo_data, surface_data], axis=1).astype(np.float32, copy=False)


class S2SAtmoDatasetWb2(Dataset):
    """Normalized reanalysis states as dicts, optionally thinned to every Nth init date."""

    def __init__(
        self,
        years: List[int],
        n_step: int = 1,
        lead_time: int = 1,
        surface_vars: List[str] = [],
        atmo_vars: Optional[List[str]] = None,
        is_normalized: bool = True,
        first_init_date=None,
        last_target_date=None,
        sample_interval_days: int = 1,
        sample_offset_days: int = 0,
    ) -> None:
        super().__init__()

        self.data_dir = Path(config.DATA_DIR)
        self.normalization_file = Path(config.NORMALIZATION_FILE_DIR)
        self.years = [str(year) for year in years]
        self.n_step = n_step
        self.lead_time = lead_time
        self.is_normalized = is_normalized

        file_paths = []
        for year in self.years:
            year_dir = self.data_dir / year
            pattern = rf".*{year}\d{{4}}\.zarr$"
            curr_files = list(year_dir.glob("*.zarr"))
            file_paths.extend([f for f in curr_files if re.match(pattern, str(f.name))])

        file_paths.sort()
        self.file_paths = file_paths

        self.atmo_vars_short = config.normalize_atmo_vars(atmo_vars)
        self.atmo_vars = config.get_atmo_long_names(self.atmo_vars_short)
        self.surface_vars = list(surface_vars)
        self.timestamps = [pd.to_datetime(f.stem).to_datetime64() for f in self.file_paths]

        self.current_indices = select_initialization_indices(
            self.timestamps,
            first_idx=0,
            lead_time=self.lead_time,
            n_step=self.n_step,
            first_init_date=first_init_date,
            last_target_date=last_target_date,
        )
        sample_interval_days = int(sample_interval_days)
        if sample_interval_days < 1:
            raise ValueError("sample_interval_days must be at least 1")
        sample_offset_days = int(sample_offset_days) % sample_interval_days
        self.current_indices = self.current_indices[
            sample_offset_days::sample_interval_days
        ]
        if self.is_normalized:
            (
                self.atmo_mean,
                self.atmo_std,
                self.state_surface_mean,
                self.state_surface_std,
            ) = _load_normalization_arrays(
                self.normalization_file,
                self.atmo_vars_short,
                self.surface_vars,
            )
        else:
            self.atmo_mean = self.atmo_std = None
            self.state_surface_mean = self.state_surface_std = None

    def __len__(self):
        return len(self.current_indices)

    def __getitem__(self, idx):
        current_idx = self.current_indices[idx]
        target_indices = list(range(current_idx + self.lead_time, current_idx + self.lead_time + self.n_step))

        atmo_indices = [current_idx] + target_indices
        atmo_data, state_surface_data = _read_state_steps(
            self.file_paths,
            atmo_indices,
            self.atmo_vars,
            self.surface_vars,
        )

        if self.is_normalized:
            atmo_data = (atmo_data - self.atmo_mean) / self.atmo_std
            if state_surface_data is not None:
                state_surface_data = (state_surface_data - self.state_surface_mean) / self.state_surface_std
                state_surface_data = masks.apply_channel_input_mask(state_surface_data, self.surface_vars)

        state_data = _concat_state_channels(atmo_data, state_surface_data)

        return {
            "timestamp": self.timestamps[current_idx].item(),
            "x": torch.from_numpy(state_data[0]).float(),
            "y": torch.from_numpy(state_data[1:]).float(),
        }
