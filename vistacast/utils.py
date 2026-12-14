import re
import torch
import xarray as xr
from pathlib import Path
import numpy as np
from datetime import datetime
from functools import lru_cache
from vistacast import config


def select_eval_checkpoint(checkpoint_dir):
    """Use the saved best checkpoint; fall back to last for runs without validation.

    A stage that saves more than once holds several step files, so order them by step
    rather than by name, where "step=200" would sort ahead of "step=400".
    """
    checkpoint_dir = Path(checkpoint_dir)
    def step_of(path):
        match = re.search(r"step=(\d+)", path.name)
        return int(match.group(1)) if match else -1
    checkpoints = sorted(
        (path for path in checkpoint_dir.glob("*.ckpt") if path.name != "last.ckpt"),
        key=lambda path: (step_of(path), path.name),
    )
    if checkpoints:
        return checkpoints[-1]
    last = checkpoint_dir / "last.ckpt"
    if last.exists():
        return last
    raise FileNotFoundError(f"No checkpoint found under {checkpoint_dir}")

def convert_time(
    timestamp, 
    time_format='%Y-%m-%d'
):
    "Convert native datetimens object to specific format"
    
    timestamp_s = timestamp / 1e9  # Convert nanoseconds to seconds
    dt = datetime.utcfromtimestamp(timestamp_s)
    
    day = dt.strftime(time_format)
    
    return day


@lru_cache(maxsize=1)
def _get_normalization_lookup():
    normalization_file = Path(config.NORMALIZATION_FILE_DIR)
    normalization = xr.open_dataset(normalization_file, engine='zarr')

    try:
        lookup = {}

        for short_name, long_name in config.SHORT_TO_LONG_NAME_MAP.items():
            mean_name = f'{long_name}_mean'
            std_name = f'{long_name}_std'

            if mean_name not in normalization or std_name not in normalization:
                continue

            mean_da = normalization[mean_name]
            std_da = normalization[std_name]

            if 'level' in mean_da.dims:
                mean_values = mean_da.sel(level=config.PRESSURE_LEVELS, method='nearest').values
                std_values = std_da.sel(level=config.PRESSURE_LEVELS, method='nearest').values

                for level, mean_value, std_value in zip(config.PRESSURE_LEVELS, mean_values, std_values):
                    lookup[f'{short_name}-{int(level)}'] = (
                        np.float32(np.nanmean(mean_value)),
                        np.float32(np.nanmean(std_value)),
                    )
            else:
                lookup[short_name] = (
                    np.float32(np.nanmean(mean_da.values)),
                    np.float32(np.nanmean(std_da.values)),
                )

        for surface_name in config.SURFACE_PARAMS:
            mean_name = f'{surface_name}_mean'
            std_name = f'{surface_name}_std'

            if mean_name not in normalization or std_name not in normalization:
                continue

            lookup[surface_name] = (
                np.float32(np.nanmean(normalization[mean_name].values)),
                np.float32(np.nanmean(normalization[std_name].values)),
            )
    finally:
        normalization.close()

    return lookup


@lru_cache(maxsize=32)
def _get_channel_denormalization_stats_cached(channel_names):
    lookup = _get_normalization_lookup()

    means = []
    stds = []
    missing = []
    for channel_name in channel_names:
        stats = lookup.get(channel_name)
        if stats is None:
            missing.append(channel_name)
            continue

        mean_value, std_value = stats
        means.append(mean_value)
        stds.append(std_value)

    if missing:
        raise KeyError(
            f"Missing normalization statistics for channels: {missing}. "
            f"Known keys include: {list(lookup.keys())[:10]}..."
        )

    means = np.asarray(means, dtype=np.float32)[np.newaxis, :, np.newaxis, np.newaxis]
    stds = np.asarray(stds, dtype=np.float32)[np.newaxis, :, np.newaxis, np.newaxis]
    return means, stds


def get_channel_denormalization_stats(channel_names):
    return _get_channel_denormalization_stats_cached(tuple(channel_names))


def denormalize_channels(
    x,
    channel_names,
    is_diff=False,
):
    mean, sigma = get_channel_denormalization_stats(channel_names)

    if isinstance(x, torch.Tensor):
        mean = torch.from_numpy(mean).to(device=x.device, dtype=x.dtype)
        sigma = torch.from_numpy(sigma).to(device=x.device, dtype=x.dtype)

    if is_diff:
        return x * sigma

    return (x * sigma) + mean


def denormalize(
    x, 
    param, 
    dataset_name, 
    is_diff=False
):
    
    "Denormalize x given param/level and dataset name"
    del dataset_name

    squeeze_dims = ()
    if x.ndim == 2:
        x = x[np.newaxis, np.newaxis, :, :] if isinstance(x, np.ndarray) else x.unsqueeze(0).unsqueeze(0)
        squeeze_dims = (0, 1)
    elif x.ndim == 3:
        x = x[:, np.newaxis, :, :] if isinstance(x, np.ndarray) else x.unsqueeze(1)
        squeeze_dims = (1,)

    result = denormalize_channels(x, [param], is_diff=is_diff)
    for dim in sorted(squeeze_dims, reverse=True):
        result = result.squeeze(dim)

    return result
    
def get_param_level_idx(param, level):
    """Given param and level, get flattended index especially for atmospheric dataset"""
    return config.PARAMS.index(param) * len(config.PRESSURE_LEVELS) + config.PRESSURE_LEVELS.index(level)

def flat_to_level(data):
    """Given flattened (param-level) to (param, level) dataset"""
    n_dims = len(data.shape)
    
    if n_dims == 3:
        P, H, W = data.shape
        return data.reshape(len(config.PARAMS), len(config.PRESSURE_LEVELS), H, W)
    
    elif n_dims == 4:
        B, P, H, W = data.shape
        return data.reshape(B, len(config.PARAMS), len(config.PRESSURE_LEVELS), H, W)
    
    elif n_dims == 5:
        B, S, P, H, W = data.shape
        return data.reshape(B, S, len(config.PARAMS), len(config.PRESSURE_LEVELS), H, W)
    
    else:
        B, S, N, P, H, W = data.shape
        return data.reshape(B, S, N, len(config.PARAMS), len(config.PRESSURE_LEVELS), H, W)
    
    
def get_doys_from_timestep(timestamps, lead_time=1):
    """
    Get climatology data given timestamps and lead_time
    
    Param:
        timestamps   : list of datetime[ns] object
        lead_time    : offset to apply to climatology doy (default: 1; i.e., target is 1-day ahead)
    """
    all_doys = list()
    
    for timestamp in timestamps:
        doy = datetime.utcfromtimestamp(timestamp.item() / 1e9).timetuple().tm_yday
        doys = torch.arange(doy, doy+config.N_STEPS-lead_time)
        doys = doys + lead_time
        all_doys.append(doys)
    
    return torch.stack(all_doys)

def get_param_level_list():
    return [f"{var}-{level}" for var in config.PARAMS for level in config.PRESSURE_LEVELS] # [z-50, z-100, ..., q-50, q-100, ...]
