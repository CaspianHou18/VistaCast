from functools import lru_cache

import numpy as np
import torch

from vistacast import config


PARTIAL_DOMAIN_SURFACE_PARAMS = set(config.SEA_ONLY_SURFACE_PARAMS) | set(config.LAND_ONLY_SURFACE_PARAMS)


def has_partial_domain_channels(channel_names):
    return any(name in PARTIAL_DOMAIN_SURFACE_PARAMS for name in channel_names)


@lru_cache(maxsize=1)
def load_lsm():
    lsm_path = config.LSM_PATH
    if not lsm_path.exists():
        raise FileNotFoundError(f"Land/sea mask not found: {lsm_path}")

    lsm = np.load(lsm_path)
    if lsm.shape != tuple(config.RESOLUTION):
        raise ValueError(f"Land/sea mask shape {lsm.shape} does not match resolution {config.RESOLUTION}")
    return lsm


def _load_static(name):
    path = config.STATIC_DIR / f"{name}_{config.ACTIVE_RESOLUTION}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Static field not found: {path}")
    return np.load(path).astype(np.float32)


def _area_standardize(values):
    """Standardize by the area-weighted mean and std; latitude is the second-last axis."""
    lat = np.linspace(-np.pi / 2, np.pi / 2, values.shape[-2])
    weights = np.broadcast_to(np.clip(np.cos(lat), 0.0, None)[:, None], values.shape)
    mean = (values * weights).sum() / weights.sum()
    std = np.sqrt((np.square(values - mean) * weights).sum() / weights.sum())
    return ((values - mean) / std).astype(np.float32)


def load_static_fields(names, orography_normalization="standard"):
    """Fixed static inputs, (C, nlat, nlon). Orography uses area-weighted standardization
    or global min-max scaling; soil-type fractions stay in [0, 1]."""
    fields = []
    for name in names:
        if name == "orography":
            values = _load_static(name)
            if orography_normalization == "minmax":
                values = (values - values.min()) / (values.max() - values.min())
            elif orography_normalization == "standard":
                values = _area_standardize(values)
            else:
                raise ValueError(f"Unknown orography normalization '{orography_normalization}'")
            fields.append(values[None])
        elif name == "soil_type":
            fields.append(_load_static(name))
        else:
            raise ValueError(f"Unknown static field '{name}'")
    fields = np.concatenate(fields, axis=0)
    if fields.shape[-2:] != tuple(config.RESOLUTION):
        raise ValueError(f"Static fields shape {fields.shape} does not match resolution {config.RESOLUTION}")
    return fields


def load_toa_sw():
    """Zonal daily-mean TOA incident shortwave, (365, nlat), standardized over the sphere and the year."""
    return _area_standardize(_load_static("toa_sw")[..., None])[..., 0]


def get_channel_valid_mask(channel_names):
    channel_names = list(channel_names)
    if not has_partial_domain_channels(channel_names):
        return None

    lsm = load_lsm()
    land = lsm == 1
    sea = lsm == 0
    channel_masks = []
    for name in channel_names:
        if name in config.SEA_ONLY_SURFACE_PARAMS:
            channel_masks.append(sea)
        elif name in config.LAND_ONLY_SURFACE_PARAMS:
            channel_masks.append(land)
        else:
            channel_masks.append(np.ones_like(lsm, dtype=bool))

    return np.stack(channel_masks, axis=0).astype(np.float32)[None, ...]


def _broadcast_numpy_mask(valid_mask, values):
    if valid_mask is None:
        return None
    if values.ndim == 3:
        return valid_mask[0]
    if values.ndim == 4:
        return valid_mask
    if values.ndim == 5:
        return valid_mask[:, None, ...]
    raise ValueError(f"Expected 3D, 4D, or 5D values for mask broadcast, got shape {values.shape}")


def apply_channel_input_mask(values, channel_names):
    values = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    valid_mask = get_channel_valid_mask(channel_names)
    if valid_mask is None:
        return values.astype(np.float32, copy=False)

    return (values * _broadcast_numpy_mask(valid_mask, values)).astype(np.float32, copy=False)


def broadcast_torch_mask(valid_mask, values):
    if valid_mask is None:
        return None

    mask = valid_mask.to(device=values.device, dtype=torch.bool)
    if values.dim() == 3 and mask.dim() == 4:
        mask = mask[0]
    if values.dim() == 5 and mask.dim() == 4:
        mask = mask.unsqueeze(1)
    while mask.dim() < values.dim():
        mask = mask.unsqueeze(0)
    return mask


def apply_torch_input_mask(values, valid_mask):
    values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    mask = broadcast_torch_mask(valid_mask, values)
    if mask is None:
        return values
    return values * mask.to(dtype=values.dtype)


def mask_torch_values(values, valid_mask):
    mask = broadcast_torch_mask(valid_mask, values)
    if mask is None:
        return values
    return torch.where(mask, values, torch.full_like(values, torch.nan))
