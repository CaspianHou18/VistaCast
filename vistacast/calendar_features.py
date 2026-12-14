import math
from collections.abc import Sequence

import pandas as pd
import torch


DOY_AUX_CHANNELS = ["xdoy_sin", "xdoy_cos"]
XLEAD_CHANNEL = "xlead"
SUPPORTED_AUX_CHANNELS = DOY_AUX_CHANNELS + [XLEAD_CHANNEL]
DEFAULT_MAX_ROLLOUT_STEPS = 44
YEAR_ORIGIN = 2000.0
YEAR_SCALE = 20.0
INFERENCE_YEAR = 2019    # inference fixes later valid years here, the last training year


def uses_dayofyear_aux(channel_names) -> bool:
    return list(channel_names or []) == DOY_AUX_CHANNELS


def validate_aux_channel_names(channel_names) -> None:
    unsupported = [name for name in list(channel_names or []) if name not in SUPPORTED_AUX_CHANNELS]
    if unsupported:
        raise ValueError(
            f"Unsupported auxiliary channels {unsupported}. "
            f"Supported dynamic auxiliary channels: {SUPPORTED_AUX_CHANNELS}."
        )


def _as_list(timestamps):
    if isinstance(timestamps, torch.Tensor):
        return timestamps.detach().cpu().reshape(-1).tolist()
    if hasattr(timestamps, "reshape") and hasattr(timestamps, "tolist"):
        return timestamps.reshape(-1).tolist()
    if isinstance(timestamps, Sequence) and not isinstance(timestamps, (str, bytes)):
        return list(timestamps)
    return [timestamps]


def _no_leap_doy_index(timestamp) -> float:
    ts = pd.Timestamp(timestamp)
    doy = float(ts.dayofyear)
    if ts.is_leap_year:
        if ts.month == 2 and ts.day == 29:
            return 58.5
        if ts.month > 2:
            doy -= 1.0
    return doy - 1.0


def dayofyear_features(timestamps, step_idx: int, device=None, dtype=torch.float32):
    rows = []
    for timestamp in _as_list(timestamps):
        valid_time = pd.Timestamp(timestamp) + pd.Timedelta(days=int(step_idx))
        phase = 2.0 * math.pi * _no_leap_doy_index(valid_time) / 365.0
        rows.append([math.sin(phase), math.cos(phase)])

    return torch.tensor(rows, device=device, dtype=dtype)


def valid_date_features(timestamps, step_idx: int, device=None, dtype=torch.float32, max_year=None):
    """No-leap day of year of each valid date (0-364, 29 February at 58.5) and its year
    feature, (decimal year - 2000) / 20. Years after max_year count as max_year, keeping
    the day of year."""
    doy, year = [], []
    for timestamp in _as_list(timestamps):
        valid_time = pd.Timestamp(timestamp) + pd.Timedelta(days=int(step_idx))
        index = _no_leap_doy_index(valid_time)
        valid_year = valid_time.year if max_year is None else min(valid_time.year, max_year)
        doy.append(index)
        year.append((valid_year + index / 365.0 - YEAR_ORIGIN) / YEAR_SCALE)
    return torch.tensor(doy, device=device), torch.tensor(year, device=device, dtype=dtype)


def linear_month_weights(
    timestamps, start_year: int, end_year: int, weight_range, device=None
):
    start_weight, end_weight = weight_range
    denominator = (end_year - start_year + 1) * 12 - 1
    weights = []
    for timestamp in _as_list(timestamps):
        date = pd.Timestamp(timestamp)
        month_idx = (date.year - start_year) * 12 + date.month - 1
        weights.append(
            start_weight + (end_weight - start_weight) * month_idx / denominator
        )
    return torch.tensor(weights, device=device, dtype=torch.float32)


def auxiliary_features(
    channel_names,
    timestamps,
    step_idx: int,
    max_rollout_steps: int = DEFAULT_MAX_ROLLOUT_STEPS,
    doy_offset_days=None,
    device=None,
    dtype=torch.float32,
):
    channel_names = list(channel_names or [])
    validate_aux_channel_names(channel_names)
    if not channel_names:
        return None

    timestamp_values = _as_list(timestamps)
    doy = None
    columns = []
    if doy_offset_days is None:
        doy_offset_days = step_idx
    for channel_name in channel_names:
        if channel_name in DOY_AUX_CHANNELS:
            if doy is None:
                doy = dayofyear_features(timestamp_values, doy_offset_days, device=device, dtype=dtype)
            columns.append(doy[:, DOY_AUX_CHANNELS.index(channel_name)])
        elif channel_name == XLEAD_CHANNEL:
            denominator = float(max(int(max_rollout_steps) - 1, 1))
            lead = torch.full(
                (len(timestamp_values),),
                float(step_idx) / denominator,
                device=device,
                dtype=dtype,
            )
            columns.append(lead)

    return torch.stack(columns, dim=1)


def append_aux_channels(
    x: torch.Tensor,
    channel_names,
    timestamps,
    step_idx: int,
    max_rollout_steps: int = DEFAULT_MAX_ROLLOUT_STEPS,
    doy_offset_days=None,
) -> torch.Tensor:
    batch_shape = x.shape[:-3]
    if not batch_shape:
        raise ValueError(f"Expected at least one batch dimension, got {x.shape}")

    features = auxiliary_features(
        channel_names,
        timestamps,
        step_idx=step_idx,
        max_rollout_steps=max_rollout_steps,
        doy_offset_days=doy_offset_days,
        device=x.device,
        dtype=x.dtype,
    )
    if features is None:
        return x
    if features.size(0) != batch_shape[0]:
        raise ValueError(
            f"Expected {batch_shape[0]} timestamps for batch, got {features.size(0)}"
        )

    aux_shape = (features.size(0),) + (1,) * (len(batch_shape) - 1) + (features.size(1), 1, 1)
    aux = features.view(aux_shape).expand(*batch_shape, features.size(1), *x.shape[-2:])
    return torch.cat([x, aux], dim=-3)


def append_dayofyear_aux(x: torch.Tensor, timestamps, step_idx: int) -> torch.Tensor:
    return append_aux_channels(x, DOY_AUX_CHANNELS, timestamps, step_idx=step_idx)
