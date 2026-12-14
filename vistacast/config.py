import os
from pathlib import Path

import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ABS_PATH = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("DATA_ROOT", ABS_PATH / "data")).expanduser()
ONE_STEP_DUMP_DIR = Path(
    os.environ.get("VISTACAST_DUMP_DIR", DATA_ROOT / "vistacast_main_dump")
).expanduser()


RESOLUTION_PRESETS = {
    "1.5deg": {
        "shape": (121, 240),
        "data_dir": DATA_ROOT / 'era5_1.5deg_full_stored_daily',
        "normalization_file": DATA_ROOT / '1.5deg_global_mean_std.zarr',
        "pressure_levels": [50, 100, 200, 250, 300, 500, 700, 850, 925, 1000],
        "lat_weight_pole": 90.0,
        "lat_weight_step": 1.5,
        "daily_clim_path": DATA_ROOT / 'daily_clim_daily_mean_1981_to_2010_7_dw-240x121_equiangular_with_poles_conservative.zarr',
        "run_suffix": "_1.5deg",
    },
}


ACTIVE_RESOLUTION = os.environ.get("ACTIVE_RESOLUTION", "1.5deg")

if ACTIVE_RESOLUTION not in RESOLUTION_PRESETS:
    raise ValueError(
        f"Unknown ACTIVE_RESOLUTION '{ACTIVE_RESOLUTION}'. "
        f"Expected one of {sorted(RESOLUTION_PRESETS)}."
    )

ACTIVE_PRESET = RESOLUTION_PRESETS[ACTIVE_RESOLUTION]

RESOLUTION = ACTIVE_PRESET["shape"]
DATA_DIR = ACTIVE_PRESET["data_dir"]
NORMALIZATION_FILE_DIR = ACTIVE_PRESET["normalization_file"]
PRESSURE_LEVELS = ACTIVE_PRESET["pressure_levels"]
LAT_WEIGHT_POLE = ACTIVE_PRESET["lat_weight_pole"]
LAT_WEIGHT_STEP = ACTIVE_PRESET["lat_weight_step"]
DAILY_CLIM_PATH = ACTIVE_PRESET["daily_clim_path"]
RUN_SUFFIX = ACTIVE_PRESET["run_suffix"]


def get_base_model_name(model_name: str) -> str:
    for preset in RESOLUTION_PRESETS.values():
        suffix = preset["run_suffix"]
        if model_name.endswith(suffix):
            return model_name[:-len(suffix)]
    return model_name


def qualify_model_name(model_name: str) -> str:
    return f"{get_base_model_name(model_name)}{RUN_SUFFIX}"


PARAMS = ['z', 'q', 't', 'u', 'v']

SHORT_TO_LONG_NAME_MAP = {
    'z': 'geopotential',
    'q': 'specific_humidity',
    't': 'temperature',
    'u': 'u_component_of_wind',
    'v': 'v_component_of_wind',
    'w': 'vertical_velocity'
}

LONG_TO_SHORT_NAME_MAP = {value: key for key, value in SHORT_TO_LONG_NAME_MAP.items()}


def normalize_atmo_vars(atmo_vars=None):
    if atmo_vars is None:
        atmo_vars = PARAMS

    normalized = []
    for var in atmo_vars:
        if var in SHORT_TO_LONG_NAME_MAP:
            normalized.append(var)
        elif var in LONG_TO_SHORT_NAME_MAP:
            normalized.append(LONG_TO_SHORT_NAME_MAP[var])
        else:
            raise ValueError(
                f"Unknown atmospheric variable '{var}'. "
            )
    return normalized


def get_atmo_long_names(atmo_vars=None):
    return [SHORT_TO_LONG_NAME_MAP[var] for var in normalize_atmo_vars(atmo_vars)]


def build_atmospheric_channels(atmo_vars=None, pressure_levels=None):
    vars_short = normalize_atmo_vars(atmo_vars)
    levels = PRESSURE_LEVELS if pressure_levels is None else pressure_levels
    return [f"{param}-{plev}" for plev in levels for param in vars_short]


ATMOSPHERIC_CHANNELS = build_atmospheric_channels()

N_STEPS = 45
SPLIT_CONTEXT_DAYS = 120

SURFACE_PARAMS = [
    '10m_u_component_of_wind',
    '10m_v_component_of_wind',
    '2m_dewpoint_temperature',
    '2m_temperature',
    'boundary_layer_height',
    'leaf_area_index_high_vegetation',
    'leaf_area_index_low_vegetation',
    'mean_sea_level_pressure',
    'mean_surface_latent_heat_flux',
    'mean_surface_net_long_wave_radiation_flux',
    'mean_surface_net_short_wave_radiation_flux',
    'mean_surface_sensible_heat_flux',
    'mean_top_downward_short_wave_radiation_flux',
    'mean_top_net_long_wave_radiation_flux',
    'mean_top_net_short_wave_radiation_flux',
    'mean_vertically_integrated_moisture_divergence',
    'sea_ice_cover',
    'sea_surface_temperature',
    'snow_depth',
    'surface_pressure',
    'total_cloud_cover',
    'total_column_water',
    'total_column_water_vapour',
    'total_precipitation_24hr',
    'volumetric_soil_water_layer_1',
    'volumetric_soil_water_layer_2',
    'volumetric_soil_water_layer_3',
    'volumetric_soil_water_layer_4'
]

SEA_ONLY_SURFACE_PARAMS = [
    'sea_surface_temperature',
    'sea_ice_cover',
]

LAND_ONLY_SURFACE_PARAMS = [
    'snow_depth',
    'volumetric_soil_water_layer_1',
    'volumetric_soil_water_layer_2',
    'volumetric_soil_water_layer_3',
    'volumetric_soil_water_layer_4',
]

STATIC_DIR = ABS_PATH / 'data' / 'static'
LSM_PATH = STATIC_DIR / f'lsm_{ACTIVE_RESOLUTION}.npy'
