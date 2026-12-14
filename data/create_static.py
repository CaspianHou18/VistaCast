"""Static inputs on the model grid, written to data/static/ for each resolution.

lsm_<res>.npy        land (1) / sea (0) from the NaN pattern of SST in the first daily file; it
                     also marks where SST and soil water are defined.
orography_<res>.npy  surface geopotential height in metres (ERA5 geopotential_at_surface / g),
                     read from the WeatherBench2 ERA5 store on the same grid.
toa_sw_<res>.npy     daily-mean TOA incident shortwave in W m-2 (ERA5
                     mean_top_downward_short_wave_radiation_flux), shape (365, nlat): row d is the
                     no-leap day of year d (0 = 1 January), zonally averaged. It depends only on the
                     date, so it is known for every forecast day.
soil_type_<res>.npy  area fractions of five soil classes (coarse, medium, medium fine, fine, organic),
                     shape (5, nlat, nlon), counted from the 0.25 deg categorical ERA5 soil type
                     inside each model cell. ERA5's very fine type is merged into fine and tropical
                     organic into organic, since each covers only 0.1 percent of land. The fractions
                     sum to 1 on land of our lsm and are 0 on its sea.

All fields keep the latitude order of the daily files.
"""
from pathlib import Path
import sys

import numpy as np
import xarray as xr

sys.path.append(str(Path(__file__).resolve().parent.parent))
from vistacast import config


RESOLUTIONS = ["1.5deg"]
OUTPUT_DIR = Path(__file__).resolve().parent / "static"
REFERENCE_VAR = "sea_surface_temperature"
TOA_SW_VAR = "mean_top_downward_short_wave_radiation_flux"
TOA_SW_YEAR = 2001                    # non-leap, so its i-th daily file is no-leap day of year i
WB2_STORES = {
    "1.5deg": "https://storage.googleapis.com/weatherbench2/datasets/era5/"
              "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr",
}
# Conservative regridding averages the soil-type class numbers, so the classes come from 0.25 deg.
SOIL_TYPE_STORE = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
                   "1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr")
# ERA5 soil types 1-7 -> five classes: very fine (5) joins fine (4), tropical organic (7) joins organic (6).
SOIL_CLASSES = {"coarse": [1], "medium": [2], "medium fine": [3], "fine": [4, 5], "organic": [6, 7]}
GRAVITY = 9.80665


def _find_first_daily_zarr(data_dir: Path):
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    for year_dir in sorted(path for path in data_dir.iterdir() if path.is_dir() and path.name.isdigit()):
        for day_path in sorted(year_dir.glob("*.zarr")):
            return day_path

    raise FileNotFoundError(f"No daily zarr files found under {data_dir}")


def _as_lat_lon_array(data_array):
    if "time" in data_array.dims and data_array.sizes["time"] == 1:
        data_array = data_array.isel(time=0)

    if "latitude" not in data_array.dims or "longitude" not in data_array.dims:
        raise ValueError(f"Expected latitude/longitude dims, got {data_array.dims}")

    values = data_array.transpose(..., "latitude", "longitude").squeeze(drop=True).values
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2D lat/lon field, got shape {values.shape}")
    return values


def _save(name, resolution, values):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{name}_{resolution}.npy"
    np.save(output_path, values)
    print(f"[{resolution}] saved {output_path} shape={values.shape} range=[{values.min():.4g}, {values.max():.4g}]")


def create_lsm(resolution: str, day_path: Path):
    expected_shape = tuple(config.RESOLUTION_PRESETS[resolution]["shape"])
    with xr.open_dataset(day_path, engine="zarr", chunks={}) as dataset:
        if REFERENCE_VAR not in dataset:
            raise KeyError(f"Reference variable '{REFERENCE_VAR}' not found in {day_path}")

        sst = _as_lat_lon_array(dataset[REFERENCE_VAR])
        if sst.shape != expected_shape:
            raise ValueError(f"{REFERENCE_VAR} shape mismatch: got {sst.shape}, expected {expected_shape}")

        lsm = np.isnan(sst).astype(np.int8)

    _save("lsm", resolution, lsm)
    print(f"[{resolution}] land={int((lsm == 1).sum())} sea={int((lsm == 0).sum())}")
    return lsm


def create_orography(resolution: str, day_path: Path, lsm):
    with xr.open_dataset(day_path, engine="zarr") as day:
        lat, lon = day["latitude"].values, day["longitude"].values
    store = xr.open_zarr(WB2_STORES[resolution])
    fields = store[["geopotential_at_surface", "land_sea_mask"]].sel(
        latitude=lat, longitude=lon, method="nearest", tolerance=1e-3
    )
    orography = (_as_lat_lon_array(fields["geopotential_at_surface"]) / GRAVITY).astype(np.float32)
    agreement = ((_as_lat_lon_array(fields["land_sea_mask"]) >= 0.5) == (lsm == 1)).mean()
    print(f"[{resolution}] WB2 land_sea_mask >= 0.5 matches lsm at {100 * agreement:.1f}% of points")
    _save("orography", resolution, orography)


def create_toa_sw(resolution: str):
    year_dir = Path(config.RESOLUTION_PRESETS[resolution]["data_dir"]) / str(TOA_SW_YEAR)
    day_paths = sorted(year_dir.glob("*.zarr"))
    if len(day_paths) != 365:
        raise ValueError(f"Expected 365 daily files in {year_dir}, found {len(day_paths)}")

    days = []
    for day_path in day_paths:
        with xr.open_dataset(day_path, engine="zarr") as day:
            days.append(_as_lat_lon_array(day[TOA_SW_VAR]))
    days = np.stack(days).astype(np.float32)
    zonal = days.mean(axis=-1)
    departure = np.abs(days - zonal[..., None]).max()
    print(f"[{resolution}] largest departure of the daily fields from their zonal mean: {departure:.1f} W m-2")
    _save("toa_sw", resolution, zonal)


def _cell_weights(coarse, fine, period=None):
    """Weight of each fine point in each coarse cell; points on a cell edge count half."""
    half = abs(coarse[1] - coarse[0]) / 2
    offset = fine[None, :] - coarse[:, None]
    if period is not None:
        offset = (offset + period / 2) % period - period / 2
    distance = np.abs(offset)
    return np.where(distance < half - 1e-6, 1.0, np.where(distance <= half + 1e-6, 0.5, 0.0))


def create_soil_type(resolution: str, day_path: Path, lsm):
    with xr.open_dataset(day_path, engine="zarr") as day:
        lat, lon = day["latitude"].values, day["longitude"].values
    soil = xr.open_zarr(SOIL_TYPE_STORE)["soil_type"].transpose("latitude", "longitude").sortby("latitude")
    fine_lat, fine_lon = soil["latitude"].values, soil["longitude"].values
    classes = np.rint(soil.values).astype(np.int64)

    w_lat = _cell_weights(lat, fine_lat) * np.clip(np.cos(np.deg2rad(fine_lat)), 0.0, None)
    w_lon = _cell_weights(lon, fine_lon, period=360.0)
    counts = np.stack([w_lat @ np.isin(classes, types) @ w_lon.T for types in SOIL_CLASSES.values()])
    total = counts.sum(axis=0)
    has_soil = total > 0
    fractions = np.where(has_soil, counts / np.where(has_soil, total, 1.0), 0.0)

    land = lsm == 1
    fractions[:, ~land] = 0.0

    shares = ", ".join(f"{name} {100 * share:.1f}" for name, share in zip(SOIL_CLASSES, fractions[:, land].mean(axis=1)))
    print(f"[{resolution}] soil-class shares over land (%): {shares}; {int((land & ~has_soil).sum())} land cells "
          f"without soil, {int((~land & has_soil).sum())} sea cells with some soil set to 0")
    _save("soil_type", resolution, fractions.astype(np.float32))


def main():
    for resolution in RESOLUTIONS:
        day_path = _find_first_daily_zarr(Path(config.RESOLUTION_PRESETS[resolution]["data_dir"]))
        lsm = create_lsm(resolution, day_path)
        create_orography(resolution, day_path, lsm)
        create_toa_sw(resolution)
        create_soil_type(resolution, day_path, lsm)


if __name__ == "__main__":
    main()
