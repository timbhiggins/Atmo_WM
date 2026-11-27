"""
wb2_config.py
==============
Single source of truth for the cross-model compatibility spec.

Everything downstream (preprocessing, model geometry, diagnostics) imports
grid and variable definitions from here, so the world model is trained on
exactly the representation that every forecast model in WeatherBench 2 can
also be expressed in.

CHOICES AND WHY
---------------
Grid            240 x 121 (1.5 deg, with poles) -- WB2's common evaluation
                grid, the one on which the widest set of models is archived.
                Cropped to 240 x 120 by dropping the south pole row so the
                domain divides evenly into patches.

Levels          The WB13 set, which is also exactly Pangu-Weather's 13
                levels. GraphCast carries 37 and HRES 137, both of which
                contain WB13 as a subset, so this is the intersection.

Variables       5 upper-air (Z, T, U, V, Q) x 13 levels + 4 surface
                (MSLP, T2m, U10, V10) = 69 channels.

                Precipitation is deliberately EXCLUDED. Pangu does not
                produce it, so including it would drop a model from the
                comparison -- and it was also the variable that behaved
                worst in the regional experiments.

Time            6-hourly. All WB2 deterministic forecasts are archived at
                6-hourly steps, so this is free.
"""

import os
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Data locations (WeatherBench 2 public bucket, anonymous access)
# ─────────────────────────────────────────────────────────────────────────────
GRID_TAG = "240x121_equiangular_with_poles_conservative"

ERA5_PATH = (f"gs://weatherbench2/datasets/era5/"
             f"1959-2023_01_10-6h-{GRID_TAG}.zarr")

CLIMATOLOGY_PATH = (f"gs://weatherbench2/datasets/era5-hourly-climatology/"
                    f"1990-2019_6h-{GRID_TAG}.zarr")


FORECAST_PATHS = {
    "hres":                   f"gs://weatherbench2/datasets/hres/2016-2022-0012-{GRID_TAG}.zarr",
    "hres_t0":                f"gs://weatherbench2/datasets/hres_t0/2016-2022-6h-{GRID_TAG}.zarr",
    "ifs_ens":                f"gs://weatherbench2/datasets/ifs_ens/2018-2022-{GRID_TAG}.zarr",
    "graphcast":              (f"gs://weatherbench2/datasets/graphcast/2020/"
                               f"date_range_2019-11-16_2021-02-01_12_hours-{GRID_TAG}.zarr"),
    "graphcast_v2":           f"gs://weatherbench2/datasets/graphcast_v2/2020-{GRID_TAG}.zarr",
    "pangu":                  f"gs://weatherbench2/datasets/pangu/2018-2022_0012_{GRID_TAG}.zarr",
    "graphcast_hres_init":    (f"gs://weatherbench2/datasets/graphcast_hres_init/2020/"
                               f"date_range_2019-11-16_2021-02-01_12_hours-{GRID_TAG}.zarr"),
    "graphcast_hres_init_v2": f"gs://weatherbench2/datasets/graphcast_hres_init_v2/2020-{GRID_TAG}.zarr",
    "pangu_hres_init":        f"gs://weatherbench2/datasets/pangu_hres_init/2020_0012_{GRID_TAG}.zarr",
    # generative
    "gencast":                f"gs://weatherbench2/datasets/gencast/2020-{GRID_TAG}.zarr",
    "fgn":                    f"gs://weatherbench2/datasets/fgn/2022-{GRID_TAG}.zarr",
}

LEVELS_WB13 = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

LEVELS_CORE = [250, 500, 700, 850, 1000]

LEVELS_SHARED = [500, 700, 850]

LEVEL_SETS = {"full": LEVELS_WB13, "core": LEVELS_CORE,
              "shared": LEVELS_SHARED,
              # same levels, plus precipitation. Excludes Pangu.
              "full_precip": LEVELS_WB13, "core_precip": LEVELS_CORE}


def has_precip(level_set):
    return level_set.endswith("_precip")

UPPER_VARS = [
    "geopotential",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "specific_humidity",
]
UPPER_SHORT = {"geopotential": "Z", "temperature": "T",
               "u_component_of_wind": "U", "v_component_of_wind": "V",
               "specific_humidity": "Q"}

PRECIP_VAR = "total_precipitation_6hr"

TRANSFORMS = {PRECIP_VAR: ("log1p", 1e-4)}

SURFACE_VARS = [
    "mean_sea_level_pressure",
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]
SURFACE_SHORT = {"mean_sea_level_pressure": "MSLP", "2m_temperature": "T2m",
                 "10m_u_component_of_wind": "U10",
                 "10m_v_component_of_wind": "V10",
                 PRECIP_VAR: "PR6"}


def channel_spec(level_set="core"):
    """
    Ordered list of (variable_name, level_or_None) defining the channel axis.
    Upper-air first (variable-major, level-minor), then surface, then
    precipitation last if the level set calls for it.
    """
    levels = LEVEL_SETS[level_set]
    spec = [(v, lev) for v in UPPER_VARS for lev in levels]
    spec += [(v, None) for v in SURFACE_VARS]
    if has_precip(level_set):
        spec += [(PRECIP_VAR, None)]
    return spec


def channel_names(level_set="core"):
    out = []
    for v, lev in channel_spec(level_set):
        out.append(f"{UPPER_SHORT[v]}{lev}" if lev is not None
                   else SURFACE_SHORT[v])
    return out


def n_channels(level_set="core"):
    return len(channel_spec(level_set))


NATIVE_LAT, NATIVE_LON = 121, 240
GRID_LAT,  GRID_LON    = 120, 240
DLAT = DLON = 1.5

PATCH_LAT = PATCH_LON = 6          # 6 x 1.5deg = 9 degrees per patch
N_PL = GRID_LAT // PATCH_LAT       # 20
N_PW = GRID_LON // PATCH_LON       # 40
N_SPATIAL = N_PL * N_PW            # 800 patches per frame

SEQ_LEN = 8                        # 8 x 6h = 2 days of context


def patch_dim(level_set="core"):
    return n_channels(level_set) * PATCH_LAT * PATCH_LON


def _coords_file():
    import os
    p = os.path.join(CACHE_DIR, "coords.npz")
    return p if os.path.exists(p) else None


def lats():
    """
    Latitude centres of the cropped grid, IN STORED ORDER.

    Read from cache/coords.npz when present. Do not assume a direction:
    WeatherBench 2 stores latitude ASCENDING (-90 -> +90), so the naive
    north-to-south assumption inverts the Coriolis parameter and, with it,
    the geostrophic meridional wind.
    """
    p = _coords_file()
    if p is not None:
        return np.load(p)["latitude"][:GRID_LAT]
    return np.linspace(-90.0, 90.0, NATIVE_LAT)[:GRID_LAT]


def lons():
    p = _coords_file()
    if p is not None:
        return np.load(p)["longitude"][:GRID_LON]
    return np.arange(GRID_LON) * DLON


def lat_increases_northward():
    """True when index 0 is the southern edge. Sets the sign of d/dy."""
    la = lats()
    return bool(la[1] > la[0])


OMEGA = 7.292115e-5
DEG2M = 111194.9


def coriolis():
    """(GRID_LAT, 1) Coriolis parameter. Note it passes through zero at the
    equator, so any geostrophic diagnostic must mask the tropics."""
    return (2.0 * OMEGA * np.sin(np.deg2rad(lats())))[:, None]


def metres_per_deg_lon():
    return (DEG2M * np.cos(np.deg2rad(lats())))[:, None]


TRAIN_PERIOD  = ("1979-01-01", "2018-12-31")
NORMAL_TEST   = ("2020-01-01", "2020-12-31")
FORECAST_YEAR = "2020"

CACHE_DIR = "/scratch/hay3fm/wb2_cache"


def summary(level_set="core"):
    C = n_channels(level_set)
    bytes_per_step = C * GRID_LAT * GRID_LON * 2     
    return (
        f"level set   : {level_set}  ({len(LEVEL_SETS[level_set])} levels)\n"
        f"channels    : {C}\n"
        f"grid        : {GRID_LAT} x {GRID_LON} at {DLAT} deg\n"
        f"patches     : {N_PL} x {N_PW} = {N_SPATIAL} of "
        f"{PATCH_LAT}x{PATCH_LON}\n"
        f"patch_dim   : {patch_dim(level_set)}\n"
        f"per timestep: {bytes_per_step/1e6:.2f} MB (float16)\n"
        f"per year    : {bytes_per_step*1461/1e9:.2f} GB\n"
    )


if __name__ == "__main__":
    for ls in ("core", "full"):
        print(summary(ls))