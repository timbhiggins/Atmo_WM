"""
preprocess_wb2.py
==================
Download ERA5 from the WeatherBench 2 bucket onto the compatibility grid,
fit a (month x UTC-hour) climatology, and cache normalised anomalies.

Designed to be RESUMABLE. Each year is downloaded and cached separately, so
an interrupted job picks up where it stopped rather than starting over.

Three passes:
  1. download   one .npy of raw float32 per year (skips years already on disk)
  2. fit        streaming (month, hour) mean and std -- never holds more than
                one year in memory
  3. normalise  write float16 anomalies, and optionally delete the raw files

Raw data must be float32: geopotential at 50 hPa is around 2e5 m^2/s^2, which
overflows float16. Normalised anomalies are ~N(0,1) and store fine in float16.

Usage:
    # everything, resumable, safe to rerun
    python preprocess_wb2.py --level_set core

    # check what is already cached
    python preprocess_wb2.py --status

    # free disk once normalisation is done
    python preprocess_wb2.py --level_set core --drop_raw
"""

import os, sys, argparse, warnings, json, time, signal
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

from wb2_config import (
    ERA5_PATH, FORECAST_PATHS, LEVEL_SETS, TRANSFORMS,
    channel_spec, channel_names,
    n_channels, GRID_LAT, GRID_LON, NATIVE_LAT, TRAIN_PERIOD, NORMAL_TEST,
    CACHE_DIR, summary,
)


# ─────────────────────────────────────────────────────────────────────────────
def open_era5():
    import xarray as xr
    print(f"Opening {ERA5_PATH}", flush=True)
    ds = xr.open_zarr(ERA5_PATH, storage_options={"token": "anon"},
                      consolidated=True)
    print(f"  dims: {dict(ds.sizes)}", flush=True)
    probe = ds["geopotential"]
    print(f"  stored dim order for geopotential: {probe.dims}", flush=True)
    print(f"  latitude runs {float(ds.latitude[0]):.1f} -> "
          f"{float(ds.latitude[-1]):.1f}", flush=True)
    return ds


def _fetch(da, tries=3, timeout=3600):
    """Pull a DataArray into memory with a generous timeout and retries."""
    for attempt in range(tries):
        try:
            def _to(signum, frame):
                raise TimeoutError("GCS read timed out")
            signal.signal(signal.SIGALRM, _to)
            signal.alarm(timeout)
            arr = da.values
            signal.alarm(0)
            return arr
        except TimeoutError:
            signal.alarm(0)
            print(f"      timeout, attempt {attempt+1}/{tries}", flush=True)
            time.sleep(60 * (attempt + 1))
        except Exception as e:
            signal.alarm(0)
            print(f"      failed, attempt {attempt+1}/{tries}: {e}", flush=True)
            time.sleep(60 * (attempt + 1))
    raise RuntimeError("could not fetch after retries")


def raw_path(outdir, level_set, year):
    """
    Cache paths carry the LEVEL SET. Without it a 'full' run finds the
    29-channel files left by a 'core' run, skips the download, and the
    climatology then fails on a channel-count mismatch.
    """
    return f"{outdir}/raw_{level_set}_{year}.npy"


def norm_path(outdir, level_set, year):
    return f"{outdir}/norm_{level_set}_{year}.npy"


def _migrate_legacy(outdir, level_set, year, n_ch):
    """
    Adopt a pre-naming-scheme file if its channel count matches this level
    set, so an existing cache is not re-downloaded needlessly.
    """
    legacy = f"{outdir}/raw_{year}.npy"
    target = raw_path(outdir, level_set, year)
    if os.path.exists(target) or not os.path.exists(legacy):
        return
    try:
        if np.load(legacy, mmap_mode="r").shape[1] == n_ch:
            os.rename(legacy, target)
            ln = f"{outdir}/norm_{year}.npy"
            if os.path.exists(ln):
                os.rename(ln, norm_path(outdir, level_set, year))
            print(f"    adopted legacy cache for {year}", flush=True)
    except Exception:
        pass


def download_year(ds, year, level_set, outdir):
    """
    Cache one calendar year as (T, C, 120, 240) float32 plus month/hour arrays.
    Skips work only if an existing file has the RIGHT number of channels.
    """
    import pandas as pd
    spec_len = len(channel_spec(level_set))
    _migrate_legacy(outdir, level_set, year, spec_len)

    raw_p = raw_path(outdir, level_set, year)
    mon_p = f"{outdir}/months_{year}.npy"
    hor_p = f"{outdir}/hours_{year}.npy"
    if os.path.exists(raw_p) and os.path.exists(mon_p):
        got = np.load(raw_p, mmap_mode="r").shape[1]
        if got == spec_len:
            return raw_p
        print(f"    {year}: cached file has {got} channels, need {spec_len} "
              f"-- re-downloading", flush=True)
        os.remove(raw_p)

    spec = channel_spec(level_set)
    print(f"  {year}: {len(spec)} channels", flush=True)

    chans, times = [], None
    for i, (var, lev) in enumerate(spec):
        da = ds[var]
        if lev is not None:
            da = da.sel(level=lev)
        da = da.sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
        da = da.isel(latitude=slice(0, GRID_LAT))    # drop south pole row

        # WB2 stores these arrays as (time, longitude, latitude), NOT
        # (time, latitude, longitude). Transpose EXPLICITLY rather than
        # relying on the stored order -- every downstream gradient
        # calculation assumes axis 1 is latitude, and a silent transpose
        # produces a plausible-looking but geographically wrong globe.
        da = da.transpose("time", "latitude", "longitude")

        arr = _fetch(da).astype(np.float32)

        # Variance-stabilising transform before the climatology sees the
        # field. Applied here rather than at training time so the stored
        # cache, the fitted climatology and the model all agree.
        tr = TRANSFORMS.get(var)
        if tr is not None:
            kind, scale = tr
            if kind == "log1p":
                arr = np.log1p(np.maximum(arr, 0.0) / scale).astype(np.float32)
            else:
                raise ValueError(f"unknown transform {kind}")
        if arr.shape[1:] != (GRID_LAT, GRID_LON):
            raise ValueError(
                f"{var}@{lev} {year}: got {arr.shape[1:]}, "
                f"expected ({GRID_LAT}, {GRID_LON}). Check dimension order.")
        if times is None:
            times = pd.DatetimeIndex(da.time.values)
        chans.append(arr[:, None])
        if (i + 1) % 10 == 0 or i == len(spec) - 1:
            print(f"    {i+1}/{len(spec)} channels", flush=True)

    T = min(c.shape[0] for c in chans)
    data = np.concatenate([c[:T] for c in chans], axis=1)
    assert data.shape[1:] == (len(spec), GRID_LAT, GRID_LON), data.shape

    # Persist the ACTUAL coordinate arrays. Assuming an orientation is how
    # the geostrophic diagnostics silently inverted the meridional wind:
    # WB2 stores latitude ascending (south -> north), not descending.
    coord_p = f"{outdir}/coords.npz"
    if not os.path.exists(coord_p):
        lat = np.asarray(da.latitude.values, dtype=np.float64)
        lon = np.asarray(da.longitude.values, dtype=np.float64)
        np.savez(coord_p, latitude=lat, longitude=lon)
        print(f"    coords saved: lat {lat[0]:.1f} -> {lat[-1]:.1f}, "
              f"lon {lon[0]:.1f} -> {lon[-1]:.1f}", flush=True)
    np.save(raw_p, data)
    np.save(mon_p, np.asarray(times.month[:T], dtype=np.int8))
    np.save(hor_p, np.asarray(times.hour[:T],  dtype=np.int8))
    print(f"    saved {data.shape}  ({data.nbytes/1e9:.2f} GB)", flush=True)
    return raw_p


# ─────────────────────────────────────────────────────────────────────────────
class StreamingClimatology:
    """
    (month, UTC-hour) mean and std accumulated one year at a time, so the
    full training array never has to be resident.
    """
    def __init__(self, n_ch):
        shape = (12, 4, n_ch, GRID_LAT, GRID_LON)
        self.n     = np.zeros((12, 4), dtype=np.int64)
        self.sum   = np.zeros(shape, dtype=np.float64)
        self.sumsq = np.zeros(shape, dtype=np.float64)

    @staticmethod
    def _hidx(h):
        return (h // 6).astype(np.int64)

    def update(self, data, months, hours):
        if data.shape[1] != self.sum.shape[2]:
            raise ValueError(
                f"cached array has {data.shape[1]} channels, climatology "
                f"expects {self.sum.shape[2]}. A file from a different "
                f"--level_set is present; delete it or re-run after the "
                f"filenames were made level-set specific.")
        if data.shape[-2:] != (GRID_LAT, GRID_LON):
            raise ValueError(
                f"cached array is {data.shape[-2:]}, expected "
                f"({GRID_LAT}, {GRID_LON}). The raw_*.npy files were written "
                f"by the old transposing code -- delete them and re-download.")
        hi = self._hidx(np.asarray(hours))
        mo = np.asarray(months) - 1
        for m in range(12):
            for h in range(4):
                sel = (mo == m) & (hi == h)
                k = int(sel.sum())
                if k == 0:
                    continue
                block = data[sel].astype(np.float64)
                self.n[m, h]     += k
                self.sum[m, h]   += block.sum(axis=0)
                self.sumsq[m, h] += (block ** 2).sum(axis=0)

    def finalise(self, min_count=8):
        mean = np.zeros_like(self.sum, dtype=np.float32)
        std  = np.ones_like(self.sum,  dtype=np.float32)
        for m in range(12):
            for h in range(4):
                k = self.n[m, h]
                if k < min_count:
                    continue
                mu = self.sum[m, h] / k
                var = np.maximum(self.sumsq[m, h] / k - mu ** 2, 1e-12)
                mean[m, h] = mu.astype(np.float32)
                std[m, h]  = np.sqrt(var).astype(np.float32)
        std = np.maximum(std, 1e-6)
        self.mean, self.std = mean, std
        return self

    def save(self, path):
        np.savez(path, mean=self.mean, std=self.std, n=self.n)

    def transform(self, data, months, hours):
        hi = self._hidx(np.asarray(hours))
        mo = np.asarray(months) - 1
        out = np.empty(data.shape, dtype=np.float16)
        for m in range(12):
            for h in range(4):
                sel = (mo == m) & (hi == h)
                if not sel.any():
                    continue
                out[sel] = ((data[sel] - self.mean[m, h])
                            / self.std[m, h]).astype(np.float16)
        return out


def load_climatology(path):
    d = np.load(path)
    c = StreamingClimatology.__new__(StreamingClimatology)
    c.mean, c.std = d["mean"], d["std"]
    return c


# ─────────────────────────────────────────────────────────────────────────────
def load_forecast(model, level_set="core", init_times=None, lead_hours=None):
    """
    Load a WB2 forecast archive onto the same channel axis as the training
    cache, for the cross-model stage.

    Returns (data, valid_times) with data shaped
        (n_init, n_lead, C, GRID_LAT, GRID_LON)

    Forecast archives are indexed by (init_time, prediction_timedelta), unlike
    ERA5 which is indexed by time -- so this cannot simply reuse the ERA5 path.
    Normalise with the SAME climatology used for training, or model mean-state
    bias will dominate every downstream comparison.
    """
    import xarray as xr
    if model not in FORECAST_PATHS:
        raise KeyError(f"{model} not in FORECAST_PATHS: {list(FORECAST_PATHS)}")
    ds = xr.open_zarr(FORECAST_PATHS[model], storage_options={"token": "anon"},
                      consolidated=True)

    lead_name = ("prediction_timedelta" if "prediction_timedelta" in ds.dims
                 else "lead_time")
    if init_times is not None:
        ds = ds.sel(time=init_times) if "time" in ds.dims else \
             ds.sel(init_time=init_times)
    if lead_hours is not None:
        ds = ds.sel(**{lead_name: [np.timedelta64(h, "h") for h in lead_hours]})

    chans = []
    for var, lev in channel_spec(level_set):
        if var not in ds:
            raise KeyError(f"{model} lacks {var}; drop it from the spec or "
                           f"exclude this model")
        da = ds[var].sel(level=lev) if lev is not None else ds[var]
        da = da.isel(latitude=slice(0, GRID_LAT))
        # same explicit transpose as the ERA5 path; forecast archives carry
        # an extra lead-time dimension before the spatial ones
        dims = [d for d in da.dims if d not in ("latitude", "longitude")]
        da = da.transpose(*dims, "latitude", "longitude")
        arr = da.values.astype(np.float32)
        if arr.shape[-2:] != (GRID_LAT, GRID_LON):
            raise ValueError(f"{model} {var}@{lev}: got {arr.shape[-2:]}, "
                             f"expected ({GRID_LAT}, {GRID_LON})")
        chans.append(arr[:, :, None])
    data = np.concatenate(chans, axis=2)
    return data, ds


# ─────────────────────────────────────────────────────────────────────────────
def main(args):
    os.makedirs(CACHE_DIR, exist_ok=True)
    ls = args.level_set
    years_tr = list(range(int(TRAIN_PERIOD[0][:4]), int(TRAIN_PERIOD[1][:4]) + 1))
    years_te = list(range(int(NORMAL_TEST[0][:4]),  int(NORMAL_TEST[1][:4]) + 1))
    all_years = years_tr + years_te

    if args.status:
        print(summary(ls))
        done = [y for y in all_years
                if os.path.exists(raw_path(CACHE_DIR, ls, y))]
        norm = [y for y in all_years
                if os.path.exists(norm_path(CACHE_DIR, ls, y))]
        print(f"raw cached       : {done}")
        print(f"normalised cached: {norm}")
        print(f"climatology      : "
              f"{os.path.exists(f'{CACHE_DIR}/climatology_{ls}.npz')}")
        return

    print(summary(ls))
    print(f"train years {years_tr}\ntest years  {years_te}\n", flush=True)

    # ── pass 1: download ──────────────────────────────────────────────────────
    ds = open_era5()
    print("\n[1/3] downloading", flush=True)
    for y in all_years:
        t0 = time.time()
        download_year(ds, y, ls, CACHE_DIR)
        print(f"  {y} done in {(time.time()-t0)/60:.1f} min", flush=True)

    # ── pass 2: climatology from TRAINING years only ──────────────────────────
    clim_p = f"{CACHE_DIR}/climatology_{ls}.npz"
    if not os.path.exists(clim_p) or args.refit:
        print("\n[2/3] fitting (month, hour) climatology on training years",
              flush=True)
        clim = StreamingClimatology(n_channels(ls))
        for y in years_tr:
            d = np.load(raw_path(CACHE_DIR, ls, y), mmap_mode="r")
            m = np.load(f"{CACHE_DIR}/months_{y}.npy")
            h = np.load(f"{CACHE_DIR}/hours_{y}.npy")
            clim.update(np.asarray(d), m, h)
            print(f"  {y} accumulated", flush=True)
        clim.finalise().save(clim_p)
        print(f"  saved {clim_p}", flush=True)
    else:
        print(f"\n[2/3] reusing {clim_p}", flush=True)
    clim = load_climatology(clim_p)

    # ── pass 3: normalise ─────────────────────────────────────────────────────
    print("\n[3/3] normalising", flush=True)
    for y in all_years:
        out_p = norm_path(CACHE_DIR, ls, y)
        if os.path.exists(out_p) and not args.refit:
            continue
        d = np.load(raw_path(CACHE_DIR, ls, y))
        m = np.load(f"{CACHE_DIR}/months_{y}.npy")
        h = np.load(f"{CACHE_DIR}/hours_{y}.npy")
        np.save(out_p, clim.transform(d, m, h))
        print(f"  {y} normalised", flush=True)
        if args.drop_raw:
            os.remove(raw_path(CACHE_DIR, ls, y))

    meta = {"level_set": ls, "channels": channel_names(ls),
            "train_years": years_tr, "test_years": years_te,
            "grid": [GRID_LAT, GRID_LON]}
    with open(f"{CACHE_DIR}/meta_{ls}.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\ncache complete -> {CACHE_DIR}/", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--level_set", default="core", choices=list(LEVEL_SETS))
    p.add_argument("--status",   action="store_true")
    p.add_argument("--refit",    action="store_true")
    p.add_argument("--drop_raw", action="store_true",
                   help="delete raw float32 files after normalising")
    main(p.parse_args())