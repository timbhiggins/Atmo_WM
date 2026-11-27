"""

Usage:
    for A in 8 16 32; do for F in 1 0.5 0.25 0.1; do
      python Fig6_8_part1.py --ckpt wb2_precip_best.pt --level_set full_precip \
        --models hres graphcast_hres_init --leads 48 72 96 120 144 168 192 216 240 \
        --violations rotate_wind --mode both --geo_angle $A --geo_fraction $F
    done; done
"""

import os, sys, json, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

import wb2_config as C
from wb2_config import (
    CACHE_DIR, GRID_LAT, GRID_LON, SEQ_LEN, FORECAST_PATHS, NORMAL_TEST,
    channel_spec,
)
from Fig3 import (make_open_violation, OPEN, precip_codec,
                          moisture_channels, precip_channel)
from diagnostics_wb2 import (
    load_model, infer_level_set, Denormaliser, chan_index, diagnose_frame,
    zonal_spectrum, Extractor, make_violation, uv_pairs, wind_channels,
    split_mask, VIOLATIONS, REALISTIC, DEFAULT_SEVERITY, load_test_year,
)

STEP_H = 6

DEFAULT_VIOLATIONS = ["blur", "damp_extremes", "rotate_wind", "growth_rate",
                      "phase_shift", "level_decouple"]


def cache_key(*parts):
    import hashlib
    return hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest()[:12]


def cache_load(path):
    import pickle
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


def cache_save(path, obj):
    import pickle
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def open_forecast(model):
    import xarray as xr
    if model not in FORECAST_PATHS:
        raise KeyError(f"{model} not in FORECAST_PATHS: {list(FORECAST_PATHS)}")
    ds = xr.open_zarr(FORECAST_PATHS[model],
                      storage_options={"token": "anon"}, consolidated=True)
    lead = ("prediction_timedelta" if "prediction_timedelta" in ds.dims
            else "lead_time")
    init = "time" if "time" in ds.dims else "init_time"
    return ds, init, lead


def check_coverage(ds, level_set):
    """
    Confirm the archive carries every variable AND every pressure level our
    channel spec needs, before any data is fetched.

    Levels matter as much as variables: GenCast, for instance, has all the
    right variables but omits 50 hPa, which slips past a variable-only check
    and then fails deep inside the fetch loop with a bare KeyError.
    """
    want_lev = sorted({lev for _, lev in channel_spec(level_set)
                       if lev is not None})
    have_lev = ([int(v) for v in np.atleast_1d(ds.level.values)]
                if "level" in ds.coords else [])
    miss_lev = [l for l in want_lev if l not in have_lev]
    miss_var = sorted({v for v, _ in channel_spec(level_set)
                       if v not in ds.data_vars})
    return {"ok": not miss_lev and not miss_var,
            "missing_levels": miss_lev, "missing_vars": miss_var,
            "have_levels": have_lev,
            "usable_levels": [l for l in want_lev if l in have_lev]}


def fetch_window(ds, init_name, lead_name, level_set, init_idx, end_lead_h):
    """
    (8, C, GRID_LAT, GRID_LON) float32 for one init, leads end-42h .. end.
    Returns None if any required variable or lead is unavailable.
    """
    leads = [end_lead_h - STEP_H * k for k in range(SEQ_LEN - 1, -1, -1)]
    td = [np.timedelta64(h, "h") for h in leads]
    chans = []
    for var, lev in channel_spec(level_set):
        if var not in ds:
            return None, f"missing variable {var}"
        da = ds[var].sel(level=lev) if lev is not None else ds[var]
        try:
            da = da.isel({init_name: init_idx}).sel({lead_name: td})
        except Exception as e:
            return None, f"lead selection failed: {str(e)[:60]}"
        da = da.isel(latitude=slice(0, GRID_LAT))
        dims = [d for d in da.dims if d not in ("latitude", "longitude")]
        da = da.transpose(*dims, "latitude", "longitude")
        arr = np.asarray(da.values, dtype=np.float32)

        tr = C.TRANSFORMS.get(var)
        if tr is not None:
            kind, scale = tr
            if kind == "log1p":
                arr = np.log1p(np.maximum(arr, 0.0) / scale).astype(np.float32)
            else:
                raise ValueError(f"unknown transform {kind}")

        if arr.shape != (SEQ_LEN, GRID_LAT, GRID_LON):
            return None, f"unexpected shape {arr.shape} for {var}"
        if not np.isfinite(arr).all():
            frac = 100.0 * (~np.isfinite(arr)).mean()
            lv = f"@{lev}" if lev is not None else ""
            return None, f"non-finite values in {var}{lv} ({frac:.2f}% of points)"
        chans.append(arr[:, None])
    return np.concatenate(chans, axis=1), None


def valid_times(ds, init_name, init_idx, end_lead_h):
    """Valid datetimes for the 8 frames, for climatology lookup."""
    import pandas as pd
    t0 = pd.Timestamp(np.asarray(ds[init_name].values)[init_idx])
    leads = [end_lead_h - STEP_H * k for k in range(SEQ_LEN - 1, -1, -1)]
    return [t0 + pd.Timedelta(hours=h) for h in leads]


def normalise(win, times, denorm):
    """Raw SI -> (month, hour) standardised anomalies, frame by frame."""
    out = np.empty_like(win, dtype=np.float32)
    for k, t in enumerate(times):
        m, h = int(t.month) - 1, int(t.hour) // 6
        out[k] = (win[k] - denorm.mean[m, h]) / denorm.std[m, h]
    return out



def era5_window(data, mon, hor, end_index):
    s = end_index - SEQ_LEN + 1
    if s < 0 or end_index >= data.shape[0]:
        return None
    return np.asarray(data[s:end_index + 1], np.float32)


def index_of(times, target):
    """Index into the cached test year for a given valid time."""
    import pandas as pd
    base = pd.Timestamp(f"{int(NORMAL_TEST[0][:4])}-01-01")
    delta = (target - base).total_seconds() / 3600.0
    idx = int(round(delta / STEP_H))
    return idx if 0 <= idx < len(times) else None


def train_violation_probes(model, data, mon, hor, level_set, args, device,
                           denorm_ref=None):
    """
    For each violation, fit a probe on ERA5 clean-vs-violated ALL_LAYERS
    features and return the fitted pipeline plus the clean-score
    distribution, so forecast scores can be reported as a percentile
    against real reanalysis rather than as a bare probability.
    """
    ex = Extractor(model)
    widx, uvp = wind_channels(level_set), uv_pairs(level_set)
    rng = np.random.default_rng(args.seed)
    avail = data.shape[0] - SEQ_LEN - 2
    starts = rng.choice(avail, min(args.n_train_pairs, avail), replace=False)

    probes = {}

    todo = list(args.violations) + [f"__null{i}" for i in range(args.n_null)]
    stacker = None
    for viol in todo:
        is_null = viol.startswith("__null")
        kind = "clean_vs_clean" if is_null else viol
        sev = DEFAULT_SEVERITY.get(kind)
        if kind == "drizzle_bias" and args.drizzle_gamma is not None:
            sev = args.drizzle_gamma
        if kind in ("moisture_persist", "precip_persist"):
            sev = args.persist_dilate
        rows, y = [], []
        for s in tqdm(starts, desc=f"fit {viol}", leave=False):
            clean = np.asarray(data[s:s + SEQ_LEN + 1], np.float32)
            bp = int(rng.integers(1, SEQ_LEN - 1))
            disp = args.decouple_displace
            if kind in ("moisture_decouple", "precip_decouple") and disp > 0:

                pc = precip_channel(level_set)
                chans = (moisture_channels(level_set)
                         if kind == "moisture_decouple"
                         else ([pc] if pc is not None else []))
                N = SEQ_LEN + 1
                if not chans or s + N + disp > len(data):
                    continue
                bad = clean.copy()
                bad[bp:, chans] = np.asarray(
                    data[s + bp + disp:s + N + disp], np.float32)[:, chans]
            elif kind == "rotate_wind" and (args.geo_fraction < 1.0
                                           or args.geo_angle is not None):

                ang = (args.geo_angle if args.geo_angle is not None
                       else DEFAULT_SEVERITY["rotate_wind"])
                th = np.deg2rad(ang); ct, st = np.cos(th), np.sin(th)
                bad = clean.copy()
                if args.geo_fraction < 1.0:
                    H, W = bad.shape[-2:]
                    M = rng.random((H, W)) < args.geo_fraction
                else:
                    M = None
                for iu, iv in uvp:
                    u = bad[bp:, iu].copy(); v = bad[bp:, iv].copy()
                    ru = ct * u - st * v; rv = st * u + ct * v
                    if M is None:
                        bad[bp:, iu] = ru; bad[bp:, iv] = rv
                    else:
                        bad[bp:, iu] = np.where(M, ru, u)
                        bad[bp:, iv] = np.where(M, rv, v)
            elif kind in OPEN:
                mt = [int(mon[min(s + k, len(mon) - 1)])
                      for k in range(SEQ_LEN + 1)]
                ht = [int(hor[min(s + k, len(hor) - 1)])
                      for k in range(SEQ_LEN + 1)]
                cod = (precip_codec(level_set, denorm_ref, mt, ht)
                       if kind == "drizzle_bias" else None)
                bad = make_open_violation(kind, clean, bp, data, mon, hor, s,
                                          rng, level_set, uvp, sev=sev,
                                          codec=cod,
                                          persist_thr=args.persist_threshold)
                if bad is None:
                    continue
            else:
                bad = make_violation(kind, clean, bp, data, mon, hor, s, rng,
                                     widx, sev=sev, level_set=level_set,
                                     uvp=uvp)
            for w9, lab in ((clean, 0), (bad, 1)):
                wt = torch.from_numpy(
                    np.ascontiguousarray(w9[:SEQ_LEN])).unsqueeze(0).to(device)
                rows.append(layer_dict(ex.run(wt, model, None)))
                y.append(lab)

        y = np.array(y)
        g = np.repeat(np.arange(len(y) // 2), 2)
        tr, cal = split_mask(g, args.seed, frac=0.7)
        stk = LayerStacker(args.stack_per_layer, args.seed).fit(
            [rows[i] for i in np.where(tr)[0]])
        X = stk.transform(rows)
        pipe = make_pipeline(StandardScaler(),
                             PCA(n_components=min(args.n_components,
                                                  X.shape[1], int(tr.sum()) - 1),
                                 random_state=args.seed),
                             LogisticRegression(max_iter=3000))
        pipe.fit(X[tr], y[tr])

        cal_clean = pipe.decision_function(X[cal & (y == 0)])
        cal_bad = pipe.decision_function(X[cal & (y == 1)])
        thr = float(np.percentile(cal_clean, 100 - args.fpr))
        probes[viol] = {
            "pipe": pipe,
            "stacker": stk,
            "era5_scores": cal_clean.tolist(),
            "threshold": thr,
            "clean_mean": float(cal_clean.mean()),
            "clean_sd": float(cal_clean.std() + 1e-9),
            "held_out_acc": float(pipe.score(X[cal], y[cal])),
            "detect_rate": float((cal_bad > thr).mean()),
            "era5_flag_rate": float((cal_clean > thr).mean()),
        }
        probes[viol]["is_null"] = is_null
        p = probes[viol]
        if is_null:
            print(f"  null  {viol:<16} held-out acc {p['held_out_acc']:.3f}   "
                  f"(should be near 0.50 -- no signal by construction)",
                  flush=True)
        else:
            print(f"  probe {viol:<16} held-out acc {p['held_out_acc']:.3f}   "
                  f"catches {100*p['detect_rate']:.0f}% of real violations "
                  f"at {100*p['era5_flag_rate']:.0f}% FPR", flush=True)
    ex.close()
    return probes


LAYER_KEYS = None


def layer_dict(f):
    """Model-internal layers only -- no decoder output, no target frame."""
    global LAYER_KEYS
    keys = [k for k in sorted(f)
            if k not in ("raw_input", "pred_error", "latent_dist")]
    if LAYER_KEYS is None:
        LAYER_KEYS = keys
    return {k: f[k] for k in LAYER_KEYS}


class LayerStacker:
    """
    Standardise and PCA EACH LAYER SEPARATELY, then concatenate.

    Concatenating raw layers and running a single PCA lets the 2048-dim
    layers dominate total variance and crowds out signal living in the
    128-dim latents -- in a matched synthetic test that costs 0.93 -> 0.63
    accuracy. Equal per-layer budgets preserve it. This is the same
    construction diagnostics_wb2.probe_stacked uses; the two must match or
    the ceiling measured there does not apply here.
    """
    def __init__(self, per_layer_k=24, seed=0):
        self.k, self.seed, self.pre = per_layer_k, seed, {}

    def fit(self, rows):
        for key in LAYER_KEYS:
            X = np.stack([r[key] for r in rows]).astype(np.float64)
            k = int(min(self.k, X.shape[1], len(X) - 1))
            p = make_pipeline(StandardScaler(),
                              PCA(n_components=k, random_state=self.seed))
            p.fit(X)
            self.pre[key] = p
        return self

    def transform(self, rows):
        return np.concatenate(
            [self.pre[key].transform(
                np.stack([r[key] for r in rows]).astype(np.float64))
             for key in LAYER_KEYS], axis=1)


def matched_era5_scores(times, data, mon, hor, year, probes, ex, model, dev):
    """
    Score ERA5 windows ending at the SAME valid times as the forecast
    windows, through the same probes.

    Requires the reference year to be in the cache. Returns {} if it is
    not, in which case the caller falls back to the probe's own held-out
    ERA5 scores -- valid, but not time-matched.
    """
    import pandas as pd
    if data is None:
        return {}
    base = pd.Timestamp(f"{year}-01-01")
    out = {v: [] for v in probes}
    ok = []
    for j, t in enumerate(times):
        idx = int(round((pd.Timestamp(t) - base).total_seconds() / 3600 / STEP_H))
        s = idx - SEQ_LEN + 1
        if s < 0 or idx >= data.shape[0]:
            continue
        w = np.asarray(data[s:idx + 1], np.float32)
        if not np.isfinite(w).all():
            continue
        wt = torch.from_numpy(np.ascontiguousarray(w)).unsqueeze(0).to(dev)
        ld = layer_dict(ex.run(wt, model, None))
        for v, p in probes.items():
            out[v].append(float(p["pipe"].decision_function(
                p["stacker"].transform([ld]))[0]))
        ok.append(j)
    return out, np.array(ok, dtype=int)


def entry_from(n_ok, bias, bias_ch, cons, a):
    bc = np.mean(np.stack(bias_ch), axis=0)
    names_ch = C.channel_names(a.level_set)
    worst = int(np.argmax(np.abs(bc)))
    return {"n": n_ok, "bias": float(np.mean(bias)),
            "bias_worst_channel": [names_ch[worst], float(bc[worst])],
            "bias_per_channel": {names_ch[i]: float(bc[i])
                                 for i in range(len(names_ch))},
            "consistency": {k: float(np.nanmean([c[k] for c in cons]))
                            for k in cons[0]}}


def main(a):
    if a.decouple_displace:
        tag = f"disp{a.decouple_displace}"
    elif a.geo_fraction < 1.0 or a.geo_angle is not None:
        tag = (f"geo_a{int(a.geo_angle if a.geo_angle is not None else 8)}"
               f"_f{int(round(a.geo_fraction * 100))}")
    elif a.drizzle_gamma is not None:
        tag = f"drz_g{a.drizzle_gamma}"
    elif any("persist" in v for v in a.violations):
        tag = f"persist_t{int(round(a.persist_threshold * 100))}"
    elif a.violations == ["growth_rate"] or (len(a.violations) == 1
                                             and a.violations[0] == "growth_rate"):
        tag = "growth"
    else:
        tag = ""
    outdir = a.outdir or (f"crossmodel_wb2_{tag}" if tag else "crossmodel_wb2")
    os.makedirs(outdir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    a.level_set = infer_level_set(a.ckpt, a.level_set, dev)
    if C.has_precip(a.level_set) and a.violations == DEFAULT_VIOLATIONS:
        a.violations = a.violations + ["drizzle_bias", "precip_displace"]
        print(f"level set carries precipitation -- adding "
              f"drizzle_bias and precip_displace", flush=True)
    model, cfg = load_model(a.ckpt, a.level_set, dev)
    idx = chan_index(a.level_set)
    denorm = Denormaliser(f"{CACHE_DIR}/climatology_{a.level_set}.npz")
    print(f"model: {a.ckpt}  level_set {a.level_set} "
          f"({C.n_channels(a.level_set)} ch)\n", flush=True)

    data, mon, hor = load_test_year(a.level_set)
    ref_year = a.ref_year
    ref_p = f"{CACHE_DIR}/norm_{a.level_set}_{ref_year}.npy"
    if os.path.exists(ref_p):
        ref_data = np.load(ref_p, mmap_mode="r")
        ref_mon = np.load(f"{CACHE_DIR}/months_{ref_year}.npy")
        ref_hor = np.load(f"{CACHE_DIR}/hours_{ref_year}.npy")
        print(f"ERA5 reference year {ref_year}: {ref_data.shape}", flush=True)
    else:
        ref_data = ref_mon = ref_hor = None
        print(f"WARNING: {ref_p} not found -- the ERA5 comparison will NOT be "
              f"time-matched.\n  Forecast windows will be compared against "
              f"held-out {NORMAL_TEST[0][:4]} windows instead, which confounds "
              f"model\n  differences with year-to-year sampling. Cache "
              f"{ref_year} to fix:\n    (set NORMAL_TEST to {ref_year} "
              f"temporarily, or add it to the year list)", flush=True)

    probes = {}
    if a.mode in ("probe", "both"):
        key = cache_key(a.ckpt, a.level_set, tuple(a.violations), a.n_null,
                        a.n_train_pairs, a.stack_per_layer, a.seed,
                        a.decouple_displace, a.geo_angle, a.geo_fraction,
                        a.drizzle_gamma, a.persist_dilate, a.persist_threshold)
        pk = os.path.join(a.cache_dir, f"probes_{key}.pkl")
        probes = None if a.refresh else cache_load(pk)
        if probes is not None:
            print(f"reusing fitted probes from {pk}", flush=True)
            for v, p in probes.items():
                if not v.startswith("__null"):
                    print(f"  probe {v:<16} held-out acc "
                          f"{p['held_out_acc']:.3f}", flush=True)
        else:
            print("fitting violation probes on ERA5 ...", flush=True)
            probes = train_violation_probes(model, data, mon, hor,
                                            a.level_set, a, dev,
                                            denorm_ref=denorm)
            cache_save(pk, probes)
        print(flush=True)

    ex = Extractor(model)
    results = {}

    for name in a.models:
        print(f"{'='*64}\n{name}\n{'='*64}", flush=True)
        try:
            ds, init_name, lead_name = open_forecast(name)
        except Exception as e:
            print(f"  cannot open: {str(e)[:100]}", flush=True)
            continue

        cov = check_coverage(ds, a.level_set)
        if not cov["ok"]:
            print(f"  SKIPPED -- incompatible with level_set "
                  f"'{a.level_set}'", flush=True)
            if cov["missing_levels"]:
                print(f"    missing levels: {cov['missing_levels']}", flush=True)
                print(f"    archive has:    {cov['have_levels']}", flush=True)
            if cov["missing_vars"]:
                print(f"    missing vars:   {cov['missing_vars']}", flush=True)
            print(f"    -> compare this model on a level set it supports, or "
                  f"train a reference model on the shared subset", flush=True)
            results[name] = {"skipped": cov}
            continue
        import pandas as pd
        init_vals = pd.DatetimeIndex(np.asarray(ds[init_name].values))
        in_win = ((init_vals >= pd.Timestamp(a.init_start)) &
                  (init_vals <= pd.Timestamp(a.init_end)))
        avail = np.where(in_win)[0]
        if len(avail) == 0:
            print(f"  no init times in [{a.init_start}, {a.init_end}] "
                  f"(archive spans {init_vals[0].date()} .. "
                  f"{init_vals[-1].date()})", flush=True)
            results[name] = {"skipped": {"reason": "no inits in window"}}
            continue
        picks = avail[np.linspace(0, len(avail) - 1,
                                  min(a.n_init, len(avail))).astype(int)]
        print(f"  {len(picks)} inits from {init_vals[picks[0]].date()} "
              f"to {init_vals[picks[-1]].date()}", flush=True)
        results[name] = {}

        for lead in a.leads:
            if lead < STEP_H * (SEQ_LEN - 1):
                print(f"  lead {lead}h too short for an {SEQ_LEN}-frame "
                      f"window (need >= {STEP_H*(SEQ_LEN-1)}h)", flush=True)
                continue
            cons, fps, bias, bias_ch, n_ok = [], [], [], [], 0
            zwins = []          
            ref_times = []
            skipped = []
            wkey = cache_key(a.level_set, a.init_start, a.init_end, a.n_init)
            wk = os.path.join(a.cache_dir,
                              f"win_{name}_{lead}h_{wkey}.pkl")
            cached = None if a.refresh else cache_load(wk)
            fetched = [] if cached is None else cached
            if cached is not None:
                print(f"    reusing {len(cached)} cached windows", flush=True)

            iterator = ([] if cached is not None
                        else tqdm(picks, desc=f"{name} @{lead}h", leave=False))
            for ii in iterator:
                win, err = fetch_window(ds, init_name, lead_name,
                                        a.level_set, int(ii), lead)
                if win is None:
                    skipped.append(err)
                    continue
                fetched.append((win, valid_times(ds, init_name, int(ii), lead)))
            if cached is None:
                cache_save(wk, fetched)

            for win, times in fetched:

                cons.append(diagnose_frame(win[-1], idx))
                m, h = int(times[-1].month) - 1, int(times[-1].hour) // 6
                b = (win[-1] - denorm.mean[m, h]) / denorm.std[m, h]
                bias.append(float(np.mean(b, axis=(1, 2)).mean()))
                bias_ch.append(np.mean(b, axis=(1, 2)))

                if probes:
                    zwins.append(normalise(win, times, denorm))
                    ref_times.append(times[-1])
                n_ok += 1

            fps_raw, fps_deb = [], []
            if probes and zwins:
                Z = np.stack(zwins)
                good = np.isfinite(Z).all(axis=(1, 2, 3, 4))
                if not good.all():
                    print(f"    dropping {int((~good).sum())} window(s) with "
                          f"non-finite values after normalisation", flush=True)
                    Z = Z[good]
                if len(Z) == 0:
                    print(f"    no finite windows -- skipping probe pass",
                          flush=True)
                    fps = []
                    results[name][str(lead)] = entry_from(
                        n_ok, bias, bias_ch, cons, a)
                    continue

                off = Z.mean(axis=(0, 1, 3, 4))
                for zi in range(Z.shape[0]):
                    for tag, arr in (("raw", Z[zi]),
                                     ("deb", Z[zi] - off[None, :, None, None])):
                        wt = torch.from_numpy(
                            np.ascontiguousarray(arr)).unsqueeze(0).to(dev)
                        ld = layer_dict(ex.run(wt, model, None))
                        row = {}
                        for v, p in probes.items():
                            fv = p["stacker"].transform([ld])
                            d = float(p["pipe"].decision_function(fv)[0])
                            row[v] = {
                                "score": d,
                                "sigma": (d - p["clean_mean"]) / p["clean_sd"],
                                "flag": float(d > p["threshold"])}
                        (fps_raw if tag == "raw" else fps_deb).append(row)
                fps = fps_raw

            if skipped:
                from collections import Counter
                for reason, cnt in Counter(skipped).most_common(3):
                    print(f"    skipped {cnt}/{len(picks)}: {reason}",
                          flush=True)
            if n_ok == 0:
                print(f"  lead {lead}h: no usable windows", flush=True)
                continue
            bc = np.mean(np.stack(bias_ch), axis=0)
            names_ch = C.channel_names(a.level_set)
            worst = int(np.argmax(np.abs(bc)))
            entry = {"n": n_ok,
                     "bias": float(np.mean(bias)),
                     "bias_worst_channel": [names_ch[worst], float(bc[worst])],
                     "bias_per_channel": {names_ch[i]: float(bc[i])
                                          for i in range(len(names_ch))},
                     "consistency": {k: float(np.nanmean([c[k] for c in cons]))
                                     for k in cons[0]}}
            entry["consistency_samples"] = {
                k: [float(c[k]) for c in cons] for k in cons[0]}
            if fps:
                entry["fingerprint"] = {
                    v: float(np.mean([f[v]["sigma"] for f in fps]))
                    for v in probes}
                entry["flag_rate"] = {
                    v: float(np.mean([f[v]["flag"] for f in fps]))
                    for v in probes}
                entry["flag_rate_debiased"] = {
                    v: float(np.mean([f[v]["flag"] for f in fps_deb]))
                    for v in probes}
                entry["channel_offset_max"] = float(np.abs(off).max())

                ref_scores, paired_idx = matched_era5_scores(
                    ref_times, ref_data, ref_mon, ref_hor, ref_year,
                    probes, ex, model, dev)

                entry["paired"] = {}
                if len(paired_idx):
                    keep = [i for i in paired_idx if i < len(fps_deb)]
                    for v in probes:
                        fc = np.array([fps_deb[i][v]["score"] for i in keep])
                        er = np.asarray(ref_scores[v])[:len(keep)]
                        d = fc - er
                        sd = d.std(ddof=1) + 1e-12
                        entry["paired"][v] = {
                            "mean": float(d.mean()),
                            "effect": float(d.mean() / sd),
                            "t": float(d.mean() / (sd / np.sqrt(len(d)))),
                            "n": int(len(d))}

                entry["auc_vs_era5"], entry["auc_ci"] = {}, {}
                entry["n_ref"] = len(next(iter(ref_scores.values()), []))
                for v, p in probes.items():
                    ref = (np.asarray(ref_scores[v]) if ref_scores.get(v)
                           else np.asarray(p["era5_scores"]))
                    fc = np.array([f[v]["score"] for f in fps_deb])
                    lab = np.r_[np.zeros(len(ref)), np.ones(len(fc))]
                    val = np.r_[ref, fc]
                    entry["auc_vs_era5"][v] = float(roc_auc_score(lab, val))
                    bs = []
                    rr = np.random.default_rng(a.seed)
                    for _ in range(400):
                        i = rr.integers(0, len(fc), len(fc))
                        j = rr.integers(0, len(ref), len(ref))
                        bs.append(roc_auc_score(
                            lab, np.r_[ref[j], fc[i]]))
                    entry["auc_ci"][v] = [float(np.percentile(bs, 2.5)),
                                          float(np.percentile(bs, 97.5))]
            results[name][str(lead)] = entry
            print(f"  lead {lead:>4}h  n={n_ok:>3}  "
                  f"ageo {entry['consistency']['ageo_frac']:.3f}  "
                  f"hi-k {entry['consistency'].get('grad_Z500', float('nan')):.1f}",
                  flush=True)

    ex.close()

    print(f"\n{'='*64}\nERA5 reference\n{'='*64}", flush=True)
    ref = []
    for s in np.linspace(SEQ_LEN, data.shape[0] - 2, a.n_init).astype(int):
        w = era5_window(data, mon, hor, int(s))
        if w is None:
            continue
        m, h = int(mon[s]), int(hor[s])
        ref.append(diagnose_frame(denorm(w[-1], m, h), idx))
    era5_cons = {k: float(np.nanmean([c[k] for c in ref])) for k in ref[0]}
    results["era5"] = {"reference": {"n": len(ref), "consistency": era5_cons}}
    results["era5"]["reference"]["consistency_samples"] = {
                k: [float(c[k]) for c in ref] for k in ref[0]}
    print(f"  n={len(ref)}  ageo {era5_cons['ageo_frac']:.3f}", flush=True)

    rows = [("ageo_frac", "ageostrophic frac"), ("geo_corr_v", "geo corr v"),
            ("div_vort_500", "div/vort 500"), ("baroclinic_corr", "baroclinic"),
            ("thermal_wind_corr", "thermal wind"), ("ke_500", "KE500"),
            ("grad_Z500", "grad Z500")]
    print(f"\n{'='*84}\nPHYSICAL CONSISTENCY vs LEAD TIME "
          f"(ERA5 reference in first column)\n{'='*84}")
    for key, lab in rows:
        print(f"\n  {lab}   ERA5 {era5_cons.get(key, float('nan')):.4f}")
        for name in [m for m in a.models if m in results and "skipped" not in results[m]]:
            cells = []
            for lead in a.leads:
                e = results[name].get(str(lead))
                cells.append(f"{e['consistency'][key]:>9.4f}" if e
                             else f"{'--':>9}")
            print(f"    {name:<16}" +
                  "".join(cells) + "   leads " +
                  " ".join(f"{l}h" for l in a.leads))

    if probes:
        print(f"\n{'='*92}\nsecondary: POPULATION SEPARATION FROM ERA5 "
              f"(unpaired)\n{'='*92}")
        print(f"  AUC between a model's window scores and held-out clean "
              f"ERA5 scores, along each")
        print(f"  direction. The NULL FLOOR row is the AUC reached by "
              f"directions fitted on a")
        print(f"  signal-free contrast (clean ERA5 vs other clean ERA5): "
              f"forecasts are out of")
        print(f"  distribution in general and separate along ANY direction, "
              f"so that floor -- not")
        print(f"  0.50 -- is what a violation must beat. A * marks a CI "
              f"clearing the floor.")
        print(f"  'disc' is the probe's accuracy on genuine violations; "
              f"below 0.55 the direction")
        print(f"  carries no violation information and its AUC means only "
              f"'not ERA5'.")
        nulls = [k for k in probes if k.startswith("__null")]

        print(f"\n{'='*94}\nPAIRED FORECAST-MINUS-ERA5, PROJECTED ONTO EACH "
              f"VIOLATION DIRECTION\n{'='*94}")
        print(f"  Each forecast window is differenced against the ERA5 window "
              f"at the SAME valid")
        print(f"  time, so the synoptic situation cancels. Values are effect "
              f"sizes (mean/sd of")
        print(f"  the paired difference); t is the paired t-statistic. The "
              f"NULL rows use")
        print(f"  signal-free directions and give the floor from generic "
              f"forecast error.")
        print(f"  |t| > 3 is a solid signal at these sample sizes.")
        for name in [m for m in a.models if m in results
                     and "skipped" not in results[m]]:
            has = any("paired" in results[name].get(str(l), {})
                      for l in a.leads)
            if not has:
                continue
            print(f"\n  {name}")
            print(f"    {'direction':<18}" +
                  "".join(f"{str(l)+'h':>18}" for l in a.leads) + f"{'disc':>7}")
            nullrows = []
            for lead in a.leads:
                e = results[name].get(str(lead), {}).get("paired", {})
                nullrows.append(max((abs(e[k]["effect"]) for k in nulls
                                     if k in e), default=float("nan")))
            print(f"    {'NULL (max |eff|)':<18}" +
                  "".join(f"{x:>18.2f}" for x in nullrows) + f"{'--':>7}")
            print(f"    {'-'*(18 + 18*len(a.leads) + 7)}")
            for v in a.violations:
                cells = []
                for i, lead in enumerate(a.leads):
                    e = results[name].get(str(lead), {}).get("paired", {})
                    if v not in e:
                        cells.append(f"{'--':>18}")
                        continue
                    ef, t = e[v]["effect"], e[v]["t"]
                    mark = "*" if (abs(t) > 3 and abs(ef) > nullrows[i]) else " "
                    cells.append(f"{ef:>+10.2f} t={t:>+5.1f}{mark}")
                print(f"    {v:<18}" + "".join(cells) +
                      f"{probes[v]['held_out_acc']:>7.2f}")
        print(f"\n  Sign matters: positive means the forecast moves TOWARD "
              f"that violation,")
        print(f"  negative means AWAY from it (more physical than reanalysis "
              f"in that respect).")
        for name in [m for m in a.models if m in results
                     and "skipped" not in results[m]]:
            print(f"\n  {name}")
            print(f"    {'direction':<18}" +
                  "".join(f"{str(l)+'h':>13}" for l in a.leads) +
                  f"{'disc':>7}   verdict")
            null_auc = {}
            for lead in a.leads:
                e = results[name].get(str(lead))
                null_auc[lead] = (max(e["auc_vs_era5"][k] for k in nulls)
                                  if e and nulls and "auc_vs_era5" in e
                                  else float("nan"))
            print(f"    {'NULL FLOOR (max)':<18}" +
                  "".join(f"{null_auc[l]:>13.3f}" for l in a.leads) +
                  f"{'--':>7}   generic out-of-distribution")
            print(f"    {'-'*(18 + 13*len(a.leads) + 7)}")
            for v in a.violations:
                cells, beats = [], 0
                for lead in a.leads:
                    e = results[name].get(str(lead))
                    if not e or "auc_vs_era5" not in e:
                        cells.append(f"{'--':>13}")
                        continue
                    auc = e["auc_vs_era5"][v]
                    lo, _ = e["auc_ci"][v]
                    nf = null_auc[lead]
                    over = lo > nf
                    beats += int(over)
                    cells.append(f"{auc:>12.3f}" + ("*" if over else " "))
                disc = probes[v]["held_out_acc"]
                if disc < 0.55:
                    verdict = "direction is noise -- ignore"
                elif beats == 0:
                    verdict = "no better than generic OOD"
                else:
                    verdict = f"clears null at {beats}/{len(a.leads)} leads"
                print(f"    {v:<18}" + "".join(cells) +
                      f"{disc:>7.2f}   {verdict}")

        print(f"\n{'='*88}\nsecondary: percent of windows past a "
              f"{a.fpr:.0f}%-FPR threshold  (RAW/DEBIASED)\n{'='*88}")
        print(f"  Cells read  RAW/DEBIASED.  Threshold set on held-out clean "
              f"ERA5 at a {a.fpr:.0f}%")
        print(f"  false-positive rate, so {a.fpr:.0f}% is the floor. DEBIASED "
              f"removes each channel's")
        print(f"  mean offset before encoding: a large RAW-minus-DEBIASED gap "
              f"means the probe")
        print(f"  was firing on mean-state bias, not on structure. Trust the "
              f"DEBIASED column.")
        print(f"  'ceiling' is how often the probe catches a genuine violation "
              f"of that type.")
        for name in [m for m in a.models if m in results and "skipped" not in results[m]]:
            print(f"\n  {name}")
            print(f"    {'violation':<18}" +
                  "".join(f"{str(l)+'h':>10}" for l in a.leads) +
                  f"{'ERA5':>8}{'ceiling':>9}")
            for v in a.violations:
                cells = []
                for lead in a.leads:
                    e = results[name].get(str(lead))
                    if not e or "flag_rate" not in e:
                        cells.append(f"{'--':>9}")
                        continue
                    r = 100 * e["flag_rate"][v]
                    d = 100 * e["flag_rate_debiased"][v]
                    cells.append(f"{r:>3.0f}%/{d:<3.0f}%")
                p = probes[v]
                note = ("   UNUSABLE"
                        if 100 * p["detect_rate"] < a.min_ceiling else "")
                print(f"    {v:<18}" + "".join(cells) +
                      f"{100*p['era5_flag_rate']:>7.0f}%"
                      f"{100*p['detect_rate']:>8.0f}%" + note)

        print(f"\n{'='*88}\nsame thing in sigma above the ERA5 clean "
              f"distribution\n{'='*88}")
        for name in [m for m in a.models if m in results and "skipped" not in results[m]]:
            print(f"\n  {name}")
            print(f"    {'violation':<18}" +
                  "".join(f"{str(l)+'h':>10}" for l in a.leads))
            for v in a.violations:
                cells = []
                for lead in a.leads:
                    e = results[name].get(str(lead))
                    val = e.get("fingerprint", {}).get(v) if e else None
                    cells.append(f"{val:>+10.2f}" if val is not None
                                 else f"{'--':>10}")
                print(f"    {v:<18}" + "".join(cells))

    print(f"\n  mean-state bias vs training climatology, in climatological "
          f"sigma\n  (averaged over channels; worst channel named):")
    for name in [m for m in a.models if m in results and "skipped" not in results[m]]:
        cells, worst = [], ""
        for l in a.leads:
            e = results[name].get(str(l))
            if e:
                cells.append(f"{e['bias']:>+9.3f}")
                worst = f"  worst @{l}h: {e['bias_worst_channel'][0]} " \
                        f"{e['bias_worst_channel'][1]:+.2f}"
            else:
                cells.append(f"{'--':>9}")
        print(f"    {name:<16}" + "".join(cells) + worst)

    results["meta"] = {"decouple_displace": a.decouple_displace, "fpr": a.fpr,
                       "geo_angle": (a.geo_angle if a.geo_angle is not None
                                     else DEFAULT_SEVERITY["rotate_wind"]),
                       "geo_fraction": a.geo_fraction,
                       "drizzle_gamma": (a.drizzle_gamma if a.drizzle_gamma
                                         is not None
                                         else DEFAULT_SEVERITY["drizzle_bias"]),
                       "persist_dilate": a.persist_dilate,
                       "persist_threshold": a.persist_threshold}
    if probes:
        keep = [v for v in probes if not v.startswith("__null")]
        results["meta"]["disc"] = {v: probes[v]["held_out_acc"] for v in keep}
        results["meta"]["ceiling"] = {v: probes[v]["detect_rate"] for v in keep}
        results["meta"]["era5_flag_rate"] = {v: probes[v]["era5_flag_rate"]
                                             for v in keep}
    with open(os.path.join(outdir, "crossmodel.json"), "w") as f:
        json.dump(results, f, indent=2)
    make_plots(results, era5_cons, a, outdir)
    print(f"\nsaved {outdir}/crossmodel.json and figures")


def make_plots(results, era5_cons, a, outdir):
    names = [m for m in a.models if m in results and m != "era5"
             and "skipped" not in results[m]]
    if not names:
        return
    cmap = plt.get_cmap("tab10")

    keys = [("ageo_frac", "ageostrophic fraction"),
            ("div_vort_500", "div/vort 500"),
            ("grad_Z500", "mean |grad Z500|"),
            ("ke_500", "KE 500")]
    #fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4.2))
    #for ax, (k, lab) in zip(np.atleast_1d(axes), keys):
    #    for i, n in enumerate(names):
    #        xs = [l for l in a.leads if str(l) in results[n]]
    #        ys = [results[n][str(l)]["consistency"][k] for l in xs]
    #        ax.plot(xs, ys, marker="o", color=cmap(i), lw=1.8, label=n)
    #    if k in era5_cons:
    #        ax.axhline(era5_cons[k], color="k", ls="--", lw=1.4, label="ERA5")
    #    ax.set_xlabel("lead time (h)"); ax.set_ylabel(lab)
    #    ax.grid(color="#EEEEEE", lw=0.6); ax.legend(fontsize=8)
    #fig.suptitle("Physical consistency of forecast fields vs lead time",
    #             fontsize=13, y=1.03)
    #fig.tight_layout()
    #fig.savefig(os.path.join(outdir, "consistency_vs_lead.png"), dpi=140,
    #            bbox_inches="tight", facecolor="white")
    #plt.close(fig)

    #if not any("auc_vs_era5" in results[n].get(str(a.leads[0]), {})
    #           for n in names):
    #    return
    #fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 4.8),
    #                         squeeze=False)
    #for j, n in enumerate(names):
    #    ax = axes[0][j]
    #    for i, v in enumerate(a.violations):
    #        xs = [l for l in a.leads
    #              if str(l) in results[n] and "auc_vs_era5" in results[n][str(l)]]
    #        ys = [results[n][str(l)]["auc_vs_era5"][v] for l in xs]
    #        ax.plot(xs, ys, marker="o", color=cmap(i % 10), lw=1.7, label=v)
    #    ax.axhline(0.5, color="k", lw=1.2, ls="--", label="= ERA5")
    #    ax.set_ylim(0.3, 1.0)
    #    ax.set_xlabel("lead time (h)")
    #    ax.set_ylabel("AUC vs ERA5 along violation direction")
    #    ax.set_title(n, fontsize=11)
    #    ax.grid(color="#EEEEEE", lw=0.6); ax.legend(fontsize=7.5, ncol=2)
    #fig.suptitle("Violation fingerprint: which named failure mode does each "
    #             "model resemble?\ndashed line = false-positive floor on real "
    #             "ERA5", fontsize=12.5, y=1.04)
    #fig.tight_layout()
    #fig.savefig(os.path.join(outdir, "Fig.png"), dpi=140,
    #            bbox_inches="tight", facecolor="white")
    #plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="wb2_precip_best.pt")
    p.add_argument("--level_set", default="full", choices=list(C.LEVEL_SETS))
    p.add_argument("--models", nargs="+",
                   default=["hres", "graphcast"],
                   help=f"any of {list(FORECAST_PATHS)}")
    p.add_argument("--leads", type=int, nargs="+", default=[48, 120, 240],
                   help="lead times in hours; must be >= 42")
    p.add_argument("--n_init", type=int, default=1460)
    p.add_argument("--init_start", default="2020-01-01",
                   help="common init window; without it the HRES archive "
                        "(2016-2022) is sampled over seven years while the "
                        "ML archives cover one")
    p.add_argument("--init_end",   default="2020-12-31")
    p.add_argument("--ref_year",   type=int, default=2020,
                   help="ERA5 year used for the time-matched reference")
    p.add_argument("--mode", default="both",
                   choices=["consistency", "probe", "both"])
    p.add_argument("--violations", nargs="+", default=DEFAULT_VIOLATIONS,
                   help="realistic failure modes are the informative ones here")
    p.add_argument("--n_train_pairs", type=int, default=1460)
    p.add_argument("--stack_per_layer", type=int, default=24,
                   help="PCA components kept PER LAYER before concatenation")
    p.add_argument("--n_null", type=int, default=3,
                   help="signal-free directions fitted as an out-of-"
                        "distribution floor for the AUC comparison")
    p.add_argument("--min_ceiling", type=float, default=40.0,
                   help="a probe catching fewer than this percent of genuine "
                        "violations is reported as UNUSABLE rather than as a "
                        "low flag rate")
    p.add_argument("--fpr", type=float, default=5.0,
                   help="false-positive rate on clean ERA5 used to set the "
                        "flag threshold, in percent")
    p.add_argument("--n_components", type=int, default=128,
                   help="final-PCA components; 128 matches head_to_head so "
                        "disc is one recipe across the paper")
    p.add_argument("--decouple_displace", type=int, default=0,
                   help="0 = random-donor decouple (default). N>0 replaces the "
                        "moisture/precip channel with the same field displaced "
                        "N 6h-steps. Run once per displacement (0 1 2 4 8 16); "
                        "forecast windows are cached and SHARED across runs.")
    p.add_argument("--geo_angle", type=float, default=None,
                   help="override rotate_wind angle in degrees (default 8)")
    p.add_argument("--geo_fraction", type=float, default=1.0,
                   help="fraction of gridpoints rotated for rotate_wind; <1.0 "
                        "gives a SPARSE, localized rotation. Sweep with "
                        "--geo_angle to build the angle x sparsity figure.")
    p.add_argument("--drizzle_gamma", type=float, default=None,
                   help="override drizzle_bias gamma exponent (default 0.7); "
                        "lower flattens the rain distribution more")
    p.add_argument("--persist_dilate", type=int, default=2,
                   help="frames an event is stretched for moisture_persist / "
                        "precip_persist (the severity axis)")
    p.add_argument("--persist_threshold", type=float, default=0.5,
                   help="event-intensity threshold (fraction of window peak) "
                        "for the persistence violations; higher = only strong "
                        "events qualify, so more windows are skipped")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache_dir", default="/scratch/hay3fm/crossmodel_cache",
                   help="fitted probes and fetched forecast windows are "
                        "cached here; reruns skip both")
    p.add_argument("--refresh", action="store_true",
                   help="ignore the cache and recompute everything")
    p.add_argument("--outdir", default=None)
    main(p.parse_args())