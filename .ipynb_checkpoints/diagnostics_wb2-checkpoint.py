"""
diagnostics_wb2.py
===================
Probe + physical-consistency diagnostics for the GLOBAL WeatherBench 2 model.

The regional scripts (physics_probe.py, physics_consistency.py) will not run
against this model. Four things changed:

  1. module paths      PhysJEPAGlobal exposes .spatial / .temporal directly,
                       with no .context wrapper, so the forward hooks differ
  2. channels          29, not 10; wind indices must be looked up by name
                       rather than hard-coded, and there is no precipitation
  3. normaliser        StreamingClimatology stores dense (12, 4, C, H, W)
                       arrays; the regional one used a dict keyed by (m, h)
  4. GEOSTROPHY        the domain is now global, and the Coriolis parameter
                       passes through ZERO at the equator. Geostrophic balance
                       is meaningless in the tropics and the residual diverges
                       there. Everything geostrophic is masked to |lat| > 20
                       and reported separately by band.

Modes:
    --mode consistency   balance, circulation, energy, spectra on the
                         generated fields (works on any model's output)
    --mode probe         layerwise linear probes on matched
                         possible/impossible sequence pairs
    --mode both

Usage:
    python diagnostics_wb2.py --mode both --ckpt phys_jepa_wb2_best.pt
"""

import os, sys, json, argparse, warnings, copy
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
    CACHE_DIR, GRID_LAT, GRID_LON, SEQ_LEN, NORMAL_TEST, DEG2M,
)
from phys_jepa_wb2 import PhysJEPAGlobal, patchify, unpatchify


# ─────────────────────────────────────────────────────────────────────────────
# Geometry, channel lookup
# ─────────────────────────────────────────────────────────────────────────────
LATS = C.lats()
LONS = C.lons()
F_COR = C.coriolis()                  # (H, 1), zero at the equator
M_LON = C.metres_per_deg_lon()        # (H, 1), zero at the poles
DLAT = DLON = C.DLAT

# Geostrophy is undefined near the equator (f -> 0) and the metric term
# degenerates at the poles. Everything balance-related uses this band.
EXTRATROPIC = (np.abs(LATS) > 20.0) & (np.abs(LATS) < 85.0)


def d_dx(f):
    return np.gradient(f, axis=1) / (DLON * np.maximum(M_LON, 1e3))


# +1 when latitude index increases northward, -1 otherwise. Determined from
# the stored coordinates rather than assumed.
_LAT_SIGN = 1.0 if C.lat_increases_northward() else -1.0


def d_dy(f):
    return _LAT_SIGN * np.gradient(f, axis=0) / (DLAT * DEG2M)


def chan_index(level_set):
    return {n: i for i, n in enumerate(C.channel_names(level_set))}


# ─────────────────────────────────────────────────────────────────────────────
# Model + data
# ─────────────────────────────────────────────────────────────────────────────
def infer_level_set(ckpt, requested, device="cpu"):
    """
    Read the level set out of the checkpoint rather than trusting the CLI.

    A `full` checkpoint loaded into a `core` model fails with a wall of
    size-mismatch errors that name every affected tensor but never the
    actual cause. The saved cfg records it, and the projector's output
    width gives the channel count directly as a fallback.
    """
    sd = torch.load(ckpt, map_location=device)
    cfg = sd.get("cfg", {})
    saved = cfg.get("level_set")
    if saved is None:
        state = sd.get("model", sd)
        w = state.get("projector.2.weight")
        if w is not None:
            n_ch = w.shape[0]
            for ls in C.LEVEL_SETS:
                if C.n_channels(ls) == n_ch:
                    saved = ls
                    break
    if saved and saved != requested:
        print(f"  checkpoint was trained with --level_set {saved}; "
              f"overriding the requested '{requested}'", flush=True)
        return saved
    return requested


def load_model(ckpt, level_set, device):
    """
    Load a checkpoint into the current class.

    Tolerates checkpoints saved before the retrodiction head existed:
    those keys are simply absent and stay at initialisation. They are
    never used here, since the diagnostics only read representations.
    Any OTHER missing key is a real mismatch and is reported loudly.

    seq_readout is forced off: z_seq costs a full extra latent-head pass
    per timestep and nothing in the diagnostics consumes it.
    """
    sd = torch.load(ckpt, map_location=device)
    cfg = sd.get("cfg", {})
    state = sd["model"] if "model" in sd else sd
    model = PhysJEPAGlobal(
        C.n_channels(level_set), C.patch_dim(level_set),
        cfg.get("hidden_dim", 256), cfg.get("phy_dim", 128),
        cfg.get("spatial_heads", 4), cfg.get("spatial_layers", 2),
        cfg.get("temporal_heads", 4), cfg.get("temporal_layers", 3),
        SEQ_LEN, 0.1,
        cfg.get("refiner", True),
        cfg.get("refiner_width", 64), cfg.get("refiner_layers", 3),
        seq_readout=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    benign = [k for k in missing if k.startswith("retro.")]
    real = [k for k in missing if not k.startswith("retro.")]
    if benign:
        print(f"  (pre-retrodiction checkpoint: {len(benign)} unused keys "
              f"left at init)", flush=True)
    if real:
        print(f"  WARNING missing keys: {real[:6]}", flush=True)
    if unexpected:
        print(f"  WARNING unexpected keys: {list(unexpected)[:6]}", flush=True)
    return model.to(device).eval(), cfg


class Denormaliser:
    """Inverse of the (month, UTC-hour) climatology, back to SI units."""
    def __init__(self, path):
        d = np.load(path)
        self.mean, self.std = d["mean"], d["std"]     # (12, 4, C, H, W)

    def __call__(self, z, month, hour):
        m, h = int(month) - 1, int(hour) // 6
        return z * self.std[m, h] + self.mean[m, h]

    def clim(self, month, hour):
        m, h = int(month) - 1, int(hour) // 6
        return self.mean[m, h]


def load_test_year(level_set):
    y = int(NORMAL_TEST[0][:4])
    p = f"{CACHE_DIR}/norm_{level_set}_{y}.npy"
    if not os.path.exists(p):
        p = f"{CACHE_DIR}/norm_{y}.npy"               # pre-naming-scheme
    data = np.load(p, mmap_mode="r")
    mon = np.load(f"{CACHE_DIR}/months_{y}.npy")
    hor = np.load(f"{CACHE_DIR}/hours_{y}.npy")
    return data, mon, hor


# ─────────────────────────────────────────────────────────────────────────────
# Physical consistency
# ─────────────────────────────────────────────────────────────────────────────
def diagnose_frame(f, idx):
    """f: (C, H, W) in SI units. Returns scalars."""
    out = {}
    band = EXTRATROPIC

    phi = f[idx["Z500"]]
    u5, v5 = f[idx["U500"]], f[idx["V500"]]
    u8, v8 = f[idx["U850"]], f[idx["V850"]]

    # ── geostrophic balance, extratropics only ───────────────────────────────
    fc = np.where(np.abs(F_COR) < 1e-5, np.nan, F_COR)
    ug = -d_dy(phi) / fc
    vg = d_dx(phi) / fc
    spd = np.sqrt(u5 ** 2 + v5 ** 2)[band]
    ageo = np.sqrt((u5 - ug) ** 2 + (v5 - vg) ** 2)[band]
    out["ageo_frac"] = float(np.sqrt(np.nanmean(ageo ** 2)) /
                             max(np.sqrt(np.nanmean(spd ** 2)), 1e-9))
    for nm, a, b in (("u", ug[band], u5[band]), ("v", vg[band], v5[band])):
        m = np.isfinite(a) & np.isfinite(b)
        out[f"geo_corr_{nm}"] = float(np.corrcoef(a[m], b[m])[0, 1])

    # separate hemispheres: a sign error in d_dy shows up here and nowhere else
    for nm, sel in (("nh", (LATS > 20) & (LATS < 85)),
                    ("sh", (LATS < -20) & (LATS > -85))):
        a, b = ug[sel], u5[sel]
        m = np.isfinite(a) & np.isfinite(b)
        out[f"geo_corr_u_{nm}"] = float(np.corrcoef(a[m], b[m])[0, 1])

    # ── divergence / vorticity ───────────────────────────────────────────────
    for lev, (u, v) in (("500", (u5, v5)), ("850", (u8, v8))):
        div = d_dx(u) + d_dy(v)
        vort = d_dx(v) - d_dy(u)
        out[f"div_vort_{lev}"] = float(
            np.sqrt((div[band] ** 2).mean()) /
            max(np.sqrt((vort[band] ** 2).mean()), 1e-12))
        out[f"_div{lev}"] = div

    d5, d8 = out.pop("_div500"), out.pop("_div850")
    out["baroclinic_corr"] = float(
        np.corrcoef(d8[band].ravel(), d5[band].ravel())[0, 1])

    # ── thermal wind ─────────────────────────────────────────────────────────
    # u_T = -(R/f) ln(p1/p2) dT/dy. The 1/f is essential: f changes sign
    # across the equator, so pooling hemispheres WITHOUT it cancels the
    # correlation to ~0 -- which is what an earlier version reported.
    if "T700" in idx:
        shear = u5 - u8
        pred_shear = -d_dy(f[idx["T700"]]) / fc
        m = band
        a, b = shear[m].ravel(), pred_shear[m].ravel()
        k = np.isfinite(a) & np.isfinite(b)
        out["thermal_wind_corr"] = float(np.corrcoef(a[k], b[k])[0, 1])

    # ── hydrostatic: thickness vs layer temperature ──────────────────────────
    if all(k in idx for k in ("Z500", "Z850", "T700")):
        thick = f[idx["Z500"]] - f[idx["Z850"]]
        out["hydro_corr"] = float(
            np.corrcoef(thick.ravel(), f[idx["T700"]].ravel())[0, 1])

    # ── energy and sharpness (global) ────────────────────────────────────────
    out["ke_500"] = float(0.5 * (u5 ** 2 + v5 ** 2).mean())
    out["ke_850"] = float(0.5 * (u8 ** 2 + v8 ** 2).mean())
    out["var_Z500"] = float(phi.var())
    out["var_T850"] = float(f[idx["T850"]].var())
    out["grad_Z500"] = float(np.sqrt(d_dx(phi) ** 2 + d_dy(phi) ** 2).mean())
    return out


def zonal_spectrum(field):
    """Global zonal spectrum. The domain IS periodic in longitude, so no
    window or detrend is needed -- unlike the regional sector version."""
    return (np.abs(np.fft.rfft(field - field.mean(-1, keepdims=True),
                               axis=-1)) ** 2).mean(0)


def run_consistency(model, data, mon, hor, denorm, idx, args, device, outdir):
    T = data.shape[0]
    starts = np.linspace(0, T - SEQ_LEN - 2,
                         min(args.n_windows, T - SEQ_LEN - 2)).astype(int)
    print(f"consistency: {len(starts)} windows", flush=True)

    srcs = ["truth", "model", "climatology", "persistence"]
    acc = {s: [] for s in srcs}
    spec = {s: [] for s in srcs}

    with torch.no_grad():
        for s in tqdm(starts, leave=False):
            ti, tgt_i = s + SEQ_LEN - 1, s + SEQ_LEN
            m, h = mon[tgt_i], hor[tgt_i]

            fields = {
                "truth":       denorm(np.asarray(data[tgt_i], np.float32), m, h),
                "climatology": denorm(np.zeros((data.shape[1], GRID_LAT,
                                                GRID_LON), np.float32), m, h),
                "persistence": denorm(np.asarray(data[ti], np.float32),
                                      mon[ti], hor[ti]),
            }
            win = torch.from_numpy(
                np.asarray(data[s:s + SEQ_LEN], np.float32)).unsqueeze(0).to(device)
            tgt = torch.from_numpy(
                np.asarray(data[tgt_i], np.float32)).unsqueeze(0).to(device)
            pf = model(win, tgt)["pred_field"].squeeze(0).cpu().numpy()
            fields["model"] = denorm(pf, m, h)

            for k, fld in fields.items():
                acc[k].append(diagnose_frame(fld, idx))
                spec[k].append(zonal_spectrum(fld[idx["Z500"]]))

    keys = list(acc["truth"][0].keys())
    summ = {s: {k: float(np.nanmean([d[k] for d in acc[s]])) for k in keys}
            for s in srcs}
    for s in srcs:
        for k in ("ke_500", "ke_850", "var_Z500", "var_T850", "grad_Z500"):
            summ[s][k + "_ratio"] = summ[s][k] / max(summ["truth"][k], 1e-12)
    sm = {s: np.mean(spec[s], 0) for s in srcs}
    nk = len(sm["truth"])
    for s in srcs:
        summ[s]["spec_ratio_hi"] = float(
            sm[s][nk // 2:].sum() / max(sm["truth"][nk // 2:].sum(), 1e-30))

    w = 13
    print(f"\n{'='*76}\nPHYSICAL CONSISTENCY (global, balance masked to "
          f"20<|lat|<85)\n{'='*76}")
    print(f"  {'diagnostic':<26}" + "".join(f"{s:>{w}}" for s in srcs))
    print(f"  {'-'*72}")
    rows = [("ageo_frac", "ageostrophic fraction"),
            ("geo_corr_u", "geo corr u"),
            ("geo_corr_v", "geo corr v"),
            ("geo_corr_u_nh", "  geo corr u, NH"),
            ("geo_corr_u_sh", "  geo corr u, SH"),
            ("thermal_wind_corr", "thermal wind corr"),
            ("hydro_corr", "hydrostatic corr"),
            ("div_vort_500", "div/vort 500"),
            ("div_vort_850", "div/vort 850"),
            ("baroclinic_corr", "baroclinic corr"),
            ("ke_500_ratio", "KE500 / truth"),
            ("var_Z500_ratio", "var Z500 / truth"),
            ("grad_Z500_ratio", "grad Z500 / truth"),
            ("spec_ratio_hi", "hi-k power / truth")]
    for k, lab in rows:
        if k in summ["truth"]:
            print(f"  {lab:<26}" + "".join(f"{summ[s][k]:>{w}.4f}" for s in srcs))

    fig, ax = plt.subplots(figsize=(7, 4.8))
    kk = np.arange(nk)
    for s, c in zip(srcs, ["#000000", "#C62828", "#2E7D32", "#EF6C00"]):
        ax.loglog(np.maximum(kk, 1), np.maximum(sm[s], 1e-30), lw=1.7,
                  color=c, ls="-" if s in ("truth", "model") else "--", label=s)
    ax.set_xlabel("zonal wavenumber"); ax.set_ylabel("Z500 power")
    ax.set_title("Global zonal spectrum", fontsize=11)
    ax.grid(which="both", color="#EEEEEE", lw=0.5); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "wb2_spectrum.png"), dpi=140,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with open(os.path.join(outdir, "wb2_consistency.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(f"\nsaved {outdir}/wb2_spectrum.png and wb2_consistency.json")


# ─────────────────────────────────────────────────────────────────────────────
# Probe
# ─────────────────────────────────────────────────────────────────────────────
CONTROLS = ["none", "clean_vs_clean"]

# Coarse violations: large, obviously unphysical. Useful for locating where
# information lives, but nothing a real model would ever do.
COARSE = ["time_reversal", "frame_teleport", "spatial_jump",
          "wind_reversal", "variable_swap", "freeze", "amplitude_scale"]

# Realistic violations: each mimics a documented failure mode of operational
# forecast models, with a severity knob so the output is a SENSITIVITY CURVE
# rather than a single number. These are the ones that transfer to the
# cross-model comparison, because they are the kinds of error GraphCast,
# Pangu or an NWP model actually make.
#
#   blur             spectral deficit at high wavenumber (ML models are
#                    known to be smoother than ERA5 and than IFS)
#   damp_extremes    tails pulled toward climatology, leaving the bulk of
#                    the distribution intact
#   phase_shift      propagating systems displaced by 1-3 gridpoints, with
#                    amplitude and spectrum untouched
#   geo_rotate       wind vectors rotated by a small angle. Wind SPEED and
#                    its full distribution are preserved exactly; only the
#                    mass-wind balance relationship is broken
#   level_decouple   one pressure level taken from a different time, so each
#                    level is individually realistic but the column is not
REALISTIC = ["blur", "damp_extremes", "phase_shift", "rotate_wind",
             "level_decouple", "damp_divergence"]

VIOLATIONS = COARSE + REALISTIC

# Default severity per realistic violation. Override with --severity.
# Calibrated so the reference model (wb2_stateonly) lands near 0.8 rather
# than saturating at 1.000. A violation pinned at ceiling cannot show whether
# a larger model improved, so these are the standard severities for every
# model comparison from here on. Recalibrate only if the reference changes.
DEFAULT_SEVERITY = {"blur": 0.5, "damp_extremes": 0.9, "phase_shift": 2,
                    "rotate_wind": 8.0, "level_decouple": None,
                    # 0.25 matches the div/vort deficit measured in
                    # GraphCast and Pangu against ERA5 at 1.5 degrees
                    "damp_divergence": 0.25,
                    # number of 6h steps replaced by 12h steps out of 7,
                    # i.e. an average rate of (7+n)/7. 2 -> 1.29x, which is
                    # a plausible timing error rather than the 2x of an
                    # every-step doubling.
                    "growth_rate": 2,
                    # exponent flattening the rain distribution; total water
                    # is preserved, so no budget check sees it
                    "drizzle_bias": 0.7,
                    # gridpoints of zonal displacement, ~6 degrees at 1.5
                    "precip_displace": 4}


def wind_channels(level_set):
    """All U/V channels, by name -- indices differ from the regional spec."""
    names = C.channel_names(level_set)
    return [i for i, n in enumerate(names) if n.startswith(("U", "V"))]


def uv_pairs(level_set):
    """[(u_idx, v_idx)] for every level plus the 10 m winds."""
    names = C.channel_names(level_set)
    idx = {n: i for i, n in enumerate(names)}
    out = []
    for lev in C.LEVEL_SETS[level_set]:
        if f"U{lev}" in idx and f"V{lev}" in idx:
            out.append((idx[f"U{lev}"], idx[f"V{lev}"]))
    if "U10" in idx and "V10" in idx:
        out.append((idx["U10"], idx["V10"]))
    return out


def level_channels(level_set, lev):
    """All channels belonging to one pressure level."""
    names = C.channel_names(level_set)
    return [i for i, n in enumerate(names)
            if n[1:] == str(lev) and not n.startswith(("MSLP", "T2m"))]


_NOOP = {}          # violation -> count of windows where nothing was applied


def _donor(mon, hor, t0, rng, n_needed, n_total, min_sep_days=5):
    """
    Pick a climatologically matched donor index: same UTC hour, month within
    +/-1, at least min_sep_days away.

    The earlier version required the SAME month and >30 days separation.
    Within a single test year a month spans at most 120 six-hourly steps, so
    that pool was always empty and the violation silently did nothing --
    every affected row came out at exactly 0.500.
    """
    m, h = int(mon[t0]), int(hor[t0])
    near = ((np.abs(mon.astype(int) - m) <= 1) |
            (np.abs(mon.astype(int) - m) >= 11))          # wrap Dec/Jan
    cand = np.where(near & (hor == h))[0]
    sep = min_sep_days * 4
    cand = cand[(np.abs(cand - t0) > sep) & (cand + n_needed < n_total)]
    return int(rng.choice(cand)) if len(cand) else None


def _damp_divergence(u, v, alpha):
    """
    Remove a fraction alpha of the DIVERGENT part of a wind field, leaving
    the rotational part essentially untouched.

    Helmholtz: v = k x grad(psi) + grad(chi), with div v = laplacian(chi).
    Solve the Poisson equation for chi and subtract alpha*grad(chi).

    The Poisson solve uses a 2D FFT on a domain mirrored in latitude, which
    makes it periodic in both directions; the mirrored half is discarded
    afterwards. Exact in longitude, approximate near the poles -- adequate
    because this is a perturbation generator, not a dynamical core.

    This is the analogue of the deficit measured in real ML forecasts:
    div/vort about 25 percent below ERA5 while vorticity is unchanged.
    """
    H, W = u.shape[-2:]
    du = (np.roll(u, -1, -1) - np.roll(u, 1, -1)) * 0.5
    dv = np.zeros_like(v)
    dv[..., 1:-1, :] = (v[..., 2:, :] - v[..., :-2, :]) * 0.5
    div = du + dv

    m = np.concatenate([div, div[..., ::-1, :]], axis=-2)   # even extension
    ky = np.fft.fftfreq(2 * H)[:, None] * 2 * np.pi
    kx = np.fft.fftfreq(W)[None, :] * 2 * np.pi
    k2 = kx ** 2 + ky ** 2
    k2[0, 0] = 1.0
    chi = np.real(np.fft.ifft2(np.fft.fft2(m, axes=(-2, -1)) / (-k2),
                               axes=(-2, -1)))[..., :H, :]

    cx = (np.roll(chi, -1, -1) - np.roll(chi, 1, -1)) * 0.5
    cy = np.zeros_like(chi)
    cy[..., 1:-1, :] = (chi[..., 2:, :] - chi[..., :-2, :]) * 0.5
    return u - alpha * cx, v - alpha * cy


def _blur(field, sigma):
    """Gaussian low-pass. Longitude wraps, latitude does not."""
    from scipy.ndimage import gaussian_filter1d
    out = gaussian_filter1d(field, sigma, axis=-1, mode="wrap")
    return gaussian_filter1d(out, sigma, axis=-2, mode="nearest")


def make_violation(kind, win, bp, data, mon, hor, t0, rng, widx,
                   sev=None, level_set="core", uvp=None):
    w = win.copy()
    T = w.shape[0]

    # ── realistic failure modes ──────────────────────────────────────────────
    if kind == "blur":
        w[bp:] = _blur(w[bp:], sev)
        return w

    if kind == "damp_extremes":
        # shrink only the tails; the field is already in anomaly units, so
        # |x| > 1 is roughly beyond one climatological standard deviation
        x = w[bp:]
        over = np.abs(x) > 1.0
        w[bp:] = np.where(over, np.sign(x) * (1.0 + (np.abs(x) - 1.0) * sev), x)
        return w

    if kind == "phase_shift":
        w[bp:] = np.roll(w[bp:], int(sev), axis=-1)
        return w

    if kind == "damp_divergence":
        for iu, iv in uvp:
            nu, nv = _damp_divergence(w[bp:, iu], w[bp:, iv], sev)
            w[bp:, iu], w[bp:, iv] = nu, nv
        return w

    if kind == "rotate_wind":
        th = np.deg2rad(sev)
        ct, st = np.cos(th), np.sin(th)
        for iu, iv in uvp:
            u, v = w[bp:, iu].copy(), w[bp:, iv].copy()
            w[bp:, iu] = ct * u - st * v
            w[bp:, iv] = st * u + ct * v
        return w

    if kind == "level_decouple":
        lev = int(rng.choice(C.LEVEL_SETS[level_set]))
        ch = level_channels(level_set, lev)
        n_after = T - bp
        s2 = _donor(mon, hor, t0 + bp, rng, n_after, len(data))
        if s2 is None:
            _NOOP[kind] = _NOOP.get(kind, 0) + 1
            return w
        si = np.clip(np.arange(s2, s2 + n_after), 0, len(data) - 1)
        w[bp:, ch] = np.asarray(data[si], np.float32)[:, ch]
        return w

    # ── coarse violations ────────────────────────────────────────────────────
    if kind == "none":
        pass
    elif kind == "clean_vs_clean":
        s2 = _donor(mon, hor, t0, rng, T, len(data))
        if s2 is None:
            _NOOP[kind] = _NOOP.get(kind, 0) + 1
        else:
            w = np.asarray(data[s2:s2 + T], np.float32).copy()
    elif kind == "time_reversal":
        w[bp:] = w[bp:][::-1]
    elif kind == "frame_teleport":
        s2 = _donor(mon, hor, t0 + bp, rng, 1, len(data))
        if s2 is None:
            _NOOP[kind] = _NOOP.get(kind, 0) + 1
        else:
            w[bp] = np.asarray(data[s2], np.float32)
    elif kind == "spatial_jump":
        w[bp:] = np.roll(w[bp:], int(rng.choice([-40, -24, 24, 40])), axis=-1)
    elif kind == "wind_reversal":
        w[bp:, widx] = -w[bp:, widx]
    elif kind == "variable_swap":
        n_after = T - bp
        s2 = _donor(mon, hor, t0 + bp, rng, n_after, len(data))
        if s2 is None:
            _NOOP[kind] = _NOOP.get(kind, 0) + 1
        else:
            si = np.clip(np.arange(s2, s2 + n_after), 0, len(data) - 1)
            w[bp:, widx] = np.asarray(data[si], np.float32)[:, widx]
    elif kind == "freeze":
        w[bp:] = w[bp - 1][None]
    elif kind == "amplitude_scale":
        w[bp:] = w[bp:] * 2.0
    return w


class Extractor:
    """
    Hooks for PhysJEPAGlobal. NOTE the module paths differ from the regional
    model: spatial/temporal hang off the top level, not off a .context wrapper.
    """
    def __init__(self, model):
        self.buf, self.handles = {}, []

        def cap(name, per_frame):
            def hook(_m, _i, out):
                o = out[0] if isinstance(out, tuple) else out
                if per_frame:
                    self.buf.setdefault(name, []).append(o.detach())
                else:
                    self.buf[name] = o.detach()
            return hook

        self.handles.append(
            model.spatial.embed.register_forward_hook(cap("patch_embed", True)))
        for i, l in enumerate(model.spatial.tr.layers):
            self.handles.append(
                l.register_forward_hook(cap(f"spatial_L{i+1}", True)))
        for i, l in enumerate(model.temporal.tr.layers):
            self.handles.append(
                l.register_forward_hook(cap(f"temporal_L{i+1}", False)))

    def close(self):
        for h in self.handles:
            h.remove()

    def run(self, win_t, model, tgt_t=None):
        self.buf = {}
        with torch.no_grad():
            out = model(win_t, tgt_t)
        feats = {}
        for k, v in self.buf.items():
            x = torch.stack(v, 1).mean(2) if isinstance(v, list) else v
            feats[k] = x.reshape(-1).cpu().numpy()
        z, zh = out["z_t"], out["z_hat"]
        phy, res = model.split(z)
        for k, t in (("z_t", z), ("z_t_phy", phy),
                     ("z_t_res", res), ("z_hat", zh)):
            feats[k] = t.mean(1).reshape(-1).cpu().numpy()
        if tgt_t is not None:
            tp = patchify(tgt_t, model.n_ch)
            pe = ((out["pred"] - tp) ** 2).mean(-1).squeeze(0).cpu().numpy()
            feats["pred_error"] = np.array([float(np.percentile(pe, 95))])
            if out["z_star"] is not None:
                le = ((zh - out["z_star"]) ** 2).mean(-1).squeeze(0).cpu().numpy()
                feats["latent_dist"] = np.array([float(np.percentile(le, 95))])
        return feats


def raw_features(win, n_ch):
    """
    Control probe: per-patch, per-channel means of the raw input window.

    win is (T, C, H, W). patchify expects (B, C, H, W), so the TIME axis is
    fed in as the batch axis -- do NOT add a batch dimension on top of it.
    Result is (T, N_SPATIAL, C) flattened.
    """
    t = torch.from_numpy(np.ascontiguousarray(win))       # (T, C, H, W)
    p = patchify(t, n_ch)                                 # (T, N, C*ph*pw)
    q = p.view(p.shape[0], p.shape[1], n_ch, -1).mean(-1)  # (T, N, C)
    return q.reshape(-1).numpy()


def split_mask(groups, seed=0, frac=0.7):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups); rng.shuffle(ug)
    tr_g = set(ug[:int(frac * len(ug))].tolist())
    tr = np.array([g in tr_g for g in groups])
    return tr, ~tr


def probe(X, y, g, k=128, seed=0, n_boot=300):
    tr, te = split_mask(g, seed)
    if tr.sum() < 10 or te.sum() < 10:
        return float("nan"), float("nan"), float("nan")
    kk = int(min(k, X.shape[1], tr.sum() - 1))
    pipe = make_pipeline(StandardScaler(),
                         PCA(n_components=kk, random_state=seed),
                         LogisticRegression(max_iter=2000))
    pipe.fit(X[tr], y[tr])
    corr = (pipe.predict(X[te]) == y[te]).astype(float)
    rng = np.random.default_rng(seed)
    tg = g[te]; ug = np.unique(tg); b = []
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), True)
        b.append(corr[np.concatenate([np.where(tg == q)[0]
                                      for q in pick])].mean())
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(corr.mean()), float(lo), float(hi)


def probe_stacked(feats, names, y, g, per_layer_k=24, seed=0, n_boot=300):
    """
    One probe over every model-internal layer at once.

    Each layer is reduced to the SAME number of components before
    concatenation, so a 2048-dim layer cannot crowd out a 128-dim one.
    Uses no decoder and no knowledge of the target frame, so it is the
    fair measure of what the representation alone supports.
    """
    tr, te = split_mask(g, seed)
    if tr.sum() < 10 or te.sum() < 10:
        return float("nan"), float("nan"), float("nan")
    blocks = []
    for n in names:
        if n not in feats:
            continue
        X = np.stack(feats[n]).astype(np.float64)
        k = int(min(per_layer_k, X.shape[1], tr.sum() - 1))
        pre = make_pipeline(StandardScaler(),
                            PCA(n_components=k, random_state=seed))
        pre.fit(X[tr])
        blocks.append(pre.transform(X))
    if not blocks:
        return float("nan"), float("nan"), float("nan")
    Z = np.concatenate(blocks, axis=1)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    clf.fit(Z[tr], y[tr])
    corr = (clf.predict(Z[te]) == y[te]).astype(float)
    rng = np.random.default_rng(seed)
    tg = g[te]; ug = np.unique(tg); b = []
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), True)
        b.append(corr[np.concatenate([np.where(tg == q)[0]
                                      for q in pick])].mean())
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(corr.mean()), float(lo), float(hi)


def probe_order(a):
    fixed = [k for k in ["raw_input", "patch_embed"] if k in a]
    sp = sorted(k for k in a if k.startswith("spatial_L"))
    tp = sorted(k for k in a if k.startswith("temporal_L"))
    tail = [k for k in ["z_t", "z_t_phy", "z_t_res", "z_hat"] if k in a]
    stack = ["ALL_LAYERS"] if "ALL_LAYERS" in a else []
    native = [k for k in ["pred_error", "latent_dist"] if k in a]
    return fixed + sp + tp + tail + stack + native


def run_probe(model, data, mon, hor, args, device, outdir, level_set):
    n_ch = C.n_channels(level_set)
    widx = wind_channels(level_set)
    print(f"probe: {len(widx)} wind channels of {n_ch}", flush=True)

    rng = np.random.default_rng(args.seed)
    avail = data.shape[0] - SEQ_LEN - 2
    starts = rng.choice(avail, min(args.n_pairs, avail), replace=False)
    ex = Extractor(model)
    results, cis = {}, {}

    uvp = uv_pairs(level_set)
    todo = CONTROLS + (args.violations if args.violations else VIOLATIONS)
    for viol in todo:
        sev = args.severity if args.severity is not None \
              else DEFAULT_SEVERITY.get(viol)
        feats, y, g, changed = {}, [], [], []
        tag = f"{viol}" + (f"@{sev}" if sev is not None
                            and viol in REALISTIC else "")
        for gi, s in enumerate(tqdm(starts, desc=tag, leave=False)):
            clean = np.asarray(data[s:s + SEQ_LEN + 1], np.float32)
            bp = int(rng.integers(2, SEQ_LEN))
            bad = make_violation(viol, clean, bp, data, mon, hor, s, rng, widx,
                                 sev=sev, level_set=level_set, uvp=uvp)
            changed.append(np.array_equal(bad, clean))
            for w9, lab in ((clean, 0), (bad, 1)):
                w = np.ascontiguousarray(w9[:SEQ_LEN])
                wt = torch.from_numpy(w).unsqueeze(0).to(device)
                tt = torch.from_numpy(
                    np.ascontiguousarray(w9[SEQ_LEN])).unsqueeze(0).to(device)
                f = ex.run(wt, model, tt)
                f["raw_input"] = raw_features(w, n_ch)
                for k, v in f.items():
                    feats.setdefault(k, []).append(v)
                y.append(lab); g.append(gi)
        y, g = np.array(y), np.array(g)
        accs, ci = {}, {}
        for k, rows in feats.items():
            a, lo, hi = probe(np.stack(rows).astype(np.float64), y, g,
                              args.n_components, args.seed)
            accs[k], ci[k] = a, [lo, hi]
        n_same = int(sum(changed))
        if viol != "none" and n_same:
            print(f"    WARNING: {n_same}/{len(starts)} pairs identical "
                  f"(violation had no effect)", flush=True)
        if _NOOP.get(viol):
            print(f"    donor pool empty for {_NOOP[viol]} windows", flush=True)
            _NOOP[viol] = 0

        stack_names = [k for k in feats
                       if k not in ("raw_input", "pred_error", "latent_dist")]
        a, lo, hi = probe_stacked(feats, stack_names, y, g,
                                  args.stack_per_layer, args.seed)
        accs["ALL_LAYERS"], ci["ALL_LAYERS"] = a, [lo, hi]

        results[tag], cis[tag] = accs, ci
        best = max((v, k) for k, v in accs.items()
                   if k not in ("raw_input", "ALL_LAYERS"))
        print(f"  {tag:<22} raw {accs['raw_input']:.3f}   "
              f"all-layers {accs['ALL_LAYERS']:.3f}   "
              f"best-single {best[1]} {best[0]:.3f}"
              f"{'  [control]' if viol in CONTROLS else ''}", flush=True)
    ex.close()

    keys = list(results.keys())
    ctrl_keys = [k for k in keys if k in CONTROLS]
    viol_keys = [k for k in keys if k not in CONTROLS]
    order = probe_order(results[viol_keys[0]])
    print(f"\n{'='*(22+10*len(order))}\nLAYERWISE PROBE ACCURACY\n"
          f"{'='*(22+10*len(order))}")
    print(f"  {'violation':<20}" + "".join(f"{k[:9]:>10}" for k in order))
    for v in ctrl_keys:
        print(f"  {v+' [ctrl]':<20}" +
              "".join(f"{results[v].get(k, np.nan):>10.3f}" for k in order))
    print(f"  {'-'*(20+10*len(order))}")
    for v in viol_keys:
        print(f"  {v:<20}" +
              "".join(f"{results[v].get(k, np.nan):>10.3f}" for k in order))

    ctrl = results["clean_vs_clean"]
    print(f"\n  Headroom over clean_vs_clean (* = bootstrap CI clears it)")
    print(f"  {'violation':<20}" + "".join(f"{k[:9]:>10}" for k in order))
    for v in viol_keys:
        cell = []
        for k in order:
            d = results[v].get(k, np.nan) - ctrl.get(k, np.nan)
            lo = cis[v].get(k, [np.nan])[0]
            cell.append(f"{d:>+9.3f}"
                        + ("*" if lo > ctrl.get(k, np.nan) else " "))
        print(f"  {v:<20}" + "".join(cell))

    with open(os.path.join(outdir, "wb2_probe.json"), "w") as f:
        json.dump({"acc": results, "ci": cis}, f, indent=2)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(order))
    cm = plt.get_cmap("tab10")
    cv = [ctrl.get(k, np.nan) for k in order]
    ax.fill_between(x, 0.4, cv, color="#BDBDBD", alpha=0.35, zorder=0)
    for i, v in enumerate(viol_keys):
        ax.plot(x, [results[v].get(k, np.nan) for k in order], marker="o",
                lw=1.7, color=cm(i % 10), label=v)
    ax.axhline(0.5, color="k", lw=0.9, ls="--", alpha=0.6)
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=45, ha="right",
                                         fontsize=8)
    ax.set_ylim(0.4, 1.02); ax.set_ylabel("linear probe accuracy")
    ax.set_title("Global model — where violation information is decodable\n"
                 "grey band = false-positive floor (two equally physical windows)",
                 fontsize=11)
    ax.grid(color="#EEEEEE", lw=0.6); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "wb2_probe.png"), dpi=140,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nsaved {outdir}/wb2_probe.png and wb2_probe.json")


# ─────────────────────────────────────────────────────────────────────────────
def main(a):
    outdir = a.outdir or "diagnostics_wb2"
    os.makedirs(outdir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}", flush=True)

    la = C.lats()
    print(f"latitude axis: {la[0]:.1f} -> {la[-1]:.1f}  "
          f"({'ascending, index 0 = south' if C.lat_increases_northward() else 'descending, index 0 = north'})",
          flush=True)
    if C._coords_file() is None:
        print("  WARNING: cache/coords.npz not found -- orientation is being "
              "ASSUMED.\n  Re-run preprocess_wb2.py (downloads are skipped) "
              "to write it.", flush=True)

    a.level_set = infer_level_set(a.ckpt, a.level_set, dev)
    model, cfg = load_model(a.ckpt, a.level_set, dev)
    print(f"loaded {a.ckpt}  "
          f"({sum(p.numel() for p in model.parameters() if p.requires_grad):,} "
          f"params, level_set={a.level_set}, {C.n_channels(a.level_set)} ch)")

    data, mon, hor = load_test_year(a.level_set)
    print(f"test year: {data.shape}", flush=True)
    idx = chan_index(a.level_set)
    denorm = Denormaliser(f"{CACHE_DIR}/climatology_{a.level_set}.npz")

    if a.mode in ("consistency", "both"):
        run_consistency(model, data, mon, hor, denorm, idx, a, dev, outdir)
    if a.mode in ("probe", "both"):
        run_probe(model, data, mon, hor, a, dev, outdir, a.level_set)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="both",
                   choices=["consistency", "probe", "both"])
    p.add_argument("--ckpt", default="phys_jepa_wb2_best.pt")
    p.add_argument("--level_set", default="core", choices=list(C.LEVEL_SETS))
    p.add_argument("--n_windows",    type=int, default=150)
    p.add_argument("--n_pairs",      type=int, default=1460)
    p.add_argument("--n_components", type=int, default=128)
    p.add_argument("--stack_per_layer", type=int, default=24,
                   help="components kept per layer in the ALL_LAYERS probe")
    p.add_argument("--violations", nargs="+", default=None,
                   help=f"subset to run. coarse: {' '.join(COARSE)} | "
                        f"realistic: {' '.join(REALISTIC)}")
    p.add_argument("--severity", type=float, default=None,
                   help="override severity for realistic violations: blur "
                        "sigma in gridpoints, damp_extremes tail factor "
                        "(1=none), phase_shift gridpoints, geo_rotate degrees")
    p.add_argument("--seed",         type=int, default=0)
    p.add_argument("--outdir", default=None)
    main(p.parse_args())