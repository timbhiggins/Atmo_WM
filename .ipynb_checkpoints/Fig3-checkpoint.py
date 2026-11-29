import os, json, argparse, warnings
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
from tqdm import tqdm

import wb2_config as C
from wb2_config import CACHE_DIR, GRID_LAT, GRID_LON, SEQ_LEN
from diagnostics_wb2 import (
    load_model, infer_level_set, Denormaliser, chan_index, diagnose_frame,
    Extractor, make_violation, uv_pairs, wind_channels, split_mask,
    load_test_year, DEFAULT_SEVERITY, level_channels,
)

CLOSED_FORM = ["damp_divergence", "rotate_wind", "blur", "damp_extremes"]

OPEN = ["moisture_decouple", "precip_decouple", "moisture_persist",
        "precip_persist", "growth_rate", "intensity_swap", "drizzle_bias",
        "precip_displace"]

DECOUPLE_CONTROL = ["z500_decouple", "zcol_decouple"]
CLOSED_FORM = CLOSED_FORM + DECOUPLE_CONTROL

PRECIP_VIOLATIONS = ("drizzle_bias", "precip_displace", "precip_decouple",
                     "precip_persist")


DEFAULT_VIOLATIONS = [v for v in CLOSED_FORM + OPEN if v != "intensity_swap"]


def precip_channel(level_set):
    names = C.channel_names(level_set)
    return names.index("PR6") if "PR6" in names else None


def precip_codec(level_set, denorm, months, hours):
    """
    (to_physical, to_normalised) for the precipitation channel.

    normalised  ->  * std + mean  ->  expm1 * scale  ->  mm
    mm          ->  log1p(/scale) ->  (- mean) / std ->  normalised
    """
    pc = precip_channel(level_set)
    if pc is None:
        return None
    scale = C.TRANSFORMS[C.PRECIP_VAR][1]

    def _ms(k):
        m = int(months[k]) - 1
        h = int(hours[k]) // 6
        return denorm.mean[m, h, pc], denorm.std[m, h, pc]

    def to_phys(z, k):
        mu, sd = _ms(k)
        return np.expm1(np.maximum(z * sd + mu, 0.0)) * scale

    def to_norm(p, k):
        mu, sd = _ms(k)
        return ((np.log1p(np.maximum(p, 0.0) / scale) - mu) / sd).astype(
            np.float32)

    return to_phys, to_norm


def moisture_channels(level_set):
    return [i for i, n in enumerate(C.channel_names(level_set))
            if n.startswith("Q")]


def _decouple_channels(kind, level_set):
    """Channels a generic '<field>_decouple' control replaces. 'zcol' = the
    whole geopotential column; otherwise an exact channel-name match
    (case-insensitive): z500 -> Z500, t850 -> T850, etc. Returns [] if the
    field is absent from this level set (caller then skips the window)."""
    names = C.channel_names(level_set)
    base = kind[:-len("_decouple")]
    if base == "zcol":
        return [i for i, n in enumerate(names) if n.startswith("Z")]
    up = base.upper()
    return [i for i, n in enumerate(names) if n.upper() == up]


def make_open_violation(kind, win9, bp, data, mon, hor, t0, rng,
                        level_set, uvp, sev=None, codec=None, persist_thr=0.5):
    """
    win9 is (9, C, H, W). Returns a corrupted copy, or None if no suitable
    donor window exists.

    `sev` defaults to the calibrated value for this violation, so existing
    callers that do not pass it still get the intended severity. Without the
    parameter, growth_rate / drizzle_bias / precip_displace raised NameError
    the moment they were reached.
    """
    w = win9.copy()
    T = w.shape[0]
    if sev is None:
        sev = DEFAULT_SEVERITY.get(kind)


    if kind == "drizzle_bias" and codec is None:
        raise ValueError(
            "drizzle_bias needs codec=(to_physical, to_normalised); "
            "the cache holds standardised anomalies, not log1p(p/scale)")

    def donor(n_needed, min_sep_days=5):
        m, h = int(mon[t0]), int(hor[t0])
        near = ((np.abs(mon.astype(int) - m) <= 1) |
                (np.abs(mon.astype(int) - m) >= 11))
        cand = np.where(near & (hor == h))[0]
        cand = cand[(np.abs(cand - t0) > min_sep_days * 4) &
                    (cand + n_needed < len(data))]
        return int(rng.choice(cand)) if len(cand) else None

    if kind == "moisture_decouple":
        qi = moisture_channels(level_set)
        s2 = donor(T)
        if s2 is None:
            return None
        w[bp:, qi] = np.asarray(data[s2 + bp:s2 + T], np.float32)[:, qi]
        return w

    if kind == "precip_decouple":

        pc = precip_channel(level_set)
        if pc is None:
            return None
        s2 = donor(T)
        if s2 is None:
            return None
        w[bp:, pc] = np.asarray(data[s2 + bp:s2 + T], np.float32)[:, pc]
        return w

    if kind.endswith("_decouple") and kind not in (
            "moisture_decouple", "precip_decouple"):

        ch = _decouple_channels(kind, level_set)
        if not ch:
            return None
        s2 = donor(T)
        if s2 is None:
            return None
        w[bp:, ch] = np.asarray(data[s2 + bp:s2 + T], np.float32)[:, ch]
        return w

    if kind in ("moisture_persist", "precip_persist"):

        pc = precip_channel(level_set)
        chans = (moisture_channels(level_set) if kind == "moisture_persist"
                 else ([pc] if pc is not None else []))
        if not chans:
            return None
        dilate = int(sev) if sev else 2
        a = w[:, chans].mean(axis=(1, 2, 3))          # per-frame intensity
        peak = a[bp:].max()
        cand = [e for e in range(bp, T - 1)
                if a[e] >= persist_thr * peak and a[e] > a[e + 1]]
        if not cand:
            return None                                # no event to stretch
        e = max(cand, key=lambda k: a[k])
        src = ([e] * dilate + list(range(e + 1, T)))[:T - 1 - e]
        for off, k in enumerate(range(e + 1, T)):
            w[k, chans] = win9[src[off], chans]
        return w

    if kind == "growth_rate":

        n_dbl = int(sev) if sev is not None else 2
        n_dbl = max(0, min(n_dbl, T - 1))
        steps = np.ones(T - 1, dtype=int)
        if n_dbl:
            steps[rng.choice(T - 1, n_dbl, replace=False)] = 2
        offs = np.concatenate([[0], np.cumsum(steps)])
        if t0 + int(offs[-1]) >= len(data):
            return None
        seq = np.asarray(data[t0 + offs], np.float32)
        w[bp:] = seq[bp:T]
        return w

    if kind == "drizzle_bias":

        pc = precip_channel(level_set)
        if pc is None:
            return None
        gamma = 0.7 if sev is None else float(sev)
        to_phys, to_norm = codec
        for k in range(bp, T):
            p = np.maximum(to_phys(w[k, pc], k), 0.0)     # mm per 6 h
            tot = p.sum()
            if tot <= 0:
                continue
            q = np.power(p, gamma)
            q *= tot / max(q.sum(), 1e-30)                # conserve total
            w[k, pc] = to_norm(q, k)
        return w

    if kind == "precip_displace":

        pc = precip_channel(level_set)
        if pc is None:
            return None
        shift = int(sev) if sev is not None else 4
        w[bp:, pc] = np.roll(w[bp:, pc], shift, axis=-1)
        return w

    if kind == "intensity_swap":
        s2 = donor(T)
        if s2 is None:
            return None
        alt = np.asarray(data[s2:s2 + T], np.float32)
        for iu, iv in uvp:
            ke_o = np.sqrt(w[bp:, iu] ** 2 + w[bp:, iv] ** 2) + 1e-6
            ke_n = np.sqrt(alt[bp:, iu] ** 2 + alt[bp:, iv] ** 2) + 1e-6
            r = ke_o / ke_n
            w[bp:, iu] = alt[bp:, iu] * r
            w[bp:, iv] = alt[bp:, iv] * r
        return w

    raise ValueError(kind)


def closed_form_features(win, idx, denorm, mon_t, hor_t):
    """
    A deliberately strong model-free feature vector: physical diagnostics on
    every frame, plus per-channel moments and their time differences.
    """
    feats = []
    diags = []
    for k in range(win.shape[0]):
        f = denorm(win[k], mon_t[k], hor_t[k])
        d = diagnose_frame(f, idx)
        diags.append([d[q] for q in sorted(d)])
    diags = np.asarray(diags, dtype=np.float64)          # (T, n_diag)
    feats.append(diags.ravel())
    feats.append(np.diff(diags, axis=0).ravel())         # evolution of each

    mu = win.mean(axis=(2, 3))                           # (T, C)
    sd = win.std(axis=(2, 3))
    feats += [mu.ravel(), sd.ravel(),
              np.diff(mu, axis=0).ravel(), np.diff(sd, axis=0).ravel()]
    out = np.concatenate(feats)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def wm_features(f):
    keys = [k for k in sorted(f)
            if k not in ("raw_input", "pred_error", "latent_dist")]
    return {k: f[k] for k in keys}


def fit_probe(X, y, g, seed=0, n_comp=128, return_ci=False,
              n_boot=1000, ci=95):
    tr, te = split_mask(g, seed)
    k = int(min(n_comp, X.shape[1], int(tr.sum()) - 1))
    pipe = make_pipeline(StandardScaler(),
                         PCA(n_components=k, random_state=seed),
                         LogisticRegression(max_iter=3000))
    pipe.fit(X[tr], y[tr])
    if not return_ci:
        return float(pipe.score(X[te], y[te]))

    correct = (pipe.predict(X[te]) == y[te]).astype(float)
    gte = g[te]
    ug = np.unique(gte)
    rows_by_g = {q: np.where(gte == q)[0] for q in ug}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(ug, len(ug), replace=True)
        rows = np.concatenate([rows_by_g[q] for q in pick])
        boots[b] = correct[rows].mean()
    lo_q, hi_q = (100 - ci) / 2.0, 100 - (100 - ci) / 2.0
    lo, hi = np.percentile(boots, [lo_q, hi_q])
    return float(correct.mean()), float(lo), float(hi)


def stack_layers(rows, per_layer_k, seed, tr):
    keys = list(rows[0].keys())
    blocks = []
    for key in keys:
        X = np.stack([r[key] for r in rows]).astype(np.float64)
        k = int(min(per_layer_k, X.shape[1], int(tr.sum()) - 1))
        pre = make_pipeline(StandardScaler(),
                            PCA(n_components=k, random_state=seed))
        pre.fit(X[tr])
        blocks.append(pre.transform(X))
    return np.concatenate(blocks, axis=1)


def run_displace_sweep(model, ex, data, mon, hor, idx, denorm, level_set,
                       a, dev, outdir):
    """
    Sweep the moisture/precip decouple over TEMPORAL DISPLACEMENT instead of a
    random same-month donor: the channel at frame k is replaced by the same
    field `disp` 6h-steps away, so the field stays real and same-magnitude and
    only its PHASE relative to the circulation is broken. Small disp = a nearly
    physical, hard-to-detect lag (fields are ~0.99 autocorrelated at 6h); the
    random donor is the fully-decoupled asymptote.

    Reports probe accuracy (= disc) and the closed-form baseline vs
    displacement, for moisture and precip. The hypothesis: as displacement
    shrinks the violation becomes more realistic and disc should FALL toward
    chance -- the curve shows how sensitivity degrades as the perturbation
    approaches something a real model might actually do.
    """
    rng = np.random.default_rng(a.seed)
    avail = data.shape[0] - 2 * SEQ_LEN - 4
    starts = rng.choice(avail, min(a.n_pairs, avail), replace=False)

    fields = {"moisture": moisture_channels(level_set)}
    pc = precip_channel(level_set)
    if pc is not None:
        fields["precip"] = [pc]
    else:
        print("  precip channel ABSENT -- sweeping moisture only "
              "(use a '*_precip' level set for precip)", flush=True)

    N = SEQ_LEN + 1
    results = {}
    for fname, chans in fields.items():
        if not chans:
            continue
        print(f"\n  {fname} decouple displacement sweep:", flush=True)
        curve = []
        for disp in list(a.displacements) + ["random"]:
            wm_rows, cf_rows, y, g = [], [], [], []
            n_skip = 0
            for gi, s in enumerate(starts):
                clean = np.asarray(data[s:s + N], np.float32)
                bp = int(rng.integers(1, SEQ_LEN - 1))
                bad = clean.copy()
                if disp == "random":
                    m, h = int(mon[s]), int(hor[s])
                    near = ((np.abs(mon.astype(int) - m) <= 1) |
                            (np.abs(mon.astype(int) - m) >= 11))
                    cand = np.where(near & (hor == h))[0]
                    cand = cand[(np.abs(cand - s) > 5 * 4) &
                                (cand + N < len(data))]
                    if len(cand) == 0:
                        n_skip += 1
                        continue
                    s2 = int(rng.choice(cand))
                    bad[bp:, chans] = np.asarray(
                        data[s2 + bp:s2 + N], np.float32)[:, chans]
                else:
                    d = int(disp)
                    if s + N + d > len(data):        # displaced source runs off end
                        n_skip += 1
                        continue
                    bad[bp:, chans] = np.asarray(
                        data[s + bp + d:s + N + d], np.float32)[:, chans]
                mt = [int(mon[min(s + k, len(mon) - 1)]) for k in range(SEQ_LEN)]
                ht = [int(hor[min(s + k, len(hor) - 1)]) for k in range(SEQ_LEN)]
                for w9, lab in ((clean, 0), (bad, 1)):
                    w = np.ascontiguousarray(w9[:SEQ_LEN])
                    wt = torch.from_numpy(w).unsqueeze(0).to(dev)
                    wm_rows.append(wm_features(ex.run(wt, model, None)))
                    cf_rows.append(closed_form_features(w, idx, denorm, mt, ht))
                    y.append(lab); g.append(gi)
            if not y:
                continue
            y, g = np.array(y), np.array(g)
            tr, _ = split_mask(g, a.seed)
            wm = fit_probe(stack_layers(wm_rows, a.stack_per_layer, a.seed, tr),
                           y, g, a.seed)
            cf = fit_probe(np.stack(cf_rows), y, g, a.seed)
            hours = "random" if disp == "random" else int(disp) * 6
            curve.append({"displacement_h": hours, "world_model": wm,
                          "closed_form": cf, "n_pairs": int(len(y) // 2),
                          "skipped": n_skip})
            print(f"    disp {str(hours):>7}  WM {wm:.3f}  baseline {cf:.3f}"
                  f"  (n={len(y)//2})", flush=True)
        results[fname] = curve

    with open(os.path.join(outdir, "displace_sweep.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig, axes = plt.subplots(1, len(results), figsize=(5.6 * len(results), 4.4),
                             squeeze=False)
    for j, (fname, curve) in enumerate(results.items()):
        ax = axes[0][j]
        num = [c for c in curve if c["displacement_h"] != "random"]
        rnd = next((c for c in curve if c["displacement_h"] == "random"), None)
        xs = [c["displacement_h"] for c in num]
        ax.plot(xs, [c["world_model"] for c in num], marker="o", lw=1.9,
                color="#C62828", label="world model (disc)")
        ax.plot(xs, [c["closed_form"] for c in num], marker="s", lw=1.9,
                color="#1565C0", label="closed-form baseline")
        if rnd is not None:
            ax.axhline(rnd["world_model"], color="#C62828", ls="--", lw=1.2,
                       alpha=0.7, label="WM, random donor")
            ax.axhline(rnd["closed_form"], color="#1565C0", ls="--", lw=1.2,
                       alpha=0.7, label="baseline, random donor")
        ax.axhline(0.5, color="k", lw=0.9, ls=":", alpha=0.6)
        ax.set_xlabel("moisture/precip displacement (hours)")
        ax.set_ylabel("probe accuracy (clean vs displaced)")
        ax.set_ylim(0.45, 1.02)
        ax.set_title(f"{fname} decouple", fontsize=15)
        ax.grid(color="#EEEEEE", lw=0.6)
        if j == 0:
            ax.legend(fontsize=8)
    fig.suptitle("Detectability vs how realistic the decouple is\n"
                 "(small displacement = subtle, realistic lag; dashed = "
                 "fully-decoupled random-donor asymptote)", fontsize=12.5,
                 y=1.03)
    fig.tight_layout()
    out = os.path.join(outdir, "displace_sweep.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nsaved {out} and displace_sweep.json")


def main(a):
    outdir = a.outdir or "figures"
    os.makedirs(outdir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    a.level_set = infer_level_set(a.ckpt, a.level_set, dev)
    model, _ = load_model(a.ckpt, a.level_set, dev)
    idx = chan_index(a.level_set)
    denorm = Denormaliser(f"{CACHE_DIR}/climatology_{a.level_set}.npz")
    data, mon, hor = load_test_year(a.level_set)
    widx, uvp = wind_channels(a.level_set), uv_pairs(a.level_set)
    # Extra donor-decouple controls by channel name -> "<name>_decouple".
    # Reported as closed-form (not in OPEN) but built by make_open_violation.
    if a.decouple_channel:
        extra = [f"{c.lower()}_decouple" for c in a.decouple_channel]
        a.violations = list(a.violations) + [e for e in extra
                                             if e not in a.violations]
    pc = precip_channel(a.level_set)
    print(f"level_set {a.level_set} ({C.n_channels(a.level_set)} ch), "
          f"{len(moisture_channels(a.level_set))} moisture channels, "
          f"precipitation channel: "
          f"{'PR6 at index ' + str(pc) if pc is not None else 'ABSENT'}",
          flush=True)
    if pc is None:
        skipped_precip = [v for v in a.violations if v in PRECIP_VIOLATIONS]
        if skipped_precip:
            print(f"  {skipped_precip} will be SKIPPED -- they need a "
                  f"'*_precip' level set", flush=True)
    print(flush=True)

    ex = Extractor(model)
    if a.displace_sweep:
        run_displace_sweep(model, ex, data, mon, hor, idx, denorm,
                           a.level_set, a, dev, outdir)
        ex.close()
        return
    rng = np.random.default_rng(a.seed)
    avail = data.shape[0] - 2 * SEQ_LEN - 4
    starts = rng.choice(avail, min(a.n_pairs, avail), replace=False)

    results = {}
    for viol in a.violations:
        is_open = viol in OPEN                 # report GROUP (closed vs open)
        built_open = is_open or viol.endswith("_decouple")   # which maker
        sev = DEFAULT_SEVERITY.get(viol)
        wm_rows, cf_rows, y, g = [], [], [], []
        n_skip = 0
        for gi, s in enumerate(tqdm(starts, desc=viol, leave=False)):
            clean = np.asarray(data[s:s + SEQ_LEN + 1], np.float32)
            bp = int(rng.integers(1, SEQ_LEN - 1))
            mt_all = [int(mon[min(s + k, len(mon) - 1)])
                      for k in range(SEQ_LEN + 1)]
            ht_all = [int(hor[min(s + k, len(hor) - 1)])
                      for k in range(SEQ_LEN + 1)]
            if built_open:
                cod = (precip_codec(a.level_set, denorm, mt_all, ht_all)
                       if viol == "drizzle_bias" else None)
                bad = make_open_violation(viol, clean, bp, data, mon, hor,
                                          s, rng, a.level_set, uvp, sev=sev,
                                          codec=cod)
            else:
                bad = make_violation(viol, clean, bp, data, mon, hor, s, rng,
                                     widx, sev=sev, level_set=a.level_set,
                                     uvp=uvp)
            if bad is None:
                n_skip += 1
                continue
            mt = [int(mon[min(s + k, len(mon) - 1)]) for k in range(SEQ_LEN)]
            ht = [int(hor[min(s + k, len(hor) - 1)]) for k in range(SEQ_LEN)]
            for w9, lab in ((clean, 0), (bad, 1)):
                w = np.ascontiguousarray(w9[:SEQ_LEN])
                wt = torch.from_numpy(w).unsqueeze(0).to(dev)
                wm_rows.append(wm_features(ex.run(wt, model, None)))
                cf_rows.append(closed_form_features(w, idx, denorm, mt, ht))
                y.append(lab); g.append(gi)

        if not y:
            print(f"  {viol:<20} SKIPPED -- no usable pairs "
                  f"({n_skip} of {len(starts)} returned None)", flush=True)
            continue
        if n_skip:
            print(f"  {viol:<20} note: {n_skip} of {len(starts)} pairs "
                  f"skipped", flush=True)
        y, g = np.array(y), np.array(g)
        tr, _ = split_mask(g, a.seed)
        acc_wm, wm_lo, wm_hi = fit_probe(
            stack_layers(wm_rows, a.stack_per_layer, a.seed, tr),
            y, g, a.seed, return_ci=True, n_boot=a.n_boot, ci=a.ci)
        acc_cf, cf_lo, cf_hi = fit_probe(
            np.stack(cf_rows), y, g, a.seed,
            return_ci=True, n_boot=a.n_boot, ci=a.ci)
        results[viol] = {"world_model": acc_wm, "closed_form": acc_cf,
                         "world_model_lo": wm_lo, "world_model_hi": wm_hi,
                         "closed_form_lo": cf_lo, "closed_form_hi": cf_hi,
                         "delta": acc_wm - acc_cf, "open": is_open,
                         "n_pairs": int(len(y) // 2), "skipped": n_skip}
        print(f"  {viol:<20} world model {acc_wm:.3f}   "
              f"closed form {acc_cf:.3f}   delta {acc_wm-acc_cf:+.3f}"
              f"{'   [OPEN]' if is_open else ''}", flush=True)
    ex.close()

    # ── report ───────────────────────────────────────────────────────────────
    print(f"\n{'='*78}\nWORLD MODEL vs CLOSED-FORM DIAGNOSTICS\n{'='*78}")
    print(f"  Same matched pairs, same split. The closed-form baseline is all")
    print(f"  physical diagnostics on every frame plus per-channel moments and")
    print(f"  their time differences -- deliberately strong.")
    for group, label in ((False, "CLOSED-FORM violations (an equation "
                                 "constrains these)"),
                         (True, "OPEN violations (no closed-form residual)")):
        rows = [(v, r) for v, r in results.items() if r["open"] == group]
        if not rows:
            continue
        print(f"\n  {label}")
        print(f"    {'violation':<22}{'world model':>13}{'closed form':>13}"
              f"{'delta':>9}")
        for v, r in rows:
            mark = "  <-- WM wins" if r["delta"] > 0.03 else ""
            print(f"    {v:<22}{r['world_model']:>13.3f}"
                  f"{r['closed_form']:>13.3f}{r['delta']:>+9.3f}{mark}")

    # The matched pair: same violation type, Q vs precip. Reported explicitly
    # because it is the controlled quantity comparison, not two unrelated tests.
    if "moisture_decouple" in results and "precip_decouple" in results:
        md, pd = results["moisture_decouple"], results["precip_decouple"]
        print(f"\n  MATCHED DECOUPLE PAIR (same violation, quantity differs):")
        print(f"    moisture_decouple  WM {md['world_model']:.3f}  "
              f"delta {md['delta']:+.3f}")
        print(f"    precip_decouple    WM {pd['world_model']:.3f}  "
              f"delta {pd['delta']:+.3f}")
        print(f"    WM(moisture) - WM(precip) = "
              f"{md['world_model'] - pd['world_model']:+.3f}  "
              f"(how much better the model represents moisture coupling than "
              f"precip coupling, violation held fixed)")

    opens = [r for r in results.values() if r["open"]]
    closed = [r for r in results.values() if not r["open"]]
    if opens and closed:
        print(f"\n  mean delta on closed-form violations: "
              f"{np.mean([r['delta'] for r in closed]):+.3f}")
        print(f"  mean delta on open violations:        "
              f"{np.mean([r['delta'] for r in opens]):+.3f}")
        print(f"\n  The world model earns its place only if the second number "
              f"is clearly\n  positive: it must see something the equations "
              f"do not.")

    with open(os.path.join(outdir, "head_to_head.json"), "w") as f:
        json.dump(results, f, indent=2)

    vs = list(results)
    x = np.arange(len(vs))

    def _err(lo_key, hi_key, val_key):
        lo = np.array([results[v][val_key] - results[v][lo_key] for v in vs])
        hi = np.array([results[v][hi_key] - results[v][val_key] for v in vs])
        return np.vstack([lo, hi])

    ebar = dict(ecolor="#222222", elinewidth=1.1, capsize=3, capthick=1.1)
    fig, ax = plt.subplots(figsize=(1.5 * len(vs) + 4, 4.8))
    ax.bar(x - 0.2, [results[v]["closed_form"] for v in vs], 0.4,
           yerr=_err("closed_form_lo", "closed_form_hi", "closed_form"),
           error_kw=ebar, label="Balance Equations", color="#1565C0")
    ax.bar(x + 0.2, [results[v]["world_model"] for v in vs], 0.4,
           yerr=_err("world_model_lo", "world_model_hi", "world_model"),
           error_kw=ebar, label="World Model", color="#C62828")
    ax.axhline(0.5, color="k", ls="--", lw=1.0)
    for i, v in enumerate(vs):
        if results[v]["open"]:
            ax.axvspan(i - 0.5, i + 0.5, color="#FFF9C4", zorder=0)
    labels = [v.replace("_", " ") for v in vs]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=18,
                       fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=18, fontweight="bold")
    ax.set_ylim(0.4, 1.02)
    ax.tick_params(axis="y", labelsize=12)
    for lab in ax.get_yticklabels():
        lab.set_fontweight("bold")
    ax.legend(prop={"weight": "bold", "size": 12})
    ax.grid(axis="y", color="#EEEEEE", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "Fig3.png"), dpi=140,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nsaved {outdir}/Fig3.png and head_to_head.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="wb2_precip_best.pt")
    p.add_argument("--level_set", default="full", choices=list(C.LEVEL_SETS))
    p.add_argument("--violations", nargs="+", default=DEFAULT_VIOLATIONS)
    p.add_argument("--decouple_channel", nargs="+", default=None,
                   help="extra donor-decouple CONTROLS by channel name "
                        "(e.g. Z500 T850) or 'zcol' for the geopotential "
                        "column; run as closed-form controls to confirm the "
                        "baseline catches balance-constrained decouples")
    p.add_argument("--n_pairs", type=int, default=1460)
    p.add_argument("--stack_per_layer", type=int, default=24)
    p.add_argument("--n_boot", type=int, default=1000,
                   help="bootstrap resamples for the held-out accuracy CI "
                        "(error bars on the bars)")
    p.add_argument("--ci", type=float, default=95.0,
                   help="confidence level for the error bars, in percent")
    p.add_argument("--displace_sweep", action="store_true",
                   help="instead of the violation table, sweep the moisture "
                        "and precip decouple over temporal displacement and "
                        "plot probe accuracy (disc) vs displacement")
    p.add_argument("--displacements", type=int, nargs="+", default=[1, 2, 4, 8],
                   help="displacement distances in 6h steps for "
                        "--displace_sweep (1=6h, 2=12h, 4=24h, 8=48h)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default=None)
    main(p.parse_args())