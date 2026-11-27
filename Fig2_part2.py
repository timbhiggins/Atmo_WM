"""

Usage:
    python Fig2_part2.py --json crossmodel_wb2/crossmodel.json
"""

import os, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_DIAGS = [
    ("ageo_frac",         "Ageostrophic Fraction"),
    ("div_vort_500",      "Div/Vort Ratio, 500 hPa"),
    ("div_vort_850",      "Div/Vort Ratio, 850 hPa"),
    ("thermal_wind_corr", "Thermal Wind Correlation"),
    ("baroclinic_corr",   "Baroclinic Correlation"),
    ("geo_corr_v",        "Geostrophic Corr (v)"),
]

DISPLAY = {"hres": "HRES",
           "graphcast_hres_init": "Graphcast",
           "graphcast_hres_init_v2": "Graphcast",
           "pangu_hres_init": "Pangu"}
MODEL_COLORS = ["red", "blue", "green", "purple", "black"]


def _is_model(name, entry):
    if name == "era5" or not isinstance(entry, dict) or "skipped" in entry:
        return False
    return any(k.lstrip("-").isdigit() for k in entry)


def _leads(entry):
    return sorted(int(k) for k in entry if k.lstrip("-").isdigit())


def _boot_ci(samples, n_boot=1000, seed=0, lo_q=2.5, hi_q=97.5):
    """Bootstrap CI on the MEAN of per-window diagnostic values. Resamples the
    windows with replacement n_boot times and returns the lo/hi percentiles of
    the resampled means. NaNs (e.g. masked correlations) are dropped first."""
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, s.size, size=(n_boot, s.size))
    means = s[idx].mean(axis=1)
    return float(np.percentile(means, lo_q)), float(np.percentile(means, hi_q))


def main(a):
    with open(a.json) as f:
        results = json.load(f)
    outdir = a.outdir or os.path.dirname(os.path.abspath(a.json)) or "."
    os.makedirs(outdir, exist_ok=True)

    models = [n for n, e in results.items() if _is_model(n, e)]
    if a.models:
        want = list(a.models)
        missing = [m for m in want if m not in models]
        if missing:
            print(f"  note: requested models not in JSON, skipped: {missing}")
        models = [m for m in want if m in models]
    if not models:
        raise SystemExit("no plottable model entries found in the JSON")
    color = {m: MODEL_COLORS[i % len(MODEL_COLORS)] for i, m in enumerate(models)}

    era5 = results.get("era5", {}).get("reference", {}).get("consistency", {})

    diags = ([(d, d) for d in a.diagnostics] if a.diagnostics else DEFAULT_DIAGS)
    probe_model = results[models[0]]
    probe_lead = str(_leads(probe_model)[0])
    have = set(probe_model[probe_lead].get("consistency", {}))
    diags = [(k, lab) for k, lab in diags if k in have]
    if not diags:
        raise SystemExit(f"none of the requested diagnostics are in the JSON; "
                         f"available: {sorted(have)}")

    ncol = min(3, len(diags))
    nrow = int(np.ceil(len(diags) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.9 * nrow),
                             squeeze=False)

    lo_q, hi_q = (100 - a.ci) / 2.0, 100 - (100 - a.ci) / 2.0
    for j, (key, lab) in enumerate(diags):
        ax = axes[j // ncol][j % ncol]
        allv = []
        for m in models:
            e = results[m]
            xs = [l for l in _leads(e)
                  if key in e[str(l)].get("consistency", {})]
            ys = [e[str(l)]["consistency"][key] for l in xs]
            if not xs:
                continue
            xd = [x / 24.0 for x in xs]
            los, his = [], []
            for l in xs:
                samp = (e[str(l)].get("consistency_samples") or {}).get(key)
                lo, hi = (_boot_ci(samp, a.n_boot, a.seed, lo_q, hi_q)
                          if samp else (np.nan, np.nan))
                los.append(lo); his.append(hi)
            if np.isfinite(los).any():
                ax.fill_between(xd, los, his, color=color[m], alpha=0.18, lw=0)
                allv += [v for v in los + his if np.isfinite(v)]
            ax.plot(xd, ys, lw=2.0, color=color[m], label=DISPLAY.get(m, m))
            allv += ys
        if key in era5:
            ev = era5[key]
            ax.axhline(ev, color="k", ls="--", lw=1.5, label="ERA5")
            esamp = ((results.get("era5", {}).get("reference", {})
                      .get("consistency_samples") or {}).get(key))
            if esamp:
                elo, ehi = _boot_ci(esamp, a.n_boot, a.seed, lo_q, hi_q)
                if np.isfinite(elo):
                    ax.axhspan(elo, ehi, color="k", alpha=0.08, lw=0)
                    allv += [elo, ehi]
            if allv:
                half = max(ev - min(allv), max(allv) - ev)
                half = half * 1.15 + 1e-9
                ax.set_ylim(ev - half, ev + half)
        ax.set_xlabel("Lead Time (Days)", fontsize=14, fontweight="bold")
        ax.set_ylabel(lab, fontsize=14, fontweight="bold")
        ax.tick_params(labelsize=9)
        ax.grid(color="#EEEEEE", lw=0.6)
        ax.annotate(f"({chr(97 + j)})", xy=(0, 1), xycoords="axes fraction",
                    xytext=(-34, 12), textcoords="offset points", fontsize=13,
                    fontweight="bold", va="bottom", ha="right",
                    annotation_clip=False)
        if j == 0:
            ax.legend(fontsize=9)
    for j in range(len(diags), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    fig.suptitle("Physical Self-Consistency of Forecast Fields vs Lead Time\n"
                 "(model-free balance diagnostics; dashed = ERA5)",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    out = os.path.join("figures/", "Fig2.png")
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out}")
    print(f"  models: {', '.join(DISPLAY.get(m, m) for m in models)}")
    print(f"  leads (days): {[l/24.0 for l in _leads(results[models[0]])]}")
    print(f"  diagnostics: {', '.join(k for k, _ in diags)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--json", default="crossmodel_wb2/crossmodel.json",
                   help="path to the crossmodel.json written by crossmodel_wb2")
    p.add_argument("--diagnostics", nargs="+", default=None,
                   help="override which consistency keys to plot")
    p.add_argument("--models", nargs="+",
                   default=["hres", "graphcast_hres_init"],
                   help="which model keys from the JSON to plot, in order; "
                        "ERA5 is always the reference line")
    p.add_argument("--dpi", type=int, default=450)
    p.add_argument("--n_boot", type=int, default=1000,
                   help="bootstrap resamples for the CI band (needs "
                        "consistency_samples in the JSON)")
    p.add_argument("--ci", type=float, default=95.0,
                   help="confidence level for the band, in percent")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default=None)
    main(p.parse_args())