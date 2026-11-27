"""

Usage:
    python Fig5.py --ckpt wb2_precip_best.pt --level_set full_precip \
        --violations rotate_wind precip_persist precip_decouple growth_rate \
        --n_windows 1460 --n_boot 1000 --fdr
"""

import os, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import wb2_config as C
from wb2_config import (CACHE_DIR, SEQ_LEN, GRID_LAT, GRID_LON,
                        N_PL, N_PW, PATCH_LAT, PATCH_LON)
from diagnostics_wb2 import (
    load_model, infer_level_set, chan_index, make_violation,
    uv_pairs, wind_channels, load_test_year, DEFAULT_SEVERITY,
)
from Fig3 import make_open_violation, OPEN

TITLES = {"rotate_wind": "rotate wind (8°)",
          "precip_persist": "precip persist",
          "precip_decouple": "precip decouple",
          "growth_rate": "growth rate"}


def build_bad(viol, clean9, bp, data, mon, hor, s, rng, widx, uvp, level_set):
    """Return the corrupted 9-frame window, or None if it could not be built
    (event-conditional skip, missing donor, etc.)."""
    if viol == "noise":
        bad = clean9.copy()
        bad[bp:] += rng.normal(0, 0.1, bad[bp:].shape).astype(np.float32)
        return bad
    if viol == "rotate_wind":
        return make_violation("rotate_wind", clean9, bp, data, mon, hor, s, rng,
                              widx, sev=8.0, level_set=level_set, uvp=uvp)
    return make_open_violation(viol, clean9, bp, data, mon, hor, s, rng,
                               level_set, uvp,
                               sev=DEFAULT_SEVERITY.get(viol), persist_thr=0.5)


def rep_vec(model, win8, rep, dev):
    """Per-patch latent for one 8-frame window: (N_SPATIAL, D)."""
    wt = torch.from_numpy(np.ascontiguousarray(win8)).unsqueeze(0).to(dev)
    with torch.no_grad():
        out = model(wt, None)
    if rep == "z_t_phy":
        z, _ = model.split(out["z_t"])
    else:
        z = out[rep]
    return z.squeeze(0)                   


def patch_to_map(vec_n):
    """(N_SPATIAL,) per-patch -> (GRID_LAT, GRID_LON), each patch a 6x6 block.
    reshape order matches patchify (pl-major, pw-minor)."""
    m = vec_n.reshape(N_PL, N_PW)
    return np.repeat(np.repeat(m, PATCH_LAT, 0), PATCH_LON, 1)


def violation_footprint(model, viol, data, mon, hor, widx, uvp, level_set,
                        n_windows, seed, dev):
    """Return (mean_map, samples, used, skipped).

    samples is (used, N_SPATIAL) float32: the per-window, per-patch magnitude
    |z_t(violated) - z_t(clean)|, kept so the significance test can bootstrap
    over windows. mean_map is the window-mean on the full grid, for display.
    """
    rng = np.random.default_rng(seed)
    avail = data.shape[0] - SEQ_LEN - 2
    pool = rng.choice(avail, min(8 * n_windows, avail), replace=False)
    rows = []
    skipped = 0
    for s in pool:
        if len(rows) >= n_windows:
            break
        clean9 = np.asarray(data[s:s + SEQ_LEN + 1], np.float32)
        bp = int(rng.integers(1, SEQ_LEN - 1))
        bad9 = build_bad(viol, clean9, bp, data, mon, hor, int(s), rng,
                         widx, uvp, level_set)
        if bad9 is None or np.array_equal(bad9, clean9):
            skipped += 1
            continue
        zc = rep_vec(model, clean9[:SEQ_LEN], "z_t", dev)
        zb = rep_vec(model, bad9[:SEQ_LEN], "z_t", dev)
        rows.append((zb - zc).norm(dim=-1).cpu().numpy().astype(np.float32))
    if not rows:
        return None, None, 0, skipped
    samples = np.stack(rows)                       
    return patch_to_map(samples.mean(0)), samples, len(rows), skipped


def bootstrap_pvals(viol_samples, noise_samples, n_boot, seed):
    """One-sided per-patch p-value that the violation does NOT exceed noise.
    Two-sample bootstrap over windows; p = fraction of resamples with
    mean_viol - mean_noise <= 0. Small p => violation significantly exceeds
    baseline at that patch."""
    rng = np.random.default_rng(seed)
    nv, N = viol_samples.shape
    nn = noise_samples.shape[0]
    cnt = np.zeros(N, dtype=np.float64)
    for _ in range(n_boot):
        d = (viol_samples[rng.integers(0, nv, nv)].mean(0)
             - noise_samples[rng.integers(0, nn, nn)].mean(0))
        cnt += (d <= 0.0)
    return cnt / n_boot


def bh_reject(p, alpha):
    """Benjamini-Hochberg: boolean array, True where the patch is a rejection
    (significant) at FDR = alpha."""
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p)
    thresh = alpha * (np.arange(1, m + 1) / m)
    passed = p[order] <= thresh
    rej = np.zeros(m, dtype=bool)
    if passed.any():
        kmax = np.where(passed)[0].max()
        rej[order[:kmax + 1]] = True
    return rej


def patch_centers(lats, lons):
    """Lat/lon of each patch centre, meshed to (N_PL, N_PW)."""
    lat_c = np.array([lats[pl * PATCH_LAT:(pl + 1) * PATCH_LAT].mean()
                      for pl in range(N_PL)])
    lon_c = np.array([lons[pw * PATCH_LON:(pw + 1) * PATCH_LON].mean()
                      for pw in range(N_PW)])
    LonC, LatC = np.meshgrid(lon_c, lat_c)         
    return LatC, LonC


def main(a):
    outdir = a.outdir or "figures"
    os.makedirs(outdir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    a.level_set = infer_level_set(a.ckpt, a.level_set, dev)
    model, _ = load_model(a.ckpt, a.level_set, dev)
    data, mon, hor = load_test_year(a.level_set)
    widx, uvp = wind_channels(a.level_set), uv_pairs(a.level_set)
    lats, lons = C.lats(), C.lons()
    LatC, LonC = patch_centers(lats, lons)
    print(f"level_set {a.level_set}, {data.shape[0]} test windows, "
          f"grid {GRID_LAT}x{GRID_LON}", flush=True)

    proj = None
    try:
        import cartopy.crs as ccrs
        proj = ccrs.PlateCarree()
    except Exception:
        print("  (cartopy not available -- plotting maps without coastlines)",
              flush=True)

    noise_samples = None
    if not a.no_stipple:
        _, noise_samples, nu, nsk = violation_footprint(
            model, "noise", data, mon, hor, widx, uvp, a.level_set,
            a.n_windows, a.seed, dev)
        if noise_samples is None:
            print("  noise control produced nothing -- disabling stippling",
                  flush=True)
        else:
            print(f"  {'noise control':<16} averaged {nu} windows "
                  f"({nsk} skipped) -- significance threshold", flush=True)

    panel_viols = [v for v in a.violations if v != "noise"]
    maps, stipples = {}, {}
    for viol in panel_viols:
        if viol in ("precip_persist", "precip_decouple") and "PR6" not in \
                C.channel_names(a.level_set):
            print(f"  {viol}: needs a *_precip level set -- skipping", flush=True)
            continue
        fp, samp, used, skipped = violation_footprint(
            model, viol, data, mon, hor, widx, uvp, a.level_set,
            a.n_windows, a.seed, dev)
        if fp is None:
            print(f"  {viol}: no windows fired -- skipping", flush=True)
            continue
        maps[viol] = fp
        print(f"  {viol:<16} averaged {used} windows ({skipped} skipped)",
              flush=True)
        if noise_samples is not None:
            p = bootstrap_pvals(samp, noise_samples, a.n_boot, a.seed)
            sig = bh_reject(p, a.alpha) if a.fdr else (p < a.alpha)
            stipples[viol] = ~sig.reshape(N_PL, N_PW)      
            frac = 100.0 * stipples[viol].mean()
            print(f"    {'':16} {frac:.0f}% of patches NOT significant "
                  f"(stippled){' [BH-FDR]' if a.fdr else ''}", flush=True)

    if not maps:
        raise SystemExit("no footprints produced")

    n = len(maps)
    ncol = 2 if n > 1 else 1
    nrow = int(np.ceil(n / ncol))
    subplot_kw = {"projection": proj} if proj is not None else {}
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2 * ncol, 3.6 * nrow),
                             squeeze=False, subplot_kw=subplot_kw)
    for j, (viol, fp) in enumerate(maps.items()):
        ax = axes[j // ncol][j % ncol]
        vmax = np.percentile(fp, 99)          
        vmin = np.percentile(fp, 30)
        pm = ax.pcolormesh(lons, lats, fp, cmap="magma_r", vmin=vmin, vmax=vmax,
                           shading="auto",
                           **({"transform": proj} if proj is not None else {}))
        if viol in stipples:
            m2d = stipples[viol]
            if m2d.any():
                ax.scatter(LonC[m2d], LatC[m2d], s=a.stipple_size, c="black",
                           marker=".", linewidths=0, alpha=0.9, zorder=5,
                           **({"transform": proj} if proj is not None else {}))
        if proj is not None:
            ax.coastlines(linewidth=0.8, color="#222222")
            try:
                import cartopy.feature as cfeature
                ax.add_feature(cfeature.BORDERS, linewidth=0.5,
                               edgecolor="#333333")
            except Exception:
                pass
            ax.set_global()
        else:
            ax.set_xlabel("longitude", fontsize=8)
            ax.set_ylabel("latitude", fontsize=8)
        ax.set_title(TITLES.get(viol, viol), fontsize=11, fontweight="bold")
        cb = fig.colorbar(pm, ax=ax, fraction=0.025, pad=0.02)
        cb.set_label("mean |Δ z_t|", fontsize=7)
        cb.ax.tick_params(labelsize=6)
        ax.annotate(f"({chr(97 + j)})", xy=(0, 1), xycoords="axes fraction",
                    xytext=(-6, 10), textcoords="offset points",
                    fontsize=12, fontweight="bold", va="bottom", ha="right",
                    color="black", annotation_clip=False)
    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    stip_note = ("; stippling = not significantly above baseline sensitivity"
                 + (", BH-FDR" if a.fdr else "")
                 if stipples else "")
    fig.suptitle("Where the world model's latent representation changes under "
                 "each violation\n(mean |z_t(violated) − z_t(clean)| per "
                 "patch; per-panel colour scale" + stip_note + ")",
                 fontsize=12, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    out = os.path.join(outdir, "Fig5.png")
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="wb2_precip_best.pt")
    p.add_argument("--level_set", default="full_precip", choices=list(C.LEVEL_SETS))
    p.add_argument("--violations", nargs="+",
                   default=["rotate_wind", "precip_persist",
                            "precip_decouple", "growth_rate"])
    p.add_argument("--n_windows", type=int, default=1460,
                   help="windows averaged per violation (event-conditional "
                        "ones draw from a larger pool to reach this count)")
    p.add_argument("--n_boot", type=int, default=1000,
                   help="bootstrap resamples for the per-patch significance test")
    p.add_argument("--alpha", type=float, default=0.05,
                   help="significance level; patches with p >= alpha are stippled")
    p.add_argument("--fdr", action="store_true",
                   help="Benjamini-Hochberg FDR correction across patches "
                        "(recommended for the paper figure)")
    p.add_argument("--no_stipple", action="store_true",
                   help="skip the noise control and significance stippling")
    p.add_argument("--stipple_size", type=float, default=12.0,
                   help="marker size for stipple dots")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dpi", type=int, default=450)
    p.add_argument("--outdir", default=None)
    main(p.parse_args())