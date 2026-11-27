import os, json, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from tqdm import tqdm

import wb2_config as C
from wb2_config import CACHE_DIR, SEQ_LEN
from diagnostics_wb2 import (
    load_model, infer_level_set, Denormaliser, chan_index, Extractor,
    make_violation, uv_pairs, wind_channels, split_mask, load_test_year,
    DEFAULT_SEVERITY,
)
from Fig3 import (
    make_open_violation, closed_form_features, OPEN, moisture_channels,
    precip_codec,
)

PANELS = [
    ("rotate_wind",       "rotate wind (8\u00b0)"),
    ("precip_persist",   "precip persist"),
    ("precip_decouple",  "precip decouple"),
    ("growth_rate",      "growth rate"),
]
NICE = {"raw_input": "raw", "patch_embed": "embed",
        "spatial_L1": "sp1", "spatial_L2": "sp2",
        "temporal_L1": "tp1", "temporal_L2": "tp2", "temporal_L3": "tp3",
        "z_t": "$z_t$", "z_t_phy": "$z_t^{phy}$", "z_t_res": "$z_t^{res}$",
        "z_hat_{t+1}": "$\\hat{z_{t+1}}$", "ALL_LAYERS": "all"}
GROUPS = [("input",    ["raw_input", "patch_embed"]),
          ("spatial",  ["spatial_L1", "spatial_L2"]),
          ("temporal", ["temporal_L1", "temporal_L2", "temporal_L3"]),
          ("latent",   ["z_t", "z_t_phy", "z_t_res", "z_hat_{t+1}"])]
ORDER = ["raw_input", "patch_embed", "spatial_L1", "spatial_L2",
         "temporal_L1", "temporal_L2", "temporal_L3",
         "z_t", "z_t_phy", "z_t_res", "z_hat_{t+1}", "ALL_LAYERS"]


def raw_patch_means(win, n_ch):
    """(T, N_patches, C) means of the raw window, no model involved."""
    from phys_jepa_wb2 import patchify
    t = torch.from_numpy(np.ascontiguousarray(win))
    p = patchify(t, n_ch)
    return p.view(p.shape[0], p.shape[1], n_ch, -1).mean(-1).reshape(-1).numpy()


def probe_acc(X, y, g, seed=0, n_comp=128, n_boot=1000):
    tr, te = split_mask(g, seed)
    k = int(min(n_comp, X.shape[1], int(tr.sum()) - 1))
    pipe = make_pipeline(StandardScaler(),
                         PCA(n_components=k, random_state=seed),
                         LogisticRegression(max_iter=3000))
    pipe.fit(X[tr], y[tr])
    corr = (pipe.predict(X[te]) == y[te]).astype(float)
    rng = np.random.default_rng(seed)
    tg = g[te]; ug = np.unique(tg)
    bs = []
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), True)
        bs.append(corr[np.concatenate([np.where(tg == q)[0]
                                       for q in pick])].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(corr.mean()), float(lo), float(hi)


def stacked(rows, keys, k, seed, tr):
    blocks = []
    for key in keys:
        X = np.stack([r[key] for r in rows]).astype(np.float64)
        kk = int(min(k, X.shape[1], int(tr.sum()) - 1))
        pre = make_pipeline(StandardScaler(),
                            PCA(n_components=kk, random_state=seed))
        pre.fit(X[tr])
        blocks.append(pre.transform(X))
    return np.concatenate(blocks, axis=1)


def collect(viol, model, ex, data, mon, hor, idx, denorm, a, dev,
            widx, uvp, rng):
    """Layer features, closed-form features and labels for one violation."""
    is_open = viol in OPEN
    sev = DEFAULT_SEVERITY.get(viol)
    avail = data.shape[0] - 2 * SEQ_LEN - 4
    starts = rng.choice(avail, min(a.n_pairs, avail), replace=False)
    lay, cf, y, g = [], [], [], []
    for gi, s in enumerate(tqdm(starts, desc=viol, leave=False)):
        clean = np.asarray(data[s:s + SEQ_LEN + 1], np.float32)
        bp = int(rng.integers(1, SEQ_LEN - 1))
        if is_open:
            mt = [int(mon[min(s + k, len(mon) - 1)])
                  for k in range(SEQ_LEN + 1)]
            ht = [int(hor[min(s + k, len(hor) - 1)])
                  for k in range(SEQ_LEN + 1)]
            cod = (precip_codec(a.level_set, denorm, mt, ht)
                   if viol == "drizzle_bias" else None)
            bad = make_open_violation(viol, clean, bp, data, mon, hor, s,
                                      rng, a.level_set, uvp, codec=cod)
        elif viol == "clean_vs_clean":
            bad = make_violation("clean_vs_clean", clean, bp, data, mon, hor,
                                 s, rng, widx, sev=None,
                                 level_set=a.level_set, uvp=uvp)
        else:
            bad = make_violation(viol, clean, bp, data, mon, hor, s, rng,
                                 widx, sev=sev, level_set=a.level_set,
                                 uvp=uvp)
        if bad is None:
            continue
        mt = [int(mon[min(s + k, len(mon) - 1)]) for k in range(SEQ_LEN)]
        ht = [int(hor[min(s + k, len(hor) - 1)]) for k in range(SEQ_LEN)]
        for w9, lab in ((clean, 0), (bad, 1)):
            w = np.ascontiguousarray(w9[:SEQ_LEN])
            wt = torch.from_numpy(w).unsqueeze(0).to(dev)
            f = ex.run(wt, model, None)
            row = {k: v for k, v in f.items()
                   if k not in ("pred_error", "latent_dist")}
            row["raw_input"] = raw_patch_means(w, C.n_channels(a.level_set))
            lay.append(row)
            cf.append(closed_form_features(w, idx, denorm, mt, ht))
            y.append(lab); g.append(gi)
    return lay, np.stack(cf), np.array(y), np.array(g)


def main(a):
    outdir = a.outdir or "figures"
    os.makedirs(outdir, exist_ok=True)


    jp = os.path.join(outdir, "emergence.json")
    if a.draw_only:
        if not os.path.exists(jp):
            print(f"{jp} not found -- run once without --draw_only first")
            return
        with open(jp) as f:
            res = json.load(f)
        for v, r in res.items():
            r["curve"] = {k: tuple(x) for k, x in r["curve"].items()}
            r["closed_form"] = tuple(r["closed_form"])
        print(f"redrawing from {jp}")
        draw(res, outdir, a)
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    a.level_set = infer_level_set(a.ckpt, a.level_set, dev)
    model, _ = load_model(a.ckpt, a.level_set, dev)
    idx = chan_index(a.level_set)
    denorm = Denormaliser(f"{CACHE_DIR}/climatology_{a.level_set}.npz")
    data, mon, hor = load_test_year(a.level_set)
    widx, uvp = wind_channels(a.level_set), uv_pairs(a.level_set)
    ex = Extractor(model)

    res = {}
    for viol in [p[0] for p in PANELS] + ["clean_vs_clean"]:
        rng = np.random.default_rng(a.seed)
        lay, cf, y, g = collect(viol, model, ex, data, mon, hor, idx, denorm,
                                a, dev, widx, uvp, rng)
        if len(y) == 0:
            print(f"  {viol}: no pairs"); continue
        tr, _ = split_mask(g, a.seed)
        keys = [k for k in lay[0] if k != "raw_input"]
        curve = {}
        for name in ORDER:
            if name == "ALL_LAYERS":
                X = stacked(lay, keys, a.stack_per_layer, a.seed, tr)
            elif name in lay[0]:
                X = np.stack([r[name] for r in lay]).astype(np.float64)
            else:
                continue
            curve[name] = probe_acc(X, y, g, a.seed)
        cf_acc = probe_acc(cf, y, g, a.seed)
        res[viol] = {"curve": curve, "closed_form": cf_acc,
                     "n_pairs": int(len(y) // 2)}
        best = max(v[0] for v in curve.values())
        print(f"  {viol:<20} best layer {best:.3f}   "
              f"balance equations {cf_acc[0]:.3f}   "
              f"({int(len(y)//2)} pairs)", flush=True)
    ex.close()

    with open(jp, "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved {jp} -- rerun with --draw_only to restyle without "
          f"recomputing")
    draw(res, outdir, a)


def draw(res, outdir, a):
    ctrl = res.get("clean_vs_clean", {}).get("curve", {})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.4), sharey=True)
    WM, CF, CTRL = "#C1272D", "#1B5E9B", "#9E9E9E"

    for i, (ax, (viol, title)) in enumerate(zip(axes.ravel(), PANELS)):
        if viol not in res:
            ax.axis("off"); continue
        cur = res[viol]["curve"]
        names = [n for n in ORDER if n in cur]
        x = np.arange(len(names))
        val = np.array([cur[n][0] for n in names])
        lo = np.array([cur[n][1] for n in names])
        hi = np.array([cur[n][2] for n in names])

        if ctrl:
            cl = np.array([ctrl.get(n, (0.5,))[0] for n in names])
            ax.fill_between(x, 0.40, cl, color=CTRL, alpha=0.22, zorder=0,
                            lw=0)

        ax.fill_between(x, lo, hi, color=WM, alpha=0.20, lw=0, zorder=2)
        ax.plot(x, val, color=WM, lw=2.4, marker="o", ms=6, zorder=3,
                markeredgecolor="white", markeredgewidth=1.0)

        cf = res[viol]["closed_form"][0]
        ax.axhline(cf, color=CF, lw=2.4, ls=(0, (6, 3)), zorder=4)
        ax.annotate(f"balance equations  {cf:.2f}",
                    xy=(len(names) - 1, cf), xytext=(-6, 7 if cf < 0.9 else -16),
                    textcoords="offset points", ha="right", color=CF,
                    fontsize=10, fontweight="600")

        ax.axhline(0.5, color="#333333", lw=0.9, ls=":", zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([NICE.get(n, n) for n in names], fontsize=9)
        ax.set_ylim(0.40, 1.04)
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(axis="y", color="#EEEEEE", lw=0.7, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

        ax.set_title(title, fontsize=12, fontweight="600", loc="left", pad=10)
        ax.annotate(f"({chr(97 + i)})", xy=(0, 1), xycoords="axes fraction",
                    xytext=(-34, 12), textcoords="offset points", fontsize=13,
                    fontweight="bold", va="bottom", ha="right",
                    annotation_clip=False)

        for lab, members in GROUPS:
            pos = [names.index(m) for m in members if m in names]
            if len(pos) < 2:
                continue
            i0, i1 = min(pos), max(pos)
            ax.annotate("", xy=(i0 - 0.35, -0.105), xytext=(i1 + 0.35, -0.105),
                        xycoords=("data", "axes fraction"),
                        textcoords=("data", "axes fraction"),
                        arrowprops=dict(arrowstyle="-", color="#BBBBBB",
                                        lw=1.1))
            ax.text((i0 + i1) / 2, -0.15, lab,
                    transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=8.5, color="#777777")

    for ax in axes[:, 0]:
        ax.set_ylabel("linear probe accuracy", fontsize=11)

    handles = [
        Line2D([], [], color=WM, lw=2.4, marker="o", ms=6,
               label="world model, probed layer by layer"),
        Line2D([], [], color=CF, lw=2.4, ls=(0, (6, 3)),
               label="balance equations"),
        Line2D([], [], color=CTRL, lw=8, alpha=0.35,
               label="false-positive floor (two real ERA5 windows)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=10.5, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("Where physical knowledge emerges across the world "
                 "model's layers",
                 fontsize=15, fontweight="600", y=1.0)
    fig.text(0.5, 0.972,
             "Layerwise linear-probe accuracy for four physical-consistency "
             "tests, against the balance-equation baseline.",
             ha="center", fontsize=10.5, color="#555555")
    fig.tight_layout(rect=[0, 0.05, 1, 0.955], h_pad=4.5, w_pad=2.5)
    p = os.path.join(outdir, "Fig4.png")
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(p.replace(".png"), bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"\nsaved {p}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="wb2_precip_best.pt")
    p.add_argument("--level_set", default="full_precip", choices=list(C.LEVEL_SETS))
    p.add_argument("--n_pairs", type=int, default=400)
    p.add_argument("--stack_per_layer", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--draw_only", action="store_true",
                   help="redraw from figures/emergence.json, no recomputation")
    p.add_argument("--outdir", default=None)
    main(p.parse_args())