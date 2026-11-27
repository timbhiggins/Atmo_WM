"""
The null floor is PER MODEL; each model gets its own faint band, and a curve
counts as detection only where it clears ITS OWN band.
"""

import os, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

LINESTYLES = ["-", "--", "-.", ":", (0, (1, 1)), (0, (3, 1, 1, 1))]
MODEL_COLORS = ["red", "blue", "green", "purple", "black"]
DISPLAY = {"graphcast_hres_init": "graphcast",
           "graphcast_hres_init_v2": "graphcast",
           "pangu_hres_init": "pangu"}


def _vstyle(v):
    return "-" if v.startswith("moisture") else "--"


def _vlabel(v):
    return "moisture" if v.startswith("moisture") else "precip"


def _is_model(name, entry):
    if name in ("era5", "meta") or not isinstance(entry, dict) or "skipped" in entry:
        return False
    return any(k.lstrip("-").isdigit() for k in entry)


def _leads(entry):
    return sorted(int(k) for k in entry if k.lstrip("-").isdigit())


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)


def _series(entry, violation, metric):
    """xs (days), ys (metric), nu (per-model OOD floor; violation-independent)."""
    xs, ys, nu = [], [], []
    for l in _leads(entry):
        cell = entry[str(l)]
        if metric == "flag":
            d = cell.get("flag_rate_debiased")
            if not d or violation not in d:
                continue
            nk = [k for k in d if k.startswith("__null")]
            xs.append(l / 24.0); ys.append(100 * d[violation])
            nu.append(100 * max((d[k] for k in nk), default=np.nan))
        else:
            d = cell.get("paired")
            if not d or violation not in d:
                continue
            nk = [k for k in d if k.startswith("__null")]
            xs.append(l / 24.0); ys.append(d[violation]["effect"])
            nu.append(max((abs(d[k]["effect"]) for k in nk), default=np.nan))
    return xs, ys, nu


def main(a):
    multi = bool(a.violations)
    viols = a.violations if multi else [a.violation]
    if not viols or viols == [None]:
        raise SystemExit("give --violation (single) or --violations (multiple)")

    runs = []
    for path in a.json:
        with open(path) as f:
            res = json.load(f)
        meta = res.get("meta", {})
        disc_all = meta.get("disc", {}) or {}
        runs.append({"res": res, "panel": meta.get(a.panel_by),
                     "line": (meta.get(a.line_by) if a.line_by else None),
                     "disc": disc_all.get(viols[0], np.nan),
                     "disc_all": disc_all,
                     "fpr": float(meta.get("fpr", a.fpr))})
    panel_vals = sorted({r["panel"] for r in runs}, key=lambda x: (x is None, x))
    line_vals = sorted({r["line"] for r in runs}, key=lambda x: (x is None, x))
    ls = {lv: LINESTYLES[i % len(LINESTYLES)] for i, lv in enumerate(line_vals)}

    # optional standalone extra panel (e.g. growth_rate), from its own json
    growth_res = None
    if a.growth_json:
        with open(a.growth_json) as f:
            growth_res = json.load(f)

    models = []
    for r in runs:
        for m in r["res"]:
            if _is_model(m, r["res"][m]) and m not in models:
                models.append(m)
    if growth_res is not None:
        for m in growth_res:
            if _is_model(m, growth_res[m]) and m not in models:
                models.append(m)
    color = {m: MODEL_COLORS[i % len(MODEL_COLORS)] for i, m in enumerate(models)}
    outdir = a.outdir or os.path.dirname(os.path.abspath(a.json[0])) or "."
    paired = a.metric == "paired"

    has_growth = growth_res is not None
    n = len(panel_vals)
    ncol = min(3, max(n, 1))
    base_rows = int(np.ceil(n / ncol))
    nrow = base_rows + (1 if has_growth else 0)
    growth_idx = (nrow - 1) * ncol + ncol // 2 if has_growth else None
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 4.2 * nrow),
                             squeeze=False)

    def band(ax, m, xs, nu):
        if paired:
            ax.fill_between(xs, [-x for x in nu], nu, color=color[m],
                            alpha=0.12, lw=0)
        else:
            ax.fill_between(xs, 0, nu, color=color[m], alpha=0.12, lw=0)

    def finish_panel(ax, grid_idx, title, acc, fpr):
        if paired:
            ax.axhline(0, color="k", lw=1.0, ls=":")
            ax.set_ylabel("Violation Signal (σ)", fontsize=14,
                          fontweight="bold")
        else:
            ax.axhline(fpr, color="k", lw=1.0, ls=":")
            ax.set_ylabel("% of Flagged Windows", fontsize=9, fontweight="bold")
            ax.set_ylim(-2, 100); ax.set_yticks(range(0, 101, 20))
        ax.set_xlabel("Lead Time (Days)", fontsize=14, fontweight="bold")
        ax.set_title(title, fontsize=10)
        ax.text(0.98, 0.97, f"World Model Accuracy\n{acc}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7,
                color="#333333")
        ax.annotate(f"({chr(97 + grid_idx)})", xy=(0, 1),
                    xycoords="axes fraction", xytext=(-6, 10),
                    textcoords="offset points", fontsize=12, fontweight="bold",
                    va="bottom", ha="right", color="black",
                    annotation_clip=False)
        ax.grid(color="#EEEEEE", lw=0.6)

    for j, pv in enumerate(panel_vals):
        ax = axes[j // ncol][j % ncol]
        prs = sorted([r for r in runs if r["panel"] == pv],
                     key=lambda r: (r["line"] is None, r["line"]))
        fpr = prs[0]["fpr"]

        if multi:
            r = prs[0]; res = r["res"]
            for m in [mm for mm in models if _is_model(mm, res.get(mm, {}))]:
                xs, _, nu = _series(res[m], viols[0], a.metric)  # nu viol-independent
                if xs:
                    band(ax, m, xs, nu)
                for v in viols:
                    xv, yv, _ = _series(res[m], v, a.metric)
                    if xv:
                        ax.plot(xv, yv, color=color[m], ls=_vstyle(v), lw=1.7)
            acc = "  ".join(f"{_vlabel(v)} {r['disc_all'].get(v, np.nan):.2f}"
                            for v in viols)
        else:
            disc_by_line = {}
            for ri, r in enumerate(prs):
                res = r["res"]; disc_by_line[r["line"]] = r["disc"]
                for m in [mm for mm in models if _is_model(mm, res.get(mm, {}))]:
                    xs, ys, nu = _series(res[m], a.violation, a.metric)
                    if not xs:
                        continue
                    if ri == 0:
                        band(ax, m, xs, nu)
                    ax.plot(xs, ys, color=color[m], ls=ls[r["line"]], lw=1.7)
            acc = ("  ".join(f"{_fmt(lv)}: {disc_by_line.get(lv, np.nan):.2f}"
                             for lv in line_vals if lv in disc_by_line)
                   if a.line_by else f"{prs[0]['disc']:.2f}")

        finish_panel(ax, j, f"{a.panel_by} = {_fmt(pv)}", acc, fpr)

    if has_growth:
        ax = axes[growth_idx // ncol][growth_idx % ncol]
        gmeta = growth_res.get("meta", {})
        gfpr = float(gmeta.get("fpr", a.fpr))
        for m in [mm for mm in models if _is_model(mm, growth_res.get(mm, {}))]:
            xs, ys, nu = _series(growth_res[m], a.growth_violation, a.metric)
            if xs:
                band(ax, m, xs, nu)
                ax.plot(xs, ys, color=color[m], ls="-", lw=1.7)
        gdisc = (gmeta.get("disc", {}) or {}).get(a.growth_violation, np.nan)
        finish_panel(ax, growth_idx, a.growth_violation, f"{gdisc:.2f}", gfpr)

    used = set(range(n)) | ({growth_idx} if has_growth else set())
    for k in range(nrow * ncol):
        if k not in used:
            axes[k // ncol][k % ncol].axis("off")

    handles = [Line2D([0], [0], color=color[m], lw=2, label=DISPLAY.get(m, m))
               for m in models]
    if multi and len(viols) > 1:
        handles += [Line2D([0], [0], color="#444444", lw=2, ls=_vstyle(v),
                           label=_vlabel(v)) for v in viols]
    elif a.line_by and len(line_vals) > 1:
        handles += [Line2D([0], [0], color="#444444", lw=2, ls=ls[lv],
                           label=f"{a.line_by} {_fmt(lv)}") for lv in line_vals]
    handles += [plt.Rectangle((0, 0), 1, 1, color="#888888", alpha=0.2,
                              label="OOD floor (per model)")]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6),
               fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=2.2, w_pad=1.4)
    tag = "_".join(viols) if multi else a.violation
    if has_growth:
        tag += f"_{a.growth_violation}"
    out = os.path.join(outdir, f"sweep_{tag}_{a.metric}.png")
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out}  (metric={a.metric})")
    print(f"  panels ({a.panel_by}): {[_fmt(v) for v in panel_vals]}")
    print(f"  violations: {', '.join(viols)}"
          + (f"  + {a.growth_violation} (extra panel)" if has_growth else ""))
    print(f"  models: {', '.join(DISPLAY.get(m, m) for m in models)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--json", nargs="+", required=True)
    p.add_argument("--violation", default=None,
                   help="single violation (with optional --line_by grouping)")
    p.add_argument("--violations", nargs="+", default=None,
                   help="multiple violations, one linestyle each "
                        "(moisture solid, precip dashed); overrides --violation")
    p.add_argument("--panel_by", required=True)
    p.add_argument("--line_by", default=None)
    p.add_argument("--growth_json", default=None,
                   help="optional crossmodel.json for a single standalone "
                        "violation, placed centered in a new bottom row (e)")
    p.add_argument("--growth_violation", default="growth_rate",
                   help="violation name to read from --growth_json")
    p.add_argument("--metric", default="flag", choices=["flag", "paired"],
                   help="paired = primary (null-subtracted effect size); "
                        "flag = companion (% windows flagged)")
    p.add_argument("--fpr", type=float, default=5.0)
    p.add_argument("--dpi", type=int, default=450)
    p.add_argument("--outdir", default=None)
    main(p.parse_args())