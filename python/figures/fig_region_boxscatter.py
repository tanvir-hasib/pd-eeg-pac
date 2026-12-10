r"""Recreates the BSPC boxplot / scatter figure from reproducible values.

Reads results/F4/region_values_F4.csv (written by matlab/export_region_values.m)
and draws a 2 x 3 figure for delta-beta (top) and beta-gamma (bottom):
  (a, d) boxplots of whole-grid PAC (z-scored MVL) for HC, PD OFF and PD ON
  (b, e) PD ON vs PD OFF, region-based box chosen where OFF > ON (published approach)
  (c, f) PD ON vs PD OFF, box chosen in one half and measured in the other (cross-validated)
Points below the dashed identity line are patients whose PAC decreased with medication.

Usage (the repository root is found from the script's location, or pass it):
    python python/figures/fig_region_boxscatter.py [REPO_ROOT]
Output: figures/thesis/fig_ch4_region_boxscatter.pdf and .png
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if len(sys.argv) > 1:
    REPO = sys.argv[1]

CSV = os.path.join(REPO, "results", "F4", "region_values_F4.csv")
OUT = os.path.join(REPO, "figures", "thesis")
os.makedirs(OUT, exist_ok=True)

COL = {"HC": "#8C8C8C", "OFF": "#D55E00", "ON": "#0072B2"}
LAB = {"HC": "HC", "OFF": "PD OFF", "ON": "PD ON"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})


def ptxt(p):
    return "p < .001" if p < 0.001 else f"p = {p:.3f}".replace("0.", ".")


def paired(df, pair, rule):
    d = df[(df.pair == pair) & (df.rule == rule) & df.cond.isin(["OFF", "ON"])]
    w = d.pivot_table(index="subject", columns="cond", values="value")
    w = w.dropna()
    return w["OFF"].values, w["ON"].values


def boxpanel(ax, df, pair):
    d = df[(df.pair == pair) & (df.rule == "A")]
    data = [d.loc[d.cond == c, "value"].values for c in ["HC", "OFF", "ON"]]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.0),
                    whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7),
                    boxprops=dict(lw=0.7))
    rng = np.random.default_rng(1)
    for i, (c, v) in enumerate(zip(["HC", "OFF", "ON"], data), start=1):
        bp["boxes"][i - 1].set_facecolor(COL[c]); bp["boxes"][i - 1].set_alpha(0.35)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=9, color=COL[c],
                   edgecolor="white", lw=0.3, zorder=3)
    ax.set_xticks([1, 2, 3], [LAB[c] for c in ["HC", "OFF", "ON"]])
    ax.set_ylabel(r"PAC, whole grid (MVL$_z$)")
    off, on = paired(df, pair, "A")
    p_med = stats.wilcoxon(off, on).pvalue
    p_grp = stats.mannwhitneyu(data[1], data[0]).pvalue
    ax.set_xlabel(f"OFF vs ON {ptxt(p_med)};  OFF vs HC {ptxt(p_grp)}", fontsize=6.5)


def scatterpanel(ax, df, pair, rule, title):
    off, on = paired(df, pair, rule)
    lo = min(off.min(), on.min()); hi = max(off.max(), on.max())
    pad = 0.08 * (hi - lo); lo -= pad; hi += pad
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.7, color="0.4", zorder=1)
    ax.scatter(off, on, s=14, color="black", zorder=3)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel(r"PD OFF (MVL$_z$)"); ax.set_ylabel(r"PD ON (MVL$_z$)")
    n_dec = int(np.sum(off > on)); p = stats.wilcoxon(off, on).pvalue
    if title:
        ax.set_title(title, fontsize=7.5)
    ax.text(0.04, 0.96, f"decreased in {n_dec}/{len(off)}\n{ptxt(p)}",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.5)


def main():
    if not os.path.isfile(CSV):
        sys.exit(f"Not found: {CSV}\nRun matlab/export_region_values.m first.")
    df = pd.read_csv(CSV)
    df["cond"] = df["cond"].str.upper()
    fig, axs = plt.subplots(2, 3, figsize=(6.3, 4.9), constrained_layout=True)
    names = {"deltabeta": "Delta–beta", "betagamma": "Beta–gamma"}
    letters = iter("abcdef")
    for r, pair in enumerate(["deltabeta", "betagamma"]):
        top = r == 0
        boxpanel(axs[r, 0], df, pair)
        axs[r, 0].set_ylabel(f"{names[pair]}\nPAC, whole grid (MVL$_z$)")
        if top:
            axs[r, 0].set_title("Groups (whole grid)", fontsize=7.5)
        scatterpanel(axs[r, 1], df, pair, "B",
                     "Region chosen where OFF > ON\n(published approach)" if top else "")
        scatterpanel(axs[r, 2], df, pair, "C",
                     "Region chosen in one half,\nmeasured in the other" if top else "")
        for c in range(3):
            axs[r, c].text(-0.2, 1.02, next(letters), transform=axs[r, c].transAxes,
                           fontsize=9, fontweight="bold", va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_ch4_region_boxscatter.{ext}"))
    plt.close(fig)
    print("Written:", os.path.join(OUT, "fig_ch4_region_boxscatter.pdf/.png"))


if __name__ == "__main__":
    main()
