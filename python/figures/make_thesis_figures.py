#!/usr/bin/env python3
"""
make_thesis_figures.py  -  publication-quality figures for Chapters 1-6 of the thesis

Usage
-----
    python make_thesis_figures.py                 # all figures
    python make_thesis_figures.py --only forest psd
    python make_thesis_figures.py --list          # list figure names
    python make_thesis_figures.py --repo D:/pd-eeg-pac --out D:/thesis/Figures/New

Inputs (repository layout; see README.md)
-----------------------------------------
    results/C4/recording_level_features.csv, group_comparisons_all_metrics.csv,
               mixed_models.csv                                  (run_pac_controls.m, C4)
    results/F4/... (same files)                                 (run_pac_controls.m, F4)
    results/figure_data/*.csv                                   (export_figure_data.m)
    data/clinical.csv

Schematic figures (Chapters 1, 2, 5, 6 and the data-flow diagram) need no data.
Figures whose inputs are missing are skipped with a message.

Output
------
    <out>/<name>.pdf  (vector, for LaTeX)   and   <out>/<name>.png  (300 dpi preview)

Requirements: numpy, pandas, scipy, matplotlib (pip install -r ../requirements.txt)
"""
import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, Circle, Ellipse, Polygon,
                                Rectangle, FancyArrowPatch, ArrowStyle)
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

# =============================================================================
# Style
# =============================================================================
# Repository root used when no path is given (edit if you move the folder)
DEFAULT_REPO = r"C:\Users\RTX2080Ti\Desktop\ex\Thesis Info\pd-eeg-pac"

FULL, HALF = 6.3, 3.05            # inches: thesis text width (A4, 1-inch margins) and half width
C = dict(hc="#8C8C8C", off="#D55E00", on="#0072B2", green="#009E73",
         orange="#E69F00", sky="#56B4E9", pink="#CC79A7", dark="#2B2B2B",
         grey="#BDBDBD", light="#F2F2F2", navy="#1F3A5F", teal="#2A8C8A", red="#C8382B")
COND_COL = {"HC": C["hc"], "OFF": C["off"], "ON": C["on"]}
COND_LAB = {"HC": "HC", "OFF": "PD OFF", "ON": "PD ON"}
BANDS = [("δ", 0.5, 4), ("θ", 4, 8), ("α", 8, 12), ("β", 13, 30), ("low γ", 30, 50), ("high γ", 70, 110)]
RNG_SEED = 20261129


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out",
        "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "axes.titleweight": "bold", "axes.titlepad": 4, "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
        "figure.dpi": 150, "axes.unicode_minus": True,
    })


def panel(ax, letter, x=-0.16, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")


def save(fig, name, out):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print(f"  saved {name}")


def canvas(w, h, xlim=(0, 100), ylim=(0, 100)):
    """Figure with one blank axis in data units, used for schematics."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    return fig, ax


def rbox(ax, x, y, w, h, fc="white", ec=C["dark"], lw=0.8, r=1.2, z=2, ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fc, edgecolor=ec, lw=lw, zorder=z, ls=ls))


def arrow(ax, p0, p1, color=C["dark"], lw=0.9, style="-|>", ms=8, ls="-", z=3, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, linestyle=ls, zorder=z, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))


def wrap(s, n):
    return "\n".join(textwrap.wrap(s, n))


# =============================================================================
# Statistics helpers (match the MATLAB implementation)
# =============================================================================
def rb_paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d) & (d != 0)]
    rk = stats.rankdata(np.abs(d))
    return (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum()


def boot_ci_paired(a, b, fun=rb_paired, n=5000, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    v = np.empty(n)
    for i in range(n):
        k = rng.integers(0, len(a), len(a))
        v[i] = fun(a[k], b[k])
    return np.nanpercentile(v, [2.5, 97.5])


def icc31(Y):
    Y = Y[np.all(np.isfinite(Y), axis=1)]
    n, k = Y.shape
    gm = Y.mean()
    ssr = k * ((Y.mean(1) - gm) ** 2).sum()
    ssc = n * ((Y.mean(0) - gm) ** 2).sum()
    sse = ((Y - gm) ** 2).sum() - ssr - ssc
    msr, mse = ssr / (n - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse)


def p_text(p):
    if p < 0.001:
        return "p < .001"
    return (f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}").replace("0.", ".")


# =============================================================================
# Data access
# =============================================================================
class Data:
    def __init__(self, repo):
        self.repo = Path(repo)
        self.res = self.repo / "results"
        self.fd = self.res / "figure_data"
        self.missing = []

    def _csv(self, path):
        if path.exists():
            return pd.read_csv(path)
        self.missing.append(path)
        return None

    def rec(self, chan="C4"):
        df = self._csv(self.res / chan / "recording_level_features.csv")
        if df is not None:     # older runs named target-channel columns *F4
            df = df.rename(columns={f"{b}PowF4": f"{b}PowTgt" for b in ("delta", "beta", "hgamma")})
        return df

    def comp(self, chan="C4"):
        return self._csv(self.res / chan / "group_comparisons_all_metrics.csv")

    def lmm(self, chan="C4"):
        return self._csv(self.res / chan / "mixed_models.csv")

    def clinical(self):
        return self._csv(self.repo / "data" / "clinical.csv")

    def fdata(self, name):
        return self._csv(self.fd / f"{name}.csv")

    @staticmethod
    def paired(df, col):
        off = df[df.cond == "OFF"].set_index("subject")[col]
        on = df[df.cond == "ON"].set_index("subject")[col]
        s = off.index.intersection(on.index)
        return off.loc[s].values, on.loc[s].values, list(s)


class Missing(Exception):
    pass


def need(*objs):
    if any(o is None for o in objs):
        raise Missing


# =============================================================================
# CHAPTER 1
# =============================================================================
def fig_ch1_concept(D, out):
    """Concept: from dopamine loss to a coupling signature measurable at the scalp."""
    fig, ax = canvas(FULL, 2.35, (0, 100), (0, 38))
    xs = [10.5, 30.5, 50.5, 70.5, 90]
    w, h, y = 17.5, 22, 22
    titles = ["Dopamine loss", "Basal ganglia", "Motor cortex", "Scalp EEG", "This thesis"]
    subs = ["substantia nigra\npars compacta", "excessive beta\nsynchrony", "firing locked to\nbeta phase",
            "beta–gamma phase–\namplitude coupling", "Is coupling reduced by\nmedication, and is it\nmeasurable at the scalp?"]
    for i, (x, t, s) in enumerate(zip(xs, titles, subs)):
        fc = "#EEF3F8" if i < 4 else "#FFF4E5"
        ec = C["navy"] if i < 4 else C["orange"]
        rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=0.9)
        ax.text(x, y + h / 2 - 2.2, t, ha="center", va="top", fontsize=8, fontweight="bold", color=C["navy"])
        ax.text(x, y - h / 2 + 1.3, s, ha="center", va="bottom", fontsize=6.4, color=C["dark"], linespacing=1.15)
    # icons -------------------------------------------------------------
    rng = np.random.default_rng(3)
    # 1 neurons fading
    for k in range(9):
        cx, cy = xs[0] - 5 + (k % 3) * 5, y + 3.6 - (k // 3) * 3.4
        alive = k in (0, 4, 8)
        ax.add_patch(Circle((cx, cy), 1.05, facecolor=C["navy"] if alive else "white",
                            edgecolor=C["navy"], lw=0.6, alpha=1 if alive else 0.6, zorder=4))
    # 2 beta bursts
    t = np.linspace(0, 1, 400)
    env = np.exp(-0.5 * ((t - 0.3) / 0.08) ** 2) + np.exp(-0.5 * ((t - 0.72) / 0.1) ** 2)
    ax.plot(xs[1] - 7 + 14 * t, y + 1 + 3.6 * env * np.sin(2 * np.pi * 9 * t) + 0.25 * rng.standard_normal(400) * 0.3,
            color=C["navy"], lw=0.8, zorder=4)
    # 3 beta wave with gamma at troughs
    b = np.sin(2 * np.pi * 3 * t)
    g = (1 - b) / 2 * np.sin(2 * np.pi * 30 * t)
    ax.plot(xs[2] - 7 + 14 * t, y + 1.2 + 3.0 * b, color=C["navy"], lw=0.9, zorder=4)
    ax.plot(xs[2] - 7 + 14 * t, y + 1.2 + 3.0 * b + 1.1 * g, color=C["orange"], lw=0.5, zorder=4)
    # 4 head with C4 and comodulogram blob
    hx, hy = xs[3] - 3.5, y + 1.2
    ax.add_patch(Circle((hx, hy), 4.2, facecolor="white", edgecolor=C["dark"], lw=0.6, zorder=4))
    ax.add_patch(Polygon([(hx - 0.8, hy + 4.1), (hx, hy + 5.1), (hx + 0.8, hy + 4.1)], closed=False,
                         fill=False, edgecolor=C["dark"], lw=0.6, zorder=4))
    ax.add_patch(Circle((hx + 1.9, hy), 0.7, facecolor=C["red"], edgecolor="none", zorder=5))
    P, A = np.meshgrid(np.linspace(0, 1, 18), np.linspace(0, 1, 21))
    Z = np.exp(-((P - 0.8) ** 2) / 0.02 - ((A - 0.5) ** 2) / 0.1)
    ax.imshow(Z, extent=[xs[3] + 1.8, xs[3] + 7.2, y - 2.2, y + 4.6], origin="lower", cmap="YlOrRd",
              aspect="auto", zorder=4)
    ax.add_patch(Rectangle((xs[3] + 1.8, y - 2.2), 5.4, 6.8, fill=False, edgecolor=C["dark"], lw=0.5, zorder=5))
    # 5 question mark icon
    ax.text(xs[4], y + 1.5, "?", ha="center", va="center", fontsize=20, color=C["orange"], fontweight="bold")
    for i in range(3):
        arrow(ax, (xs[i] + w / 2 + 0.3, y), (xs[i + 1] - w / 2 - 0.3, y), color=C["navy"], lw=1.0)
    arrow(ax, (xs[3] + w / 2 + 0.3, y), (xs[4] - w / 2 - 0.3, y), color=C["orange"], lw=1.0)
    # levodopa
    ax.plot([xs[0], xs[2]], [5.2, 5.2], color=C["green"], lw=1.0)
    for x in xs[:3]:
        arrow(ax, (x, 5.2), (x, y - h / 2 - 0.4), color=C["green"], lw=1.0, ms=7)
    ax.text(xs[1], 2.4, "Levodopa restores dopaminergic signalling", ha="center", va="center",
            fontsize=7, color=C["green"], fontweight="bold")
    save(fig, "fig_ch1_concept", out)


# =============================================================================
# CHAPTER 2
# =============================================================================
def fig_ch2_circuit(D, out):
    """Cortico-basal ganglia circuit and schematic beta suppression by levodopa."""
    fig = plt.figure(figsize=(FULL, 3.0))
    ax = fig.add_axes([0.0, 0.0, 0.64, 1.0]); ax.set_xlim(0, 100); ax.set_ylim(0, 74); ax.axis("off")
    EXC, INH, DA = "#2B2B2B", "#2166AC", C["green"]
    inh = ArrowStyle("-[", widthB=0.55, lengthB=0.0)

    def node(x, y, w, h, label, fc="#F4F6F9"):
        rbox(ax, x, y, w, h, fc=fc, ec=C["dark"], lw=0.8)
        ax.text(x, y, label, ha="center", va="center", fontsize=7.4, fontweight="bold", color=C["navy"])

    node(50, 66, 84, 7, "Motor cortex", fc="#E8EEF6")
    rbox(ax, 30, 48, 32, 7.5, fc="#F4F6F9", ec=C["dark"])
    ax.plot([30, 30], [44.25, 51.75], color=C["dark"], lw=0.6, zorder=3)
    ax.text(22, 48, "Striatum\nD1", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C["navy"])
    ax.text(38, 48, "Striatum\nD2", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C["navy"])
    node(43, 30, 14, 7, "GPe")
    node(74, 30, 14, 7, "STN", fc="#FDEBDD")
    node(24, 13, 17, 7, "GPi / SNr")
    node(62, 6, 16, 7, "Thalamus")
    node(5.5, 30, 10, 9, "SNc", fc="#E3F4EE")

    def exc(p0, p1, **k):
        arrow(ax, p0, p1, color=EXC, lw=0.9, **k)

    def inhb(p0, p1, rad=0.0):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=inh, mutation_scale=6, color=INH, lw=1.0,
                                     zorder=3, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))

    exc((30, 62.5), (30, 51.9))                                 # cortex -> striatum
    exc((80, 62.5), (80, 33.6))                                 # hyperdirect
    ax.text(81.2, 47, "hyperdirect", fontsize=5.8, rotation=90, va="center", color=C["dark"], style="italic")
    inhb((22, 44.2), (22, 16.6))                                # D1 -> GPi (direct)
    ax.text(20.8, 31, "direct", fontsize=5.8, rotation=90, va="center", ha="right", color=C["dark"], style="italic")
    inhb((38, 44.2), (40, 33.6))                                # D2 -> GPe (indirect)
    ax.text(40.2, 39.5, "indirect", fontsize=5.8, va="center", color=C["dark"], style="italic")
    inhb((50.1, 31.3), (66.9, 31.3))                            # GPe -> STN
    exc((66.9, 28.7), (50.1, 28.7))                             # STN -> GPe
    exc((70, 26.4), (32.6, 14.2), rad=-0.12)                    # STN -> GPi
    inhb((26, 9.5), (54, 6.0), rad=0.15)                        # GPi -> thalamus
    ax.plot([70, 96, 96], [6, 6, 66], color=EXC, lw=0.9, zorder=3)
    exc((96, 66), (92.2, 66))                                   # thalamus -> cortex
    # dopamine
    arrow(ax, (5.5, 34.6), (13.9, 46.5), color=DA, lw=1.0, ls=(0, (3, 1.5)), rad=-0.2)
    ax.text(5, 44, "dopamine", fontsize=5.8, color=DA, rotation=55, ha="center", style="italic")
    ax.text(14.6, 52.4, "D1: +", fontsize=6.2, color=DA, fontweight="bold")
    ax.text(41.5, 52.4, "D2: −", fontsize=6.2, color=DA, fontweight="bold")
    # beta glyph
    t = np.linspace(0, 1, 200)
    ax.plot(52.5 + 12 * t, 38.5 + 1.3 * np.sin(2 * np.pi * 5 * t), color=C["off"], lw=1.0, zorder=4)
    ax.text(58.5, 41.2, "β synchrony (OFF state)", ha="center", va="bottom", fontsize=6.2, color=C["off"])
    # legend
    ly = 71.5
    for i, (lab, col, sty) in enumerate([("excitatory (glutamate)", EXC, "-|>"),
                                         ("inhibitory (GABA)", INH, inh),
                                         ("dopaminergic", DA, "-|>")]):
        x0 = 4 + i * 31
        ax.add_patch(FancyArrowPatch((x0, ly), (x0 + 5, ly), arrowstyle=sty, mutation_scale=6, color=col,
                                     lw=1.0, linestyle=(0, (3, 1.5)) if i == 2 else "-", shrinkA=0, shrinkB=0))
        ax.text(x0 + 6.2, ly, lab, va="center", fontsize=6.3)
    ax.text(0, 73.5, "a", fontsize=10, fontweight="bold", va="top")

    # b: schematic STN spectra
    bx = fig.add_axes([0.73, 0.2, 0.25, 0.62])
    f = np.linspace(2, 45, 400)
    ap = 1.6 - 1.4 * np.log10(f)
    off = ap + 0.55 * np.exp(-0.5 * ((f - 20) / 4) ** 2)
    on = ap + 0.18 * np.exp(-0.5 * ((f - 20) / 4) ** 2)
    bx.plot(f, off, color=C["off"], lw=1.3, label="OFF medication")
    bx.plot(f, on, color=C["on"], lw=1.3, label="ON medication")
    bx.axvspan(13, 30, color=C["light"], zorder=0)
    bx.text(21.5, 0.98, "β band", transform=bx.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
    bx.set_xlabel("Frequency (Hz)"); bx.set_ylabel("log power (a.u.)")
    bx.set_yticks([]); bx.set_xlim(2, 45)
    bx.legend(loc="upper right", bbox_to_anchor=(1.04, 0.86), handlelength=1.4)
    bx.set_title("STN local field potential\n(schematic)", fontsize=7.5)
    panel(bx, "b", x=-0.18, y=1.18)
    save(fig, "fig_ch2_circuit", out)


def _bandpass_analytic(x, fs, lo, hi):
    n = len(x); X = np.fft.fft(x); f = np.fft.fftfreq(n, 1 / fs)
    H = np.zeros(n); pos = (f > 0)
    tw = min(1.0, (hi - lo) / 4); fp = f[pos]
    h = ((fp >= lo) & (fp <= hi)).astype(float)
    e1 = (fp >= lo - tw) & (fp < lo); h[e1] = 0.5 - 0.5 * np.cos(np.pi * (fp[e1] - (lo - tw)) / tw)
    e2 = (fp > hi) & (fp <= hi + tw); h[e2] = 0.5 + 0.5 * np.cos(np.pi * (fp[e2] - hi) / tw)
    H[pos] = 2 * h
    return np.fft.ifft(X * H)


def fig_ch2_pac_concept(D, out):
    """What PAC is: synthetic coupled vs uncoupled signals, phase-binned amplitude, comodulogram."""
    rng = np.random.default_rng(11)
    fs, T = 512, 20
    t = np.arange(fs * T) / fs
    ph = 2 * np.pi * 20 * t + np.cumsum(0.04 * rng.standard_normal(len(t)))
    beta = np.cos(ph)
    gnoise = np.real(_bandpass_analytic(rng.standard_normal(len(t)), fs, 70, 100))
    gnoise /= gnoise.std()
    gam_c = (1 + 0.85 * np.cos(ph)) * gnoise
    gam_u = gnoise
    noise = 0.3 * rng.standard_normal(len(t))
    x_c = beta + 0.35 * gam_c + noise
    x_u = beta + 0.35 * gam_u + noise

    fig = plt.figure(figsize=(FULL, 4.4))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.05, 1.05, 1.15], height_ratios=[1, 1, 1.55],
                          hspace=0.85, wspace=0.55, left=0.07, right=0.95, top=0.9, bottom=0.09)
    seg = (t >= 5) & (t < 5.25)
    tt = (t[seg] - 5) * 1000
    for row, (xx, title) in enumerate([(x_c, "Coupled"), (x_u, "Uncoupled")]):
        ax = fig.add_subplot(gs[row, 0:2])
        bph = _bandpass_analytic(xx, fs, 18, 22)
        gA = _bandpass_analytic(xx, fs, 65, 105)
        ax.plot(tt, np.real(bph)[seg] * 0.9 + 1.7, color=C["on"], lw=1.0)
        ax.plot(tt, np.real(gA)[seg], color=C["teal"], lw=0.5)
        ax.plot(tt, np.abs(gA)[seg], color=C["orange"], lw=1.1)
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 250)
        ax.text(0.0, 1.02, title, transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
        if row == 1:
            ax.set_xlabel("Time (ms)")
        else:
            ax.set_xticklabels([])
            panel(ax, "a", x=-0.06, y=1.02)
    fig.legend(handles=[Line2D([], [], color=C["on"], label="β (20 Hz): phase-giving rhythm"),
                        Line2D([], [], color=C["teal"], lw=0.6, label="high γ (70–100 Hz)"),
                        Line2D([], [], color=C["orange"], lw=1.1, label="γ amplitude envelope")],
               loc="upper center", bbox_to_anchor=(0.36, 0.995), ncol=3, fontsize=6.6, handlelength=1.6)
    # b: phase-binned amplitude
    ax = fig.add_subplot(gs[2, 0])
    edges = np.linspace(-np.pi, np.pi, 19); cen = (edges[:-1] + edges[1:]) / 2
    for xx, col, lab in [(x_c, C["off"], "coupled"), (x_u, C["hc"], "uncoupled")]:
        bp = np.angle(_bandpass_analytic(xx, fs, 18, 22)); ga = np.abs(_bandpass_analytic(xx, fs, 65, 105))
        idx = np.digitize(bp, edges) - 1
        ma = np.array([ga[idx == k].mean() for k in range(18)])
        ax.plot(np.degrees(cen), ma / ma.mean(), "-o", color=col, ms=2.4, lw=1.0, label=lab)
    ax.axhline(1, color=C["grey"], lw=0.6, ls=":")
    ax.set_xticks([-180, 0, 180]); ax.set_xlabel("β phase (deg)")
    ax.set_ylabel("γ amplitude\n(normalized)"); ax.legend(loc="lower center", fontsize=6.2)
    panel(ax, "b", x=-0.38, y=1.02)
    # c: polar vectors
    pax = fig.add_subplot(gs[2, 1], projection="polar")
    for xx, col in [(x_u, C["hc"]), (x_c, C["off"])]:
        bp = np.angle(_bandpass_analytic(xx, fs, 18, 22)); ga = np.abs(_bandpass_analytic(xx, fs, 65, 105))
        k = rng.choice(len(bp), 400, replace=False)
        pax.scatter(bp[k], ga[k], s=1.2, color=col, alpha=0.35, lw=0)
        rmax = np.percentile(ga, 98)
        mv = np.mean(ga * np.exp(1j * bp)) / ga.mean()        # normalized mean vector
        pax.annotate("", xy=(np.angle(mv), np.abs(mv) * 3 * rmax), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, mutation_scale=8))
    pax.set_ylim(0, rmax)
    pax.set_yticklabels([]); pax.set_xticks(np.radians([0, 90, 180, 270]))
    pax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=6)
    pax.grid(lw=0.3)
    pax.text(0.5, -0.34, "mean vector (arrows, ×3)", transform=pax.transAxes, ha="center", fontsize=6.4)
    panel(pax, "c", x=-0.25, y=1.05)
    # d: comodulogram of the coupled signal
    ax = fig.add_subplot(gs[:, 2])
    pf = np.arange(10, 31, 1); af = np.arange(50, 131, 4)
    Z = np.zeros((len(af), len(pf)))
    for j, p in enumerate(pf):
        bp = np.angle(_bandpass_analytic(x_c, fs, p - 1, p + 1))
        for i, a in enumerate(af):
            bw = min(2 * p + 2, 2 * (a - 40))
            ga = np.abs(_bandpass_analytic(x_c, fs, a - bw / 2, a + bw / 2))
            Z[i, j] = np.abs(np.mean(ga * np.exp(1j * bp))) / ga.mean()
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="magma", interpolation="bilinear",
                   extent=[pf[0] - 0.5, pf[-1] + 0.5, af[0] - 2, af[-1] + 2])
    ax.set_xlabel("Phase frequency (Hz)"); ax.set_ylabel("Amplitude frequency (Hz)")
    cb = fig.colorbar(im, ax=ax, fraction=0.07, pad=0.04); cb.set_label("normalized MVL", fontsize=6.5)
    cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.5)
    ax.set_title("Comodulogram (coupled)", fontsize=7.5)
    panel(ax, "d", x=-0.32, y=1.0)
    save(fig, "fig_ch2_pac_concept", out)


def fig_ch2_circular(D, out):
    """Circular analysis: selecting and testing a comodulogram region on the same noise data."""
    rng = np.random.default_rng(5)
    nA, nP, b = 15, 18, 3
    box = lambda M: np.lib.stride_tricks.sliding_window_view(M, (b, b)).mean(axis=(2, 3))

    def patient():
        h = {k: rng.standard_normal((nA, nP)) for k in ("o1", "o2", "n1", "n2")}
        return h

    h = patient()
    Dfull = (h["o1"] + h["o2"]) / 2 - (h["n1"] + h["n2"]) / 2
    D1, D2 = h["o1"] - h["n1"], h["o2"] - h["n2"]
    fig = plt.figure(figsize=(FULL, 2.45))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.45], wspace=0.45, left=0.05, right=0.98,
                          top=0.80, bottom=0.2)
    vmax = 2.2
    pf = np.arange(13, 31); af = np.arange(70, 111, 2)
    ext = [12.5, 30.5, 69, 111]

    def show(ax, M, title, sel=None, col=C["red"], ls="-"):
        ax.imshow(M, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", extent=ext)
        if sel is not None:
            i, j = sel
            ax.add_patch(Rectangle((pf[j] - 0.5, af[i] - 1), 3, 6, fill=False, edgecolor=col, lw=1.4, ls=ls))
        ax.set_title(title, fontsize=7)
        ax.set_xticks([15, 20, 25, 30]); ax.set_yticks([70, 90, 110])
        ax.tick_params(labelsize=6)

    B = box(Dfull); iB = np.unravel_index(np.argmax(B), B.shape)
    ax = fig.add_subplot(gs[0]); show(ax, Dfull, "OFF − ON (full data)", iB)
    ax.text(0.03, 0.97, f"box mean {B.max():+.2f}", transform=ax.transAxes, va="top", fontsize=6.2,
            color=C["red"], fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.set_xlabel("Phase (Hz)", fontsize=6.5); ax.set_ylabel("Amplitude (Hz)", fontsize=6.5)
    ax.text(0.5, -0.42, "Circular: select and test\non the same data", transform=ax.transAxes,
            ha="center", va="top", fontsize=6.4, color=C["red"])
    panel(ax, "a", x=-0.35, y=1.12)
    B1 = box(D1); i1 = np.unravel_index(np.argmax(B1), B1.shape)
    ax = fig.add_subplot(gs[1]); show(ax, D1, "Half 1: select", i1, C["teal"])
    ax.set_xlabel("Phase (Hz)", fontsize=6.5)
    ax = fig.add_subplot(gs[2]); show(ax, D2, "Half 2: test", i1, C["teal"], "--")
    ax.text(0.03, 0.97, f"box mean {box(D2)[i1]:+.2f}", transform=ax.transAxes, va="top", fontsize=6.2,
            color=C["teal"], fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.set_xlabel("Phase (Hz)", fontsize=6.5)
    ax.text(-0.25, -0.42, "Cross-validated: select on one half,\ntest on the other", transform=ax.transAxes,
            ha="center", va="top", fontsize=6.4, color=C["teal"])
    panel(fig.axes[1], "b", x=-0.25, y=1.12)
    # c: distribution of selected differences across simulated patients
    nS = 3000
    vb, vc, va = np.empty(nS), np.empty(nS), np.empty(nS)
    for s in range(nS):
        h = patient()
        Df = (h["o1"] + h["o2"]) / 2 - (h["n1"] + h["n2"]) / 2
        vb[s] = box(Df).max()
        b1, b2 = box(h["o1"] - h["n1"]), box(h["o2"] - h["n2"])
        k1, k2 = np.argmax(b1), np.argmax(b2)
        vc[s] = (b2.flat[k1] + b1.flat[k2]) / 2
        va[s] = Df.mean()
    ax = fig.add_subplot(gs[3])
    bins = np.linspace(-1.6, 2.6, 60)
    ax.hist(va, bins, color=C["hc"], alpha=0.6, label="A  whole map", density=True)
    ax.hist(vc, bins, color=C["teal"], alpha=0.65, label="C  cross-validated", density=True)
    ax.hist(vb, bins, color=C["red"], alpha=0.65, label="B  circular box", density=True)
    ax.axvline(0, color=C["dark"], lw=0.6, ls=":")
    ax.set_xlabel("Estimated OFF − ON difference\n(no true effect)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right", fontsize=6.2, handlelength=1.0)
    ax.set_title(f"{nS} simulated patients", fontsize=7)
    panel(ax, "c", x=-0.22, y=1.12)
    save(fig, "fig_ch2_circular_analysis", out)


# =============================================================================
# CHAPTER 3
# =============================================================================
def fig_ch3_dataflow(D, out):
    rec = D.fdata("recordings")
    nHC = int((rec.cond == "HC").sum()) if rec is not None else 16
    nOFF = int((rec.cond == "OFF").sum()) if rec is not None else 15
    nON = int((rec.cond == "ON").sum()) if rec is not None else 15
    fig, ax = canvas(FULL, 3.6, (0, 100), (0, 60))
    def box(x, y, w, h, title, body, fc="white", ec=C["navy"]):
        rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=0.9)
        ax.text(x, y + h / 2 - 1.3, title, ha="center", va="top", fontsize=7.5, fontweight="bold", color=C["navy"])
        ax.text(x, y + h / 2 - 4.4, body, ha="center", va="top", fontsize=6.6, linespacing=1.25)
    box(38, 53, 44, 9, "OpenNeuro ds002778 (v1.0.5)",
        f"{nHC + nOFF} participants: {nHC} healthy controls, {nOFF} patients with PD", fc="#EEF3F8")
    box(20, 37.5, 26, 12, "Healthy controls", f"n = {nHC}\none session ({nHC} recordings)")
    box(55, 37.5, 30, 12, "Patients with PD", f"n = {nOFF}\nOFF ({nOFF}) and ON ({nON})\nmedication, counterbalanced")
    arrow(ax, (30, 48.5), (22, 43.2)); arrow(ax, (46, 48.5), (54, 43.2))
    box(38, 23, 60, 10, "Integrity checks",
        "MD5 checksums, correlation between files, OFF/ON pairing: no duplicates\n"
        "pd6 and pd16 ON released preprocessed: retained, sensitivity analysis without them")
    arrow(ax, (20, 31.4), (28, 28.2)); arrow(ax, (55, 31.4), (48, 28.2))
    box(38, 10, 60, 8.5, "Preprocessing (EEGLAB)",
        "band-pass 0.1–249 Hz, Cz reference, ICA + ICLabel, full visual inspection\n"
        "no segments rejected, no channels interpolated")
    arrow(ax, (38, 18), (38, 14.4))
    rbox(ax, 38, 1.9, 44, 3.6, fc="#FFF4E5", ec=C["orange"], lw=0.9)
    ax.text(38, 1.9, f"Analysed: {nHC + nOFF + nON} recordings ({nHC} HC, {nOFF} PD OFF, {nON} PD ON)",
            ha="center", va="center", fontsize=7, fontweight="bold", color=C["dark"])
    arrow(ax, (38, 5.75), (38, 3.8))
    # clinical branch
    box(88, 37.5, 23, 18, "Clinical data",
        "George et al. (2013),\nTable 1: 16 patients\n\n15 matched uniquely on\nage, sex and disease\nduration; 1 not in dataset",
        fc="#F3F8F6", ec=C["green"])
    arrow(ax, (70.2, 37.5), (76.3, 37.5), color=C["green"])
    ax.text(88, 26.2, "UPDRS-III OFF/ON, LEDD", ha="center", fontsize=6.4, color=C["green"], style="italic")
    save(fig, "fig_ch3_dataflow", out)


def fig_ch3_pac_example(D, out):
    sig, pac, bins, vec, info = (D.fdata(n) for n in
                                 ("example_signal", "example_pac", "example_phasebins", "example_vectors", "example_info"))
    need(sig, pac, bins, vec, info)
    inf = info.iloc[0]
    fp, fa = float(inf.phase_hz), float(inf.amp_hz)
    fig = plt.figure(figsize=(FULL, 4.3))
    gs = fig.add_gridspec(3, 3, width_ratios=[2.2, 1, 1], hspace=0.6, wspace=0.5,
                          left=0.07, right=0.98, top=0.93, bottom=0.1)
    t = sig.t.values * 1000
    sel = t <= 500
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(t[sel], sig.raw.values[sel], color=C["dark"], lw=0.5)
    ax.set_title(f"Raw signal, C4 ({inf.subject} OFF)", loc="left", fontsize=7.5)
    ax.set_ylabel("µV"); ax.set_xticklabels([])
    panel(ax, "a", x=-0.1)
    ax = fig.add_subplot(gs[1, 0])
    from matplotlib.collections import LineCollection
    pts = np.c_[t[sel], sig.beta.values[sel]].reshape(-1, 1, 2)
    lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap="twilight_shifted",
                        norm=plt.Normalize(-np.pi, np.pi), lw=1.3)
    lc.set_array(sig.beta_phase.values[sel][:-1]); sc = ax.add_collection(lc)
    ax.set_xlim(t[sel].min(), t[sel].max()); ax.set_ylim(np.array([-1.15, 1.15]) * np.abs(sig.beta.values[sel]).max())
    ax.set_title(f"β signal ({fp:.0f} ± 1 Hz), coloured by phase", loc="left", fontsize=7.5)
    ax.set_ylabel("µV"); ax.set_xticklabels([])
    cax = ax.inset_axes([1.01, 0.1, 0.012, 0.8])
    cb = fig.colorbar(sc, cax=cax, ticks=[-np.pi, 0, np.pi]); cb.ax.set_yticklabels(["−π", "0", "π"], fontsize=5.5)
    cb.outline.set_linewidth(0.4)
    ax = fig.add_subplot(gs[2, 0])
    ax.plot(t[sel], sig.gamma.values[sel], color=C["teal"], lw=0.4)
    ax.plot(t[sel], sig.gamma_env.values[sel], color=C["orange"], lw=1.0)
    ax.set_title(f"High-γ signal (centre {fa:.0f} Hz) and amplitude envelope", loc="left", fontsize=7.5)
    ax.set_ylabel("µV"); ax.set_xlabel("Time (ms)")
    # b: phase bins
    ax = fig.add_subplot(gs[0:2, 1])
    deg = np.degrees(bins.bin_centre.values)
    ma = bins.mean_amp.values
    ax.bar(deg, ma / ma.mean(), width=18, color=C["orange"], edgecolor="white", lw=0.4)
    ax.axhline(1, color=C["dark"], lw=0.5, ls=":")
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_xlabel("β phase (deg)")
    ax.set_ylabel("Mean γ amplitude (normalized)")
    lo = min(0.9, (ma / ma.mean()).min() - 0.02); ax.set_ylim(lo, (ma / ma.mean()).max() + 0.03)
    panel(ax, "b", x=-0.32)
    # c: polar
    pax = fig.add_subplot(gs[0:2, 2], projection="polar")
    k = np.random.default_rng(1).choice(len(vec), min(1500, len(vec)), replace=False)
    pax.scatter(vec.phase.values[k], vec.amp.values[k], s=0.8, color=C["teal"], alpha=0.3, lw=0)
    mv = np.mean(vec.amp.values * np.exp(1j * vec.phase.values))
    scale = np.percentile(vec.amp.values, 90) / max(abs(mv), 1e-12) * 0.8
    pax.annotate("", xy=(np.angle(mv), abs(mv) * scale), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=C["red"], lw=1.6, mutation_scale=8))
    pax.set_ylim(0, np.percentile(vec.amp.values, 97)); pax.set_yticklabels([])
    pax.set_xticks(np.radians([0, 90, 180, 270])); pax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=6)
    pax.grid(lw=0.3)
    pax.set_title(r"$a(t)\,e^{i\varphi(t)}$ and mean vector", fontsize=7, pad=12)
    panel(pax, "c", x=-0.2, y=1.12)
    # d: surrogates
    ax = fig.add_subplot(gs[2, 1:])
    obs = pac.mvl[pac.kind == 1].values[0]; sur = pac.mvl[pac.kind == 0].values
    z = float(inf.mvlz) if "mvlz" in inf else (obs - sur.mean()) / sur.std(ddof=1)
    ax.hist(sur, bins=25, color=C["grey"], edgecolor="white", lw=0.3, label="200 time-shift surrogates")
    ax.axvline(obs, color=C["red"], lw=1.4, label="observed")
    ax.set_xlabel("Mean vector length"); ax.set_ylabel("Count")
    ax.legend(loc="upper center", fontsize=6.2)
    ax.annotate(f"MVL$_z$ = {z:.1f}", xy=(obs, ax.get_ylim()[1] * 0.55), xytext=(-6, 0), textcoords="offset points",
                ha="right", va="center", fontsize=7, color=C["red"])
    panel(ax, "d", x=-0.13)
    save(fig, "fig_ch3_pac_example", out)


def _aperiodic_fit(f, p, frange=(1, 45)):
    m = (f >= frange[0]) & (f <= frange[1])
    lf, lp = np.log10(f[m]), np.log10(p[m])
    c = np.polyfit(lf, lp, 1); res = lp - np.polyval(c, lf)
    thr = np.sort(res)[max(0, int(round(0.4 * len(res))) - 1)]
    keep = res <= thr
    c = np.polyfit(lf[keep], lp[keep], 1)
    return c, m, keep


def fig_ch3_aperiodic(D, out):
    psd, rec, info = D.fdata("psd_target"), D.fdata("recordings"), D.fdata("example_info")
    need(psd, rec)
    if info is not None and (rec.file == info.file.iloc[0]).any():
        k = int(rec.idx[rec.file == info.file.iloc[0]].iloc[0]); who = f"{info.subject.iloc[0]} OFF"
    else:
        k = int(rec.idx[rec.cond == "OFF"].iloc[0]); who = rec.file[rec.idx == k].iloc[0]
    f = psd.freq.values; p = psd[f"r{k}"].values
    c, m, keep = _aperiodic_fit(f, p)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.3), gridspec_kw=dict(wspace=0.32))
    fm = f[m]
    a1.loglog(fm, p[m], color=C["dark"], lw=1.0, label="power spectrum")
    a1.loglog(fm[keep], p[m][keep], "o", ms=1.8, color=C["sky"], label="points used for the fit")
    a1.loglog(fm, 10 ** np.polyval(c, np.log10(fm)), color=C["orange"], lw=1.2, ls="--",
              label=f"aperiodic fit (exponent {-c[0]:.2f})")
    a1.set_xlabel("Frequency (Hz)"); a1.set_ylabel("Power (µV²/Hz)")
    a1.set_title(f"C4, {who}", loc="left", fontsize=7.5)
    a1.legend(loc="lower left", fontsize=6.2)
    panel(a1, "a", x=-0.2)
    resid = 10 * (np.log10(p[m]) - np.polyval(c, np.log10(fm)))
    a2.plot(fm, resid, color=C["dark"], lw=1.0)
    a2.axhline(0, color=C["orange"], lw=0.8, ls="--")
    bm = (fm >= 13) & (fm <= 30)
    a2.fill_between(fm[bm], 0, np.maximum(resid[bm], 0), color=C["teal"], alpha=0.35, lw=0)
    kmax = np.argmax(np.where(bm, resid, -np.inf))
    a2.annotate(f"periodic β\n{resid[kmax]:.1f} dB", xy=(fm[kmax], resid[kmax]), xytext=(14, -4),
                textcoords="offset points", fontsize=6.5, color=C["teal"], va="top",
                arrowprops=dict(arrowstyle="-", color=C["teal"], lw=0.6))
    a2.axvspan(13, 30, color=C["light"], zorder=0, lw=0)
    a2.text(21.5, 1.0, "β (13–30 Hz)", transform=a2.get_xaxis_transform(), ha="center", va="top", fontsize=6.3)
    a2.set_xlabel("Frequency (Hz)"); a2.set_ylabel("Power above aperiodic fit (dB)")
    a2.set_xlim(1, 45)
    panel(a2, "b", x=-0.2)
    save(fig, "fig_ch3_aperiodic_example", out)


def fig_ch3_waveform(D, out):
    sig = D.fdata("example_signal"); info = D.fdata("example_info")
    need(sig)
    fs = float(info.fs.iloc[0]) if info is not None else 512.0
    t = sig.t.values * 1000; bb = sig.broadband.values; nb = sig.beta_broad.values
    rise = np.where((nb[:-1] < 0) & (nb[1:] >= 0))[0]
    fall = np.where((nb[:-1] >= 0) & (nb[1:] < 0))[0]
    pk = [r + np.argmax(bb[r:fall[fall > r][0] + 1]) for r in rise if (fall > r).any()]
    tr = [f0 + np.argmin(bb[f0:rise[rise > f0][0] + 1]) for f0 in fall if (rise > f0).any()]
    k5 = max(1, int(round(0.005 * fs)))
    # choose a 300-ms window with large beta amplitude but no transient: windows whose
    # 1-40 Hz range exceeds 1.5 x the median window range (steps, artefacts) are excluded
    L = int(0.3 * fs); env = np.abs(nb)
    starts = np.arange(0, len(bb) - L, max(1, int(0.01 * fs)))
    rng_w = np.array([np.ptp(bb[s_:s_ + L]) for s_ in starts])
    jump = np.array([np.abs(np.diff(bb[s_:s_ + L])).max() for s_ in starts])
    ok = (rng_w <= 1.5 * np.median(rng_w)) & (jump <= 3 * np.median(jump))
    if not ok.any():
        ok[:] = True
    score = np.array([env[s_:s_ + L].mean() for s_ in starts])
    s0 = int(starts[np.argmax(np.where(ok, score, -np.inf))])
    w = slice(s0, s0 + L)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.3), gridspec_kw=dict(width_ratios=[2.1, 1], wspace=0.3))
    t0 = t[s0]
    a1.plot(t[w] - t0, bb[w], color=C["dark"], lw=1.0, label="1–40 Hz signal")
    a1.plot(t[w] - t0, nb[w], color=C["on"], lw=0.7, alpha=0.7, label="13–30 Hz (zero crossings)")
    pkw = [p for p in pk if s0 <= p < s0 + L]; trw = [q for q in tr if s0 <= q < s0 + L]
    a1.plot(t[pkw] - t0, bb[pkw], "v", color=C["orange"], ms=4, label="peaks")
    a1.plot(t[trw] - t0, bb[trw], "^", color=C["red"], ms=4, label="troughs")
    a1.set_xlabel("Time (ms)"); a1.set_ylabel("µV")
    a1.legend(loc="upper center", ncol=4, fontsize=6.2, bbox_to_anchor=(0.5, 1.16), handlelength=1.3)
    panel(a1, "a", x=-0.1, y=1.12)
    # b: one cycle annotated
    trs = [q for q in trw if q + int(0.08 * fs) < s0 + L]
    q0 = trs[0] if trs else trw[0]
    q1 = [q for q in tr if q > q0][0]
    p0 = [p for p in pk if q0 < p < q1][0]
    seg = slice(q0 - 4 * k5, q1 + 4 * k5)
    tt = t[seg] - t[q0]
    a2.plot(tt, bb[seg], color=C["dark"], lw=1.2)
    for idx, col in ((q0, C["red"]), (p0, C["orange"]), (q1, C["red"])):
        a2.plot(t[idx] - t[q0], bb[idx], "o", color=col, ms=4)
        for d in (-k5, k5):
            a2.plot([t[idx] - t[q0], t[idx + d] - t[q0]], [bb[idx], bb[idx + d]], color=col, lw=0.8, ls=":")
            a2.plot(t[idx + d] - t[q0], bb[idx + d], "o", color=col, ms=2, mfc="white")
    y0_, y1_ = a2.get_ylim(); a2.set_ylim(y0_ - 0.25 * (y1_ - y0_), y1_)
    ylo = y0_ - 0.15 * (y1_ - y0_)
    a2.annotate("", xy=(t[p0] - t[q0], ylo), xytext=(0, ylo), arrowprops=dict(arrowstyle="<->", lw=0.7))
    a2.annotate("", xy=(t[q1] - t[q0], ylo), xytext=(t[p0] - t[q0], ylo), arrowprops=dict(arrowstyle="<->", lw=0.7))
    dy = 0.04 * (y1_ - y0_)
    a2.text((t[p0] - t[q0]) / 2, ylo - dy, "rise", ha="center", va="top", fontsize=6.3)
    a2.text((t[p0] + t[q1]) / 2 - t[q0], ylo - dy, "decay", ha="center", va="top", fontsize=6.3)
    a2.set_xlabel("Time from trough (ms)"); a2.set_ylabel("µV")
    a2.set_title("Sharpness: ±5 ms around\neach extremum", fontsize=7)
    panel(a2, "b", x=-0.3, y=1.12)
    save(fig, "fig_ch3_waveform_example", out)


# =============================================================================
# CHAPTER 4
# =============================================================================
def _mean_ci(M):
    m = np.nanmean(M, 0); n = np.sum(np.isfinite(M), 0)
    se = np.nanstd(M, 0, ddof=1) / np.sqrt(n)
    return m, m - stats.t.ppf(0.975, n - 1) * se, m + stats.t.ppf(0.975, n - 1) * se


def fig_ch4_psd(D, out):
    psd, rec = D.fdata("psd_target"), D.fdata("recordings")
    need(psd, rec)
    f = psd.freq.values
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.45), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.3))
    for cond in ("HC", "OFF", "ON"):
        idx = rec.idx[rec.cond == cond].values
        M = np.log10(psd[[f"r{k}" for k in idx]].values.T)
        m, lo, hi = _mean_ci(M)
        for ax, rng_ in ((a1, (1, 45)), (a2, (55, 125))):
            s = (f >= rng_[0]) & (f <= rng_[1])
            ax.fill_between(f[s], lo[s], hi[s], color=COND_COL[cond], alpha=0.18, lw=0)
            ax.plot(f[s], m[s], color=COND_COL[cond], lw=1.1, label=f"{COND_LAB[cond]} (n = {len(idx)})")
    a1.set_xscale("log"); a1.set_xlim(1, 45)
    a1.set_xticks([1, 2, 4, 8, 13, 30, 45]); a1.set_xticklabels(["1", "2", "4", "8", "13", "30", "45"])
    yl = a1.get_ylim()
    for name, lo_, hi_ in BANDS[:5]:
        if hi_ <= 45:
            a1.axvline(lo_, color=C["grey"], lw=0.4, ls=":")
            a1.text(np.sqrt(lo_ * min(hi_, 45)), yl[1], name, ha="center", va="bottom", fontsize=6.5)
    a1.set_ylim(yl)
    a1.set_xlabel("Frequency (Hz)"); a1.set_ylabel("log$_{10}$ power (µV²/Hz)")
    a1.legend(loc="lower left")
    panel(a1, "a", x=-0.16, y=1.08)
    a2.axvspan(70, 110, color=C["light"], zorder=0)
    for fl in (60, 120):
        a2.axvspan(fl - 1, fl + 1, color="white", zorder=2)
        a2.text(fl, a2.get_ylim()[0], "line\nnoise", ha="center", va="bottom", fontsize=5.4, color=C["hc"], zorder=3)
    a2.text(90, a2.get_ylim()[1], "high γ (70–110 Hz)", ha="center", va="top", fontsize=6.5)
    a2.set_xlim(55, 125); a2.set_xlabel("Frequency (Hz)")
    panel(a2, "b", x=-0.16, y=1.08)
    fig.suptitle("Power spectra at C4 (mean and 95% CI)", fontsize=8, fontweight="bold", y=1.04)
    save(fig, "fig_ch4_psd", out)


def fig_ch4_channel_selection(D, out):
    bp, rec = D.fdata("bandpower"), D.fdata("recordings")
    need(bp, rec)
    bands = ["delta", "theta", "alpha", "beta", "lowgamma", "highgamma"]
    blab = ["δ", "θ", "α", "β", "low γ", "high γ"]
    excl = {"Fp1", "Fp2", "Cz"}
    chans = [c for c in bp.channel.unique() if c not in excl]
    W = bp.pivot_table(index="idx", columns=["channel", "band"], values="power_db")
    hc = rec.idx[rec.cond == "HC"].values
    subj = rec[rec.group == "PD"].subject.unique()
    off = np.array([rec.idx[(rec.subject == s) & (rec.cond == "OFF")].iloc[0] for s in subj])
    on = np.array([rec.idx[(rec.subject == s) & (rec.cond == "ON")].iloc[0] for s in subj])
    contr = [("OFF vs HC", off, hc, False), ("ON vs HC", on, hc, False), ("OFF vs ON", off, on, True)]
    S = np.zeros((len(chans), 18)); P = np.ones_like(S)
    for i, ch in enumerate(chans):
        for ci, (_, a, b, paired) in enumerate(contr):
            for bi, band in enumerate(bands):
                va, vb = W.loc[a, (ch, band)].values, W.loc[b, (ch, band)].values
                if paired:
                    p = stats.wilcoxon(va, vb, method="exact" if len(va) <= 25 else "auto").pvalue
                    sgn = np.sign(np.median(va - vb))
                else:
                    p = stats.mannwhitneyu(va, vb, alternative="two-sided", method="asymptotic",
                                           use_continuity=True).pvalue
                    sgn = np.sign(np.median(va) - np.median(vb))
                S[i, ci * 6 + bi] = sgn * -np.log10(p); P[i, ci * 6 + bi] = p
    counts = (P < 0.05).sum(1)
    order = np.lexsort((np.arange(len(chans)), -counts))
    S, P, counts = S[order], P[order], counts[order]
    chans = [chans[k] for k in order]
    fig = plt.figure(figsize=(FULL, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.2, 1], wspace=0.06, left=0.08, right=0.9, top=0.9, bottom=0.08)
    ax = fig.add_subplot(gs[0])
    norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
    im = ax.imshow(np.clip(S, -3, 3), cmap="RdBu_r", norm=norm, aspect="auto")
    yy, xx = np.where(P < 0.05)
    ax.plot(xx, yy, "o", ms=1.6, color="black")
    for v in (5.5, 11.5):
        ax.axvline(v, color="white", lw=2.5)
    ax.set_xticks(range(18)); ax.set_xticklabels(blab * 3, fontsize=6, rotation=55, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(chans))); ax.set_yticklabels(chans, fontsize=6)
    for ci, (lab, *_rest) in enumerate(contr):
        ax.text(ci * 6 + 2.5, -1.4, lab, ha="center", va="bottom", fontsize=7, fontweight="bold")
    for tick in ax.get_yticklabels():
        if tick.get_text() in ("C4", "F4"):
            tick.set_fontweight("bold"); tick.set_color(C["red"] if tick.get_text() == "C4" else C["orange"])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = fig.add_axes([0.925, 0.35, 0.015, 0.4])
    cb = fig.colorbar(im, cax=cax); cb.set_label("signed −log$_{10}$ p\n(red: first > second)", fontsize=6.3)
    cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
    bx = fig.add_subplot(gs[1], sharey=ax)
    cols = [C["red"] if c == "C4" else C["orange"] if c == "F4" else C["grey"] for c in chans]
    bx.barh(range(len(chans)), counts, color=cols, height=0.7)
    bx.set_xlabel("Significant tests\n(of 18)"); bx.tick_params(axis="y", left=False, labelleft=False)
    bx.set_xlim(0, max(counts.max() + 1, 5))
    bx.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    panel(ax, "a", x=-0.09, y=1.04); panel(bx, "b", x=-0.1, y=1.04)
    ax.text(-0.5, len(chans) + 1.6, "dots: p < .05 (uncorrected)", fontsize=6.2, va="top", color=C["dark"])
    save(fig, "fig_ch4_channel_selection", out)


BESA = {"Fp1": (-92, -72), "Fp2": (92, 72), "AF3": (-74, -65), "AF4": (74, 65), "F7": (-92, -36),
        "F3": (-60, -51), "Fz": (45, 90), "F4": (60, 51), "F8": (92, 36), "FC5": (-72, -21),
        "FC1": (-32, -45), "FC2": (32, 45), "FC6": (72, 21), "T7": (-92, 0), "C3": (-46, 0),
        "Cz": (0, 0), "C4": (46, 0), "T8": (92, 0), "CP5": (-72, 21), "CP1": (-32, 45),
        "CP2": (32, -45), "CP6": (72, -21), "P7": (-92, 36), "P3": (-60, 51), "Pz": (45, -90),
        "P4": (60, -51), "P8": (92, -36), "PO3": (-74, 65), "PO4": (74, -65), "O1": (-92, 72),
        "Oz": (92, -90), "O2": (92, -72)}


def _xy(th, ph):
    r = th / 90.0
    return r * np.cos(np.radians(ph)), r * np.sin(np.radians(ph))


def _head(ax):
    ax.add_patch(Circle((0, 0), 1.1, facecolor="white", edgecolor=C["dark"], lw=0.8))
    ax.add_patch(Polygon([(-0.13, 1.09), (0, 1.24), (0.13, 1.09)], closed=False, fill=False,
                         edgecolor=C["dark"], lw=0.8))
    for s in (-1, 1):
        ax.add_patch(Ellipse((s * 1.145, 0), 0.1, 0.34, facecolor="white", edgecolor=C["dark"], lw=0.8, zorder=0))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.25, 1.32); ax.set_aspect("equal"); ax.axis("off")


def fig_ch4_spatial(D, out):
    comp = D.comp("C4")
    need(comp)
    sub = comp[comp.contrast == "OFF vs ON"].set_index("metric")
    chans = ["AF4", "F8", "FC2", "FC6", "Fz", "F4", "C3", "C4", "T7", "T8"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.9))
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1); cmap = plt.get_cmap("RdBu_r")
    for ax, pac, title, lab in zip(axes, ("deltabeta", "betagamma"), ("Delta–beta PAC", "Beta–gamma PAC"), "ab"):
        _head(ax)
        for name, (th, ph) in BESA.items():
            x, y = _xy(th, ph)
            if name in chans:
                key = f"{pac}_MVLz" if name == "C4" else f"{pac}_{name}"
                if key not in sub.index:
                    continue
                r, p = sub.loc[key, "r_rb"], sub.loc[key, "p"]
                ax.add_patch(Circle((x, y), 0.105, facecolor=cmap(norm(r)), edgecolor="black" if p < 0.05 else C["hc"],
                                    lw=1.4 if p < 0.05 else 0.5, zorder=3))
                ax.text(x, y - 0.15, name, ha="center", va="top", fontsize=6.2, fontweight="bold" if p < 0.05 else "normal")
                ax.text(x, y, f"{r:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center", fontsize=4.9,
                        color="white" if abs(r) > 0.5 else "black", zorder=4)
            else:
                ax.add_patch(Circle((x, y), 0.03, facecolor=C["grey"], edgecolor="none", zorder=2))
        ax.set_title(title, fontsize=8)
        panel(ax, lab, x=0.0, y=1.0)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.93, 0.25, 0.013, 0.5])
    cb = fig.colorbar(sm, cax=cax); cb.set_label("rank-biserial r, OFF vs ON\n(red: OFF > ON)", fontsize=6.3)
    cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
    fig.text(0.5, 0.02, "Black outline: p < .05 (uncorrected, Wilcoxon signed-rank, n = 15 patients)",
             ha="center", fontsize=6.4)
    save(fig, "fig_ch4_spatial", out)


def fig_ch4_forest(D, out):
    rows = []
    for chan, off_y in (("C4", -0.14), ("F4", 0.14)):
        comp, rec = D.comp(chan), D.rec(chan)
        if comp is None or rec is None:
            continue
        s = comp[comp.contrast == "OFF vs ON"].set_index("metric")
        spec = [("Primary analysis (MVL$_z$)", "betagamma_MVLz"),
                ("Common average reference", "betagamma_avgRef"),
                ("Tort modulation index", "betagamma_TortMI"),
                ("Amplitude-normalized MVL", "betagamma_MVLnorm"),
                ("Raw MVL", "betagamma_MVLraw")]
        for lab, key in spec:
            if key in s.index:
                rows.append((lab, chan, s.loc[key, "r_rb"], s.loc[key, "r_ciLo"], s.loc[key, "r_ciHi"], s.loc[key, "p"]))
        o, n, subj = D.paired(rec, "betagamma_MVLz")
        for lab, ex in (("Excluding pd11 and pd14", {"pd11", "pd14"}), ("Excluding pd6 and pd16", {"pd6", "pd16"})):
            k = np.array([x not in ex for x in subj])
            lo, hi = boot_ci_paired(o[k], n[k])
            rows.append((lab, chan, rb_paired(o[k], n[k]), lo, hi, stats.wilcoxon(o[k], n[k]).pvalue))
        loo = [rb_paired(np.delete(o, i), np.delete(n, i)) for i in range(len(o))]
        rows.append(("Leave-one-patient-out (range)", chan, np.median(loo), min(loo), max(loo), np.nan))
        if "deltabeta_MVLz" in s.index:
            rows.append(("Delta–beta PAC (reference)", chan, s.loc["deltabeta_MVLz", "r_rb"],
                         s.loc["deltabeta_MVLz", "r_ciLo"], s.loc["deltabeta_MVLz", "r_ciHi"], s.loc["deltabeta_MVLz", "p"]))
    need(rows or None)
    R = pd.DataFrame(rows, columns=["label", "chan", "r", "lo", "hi", "p"])
    labels = list(dict.fromkeys(R.label))
    fig = plt.figure(figsize=(FULL, 3.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.95, left=0.27, right=0.98, top=0.9, bottom=0.14)
    ax = fig.add_subplot(gs[0])
    for _, r in R.iterrows():
        y = labels.index(r.label) + (-0.14 if r.chan == "C4" else 0.14)
        col = C["red"] if r.chan == "C4" else C["orange"]
        ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.0)
        filled = np.isfinite(r.p) and r.p < 0.05
        mk = "D" if "range" in r.label else "o"
        ax.plot(r.r, y, mk, color=col, mfc=col if filled else "white", ms=3.8, mew=1.0)
    ax.axvline(0, color=C["dark"], lw=0.6)
    ax.axhline(len(labels) - 1.5, color=C["grey"], lw=0.5, ls=":")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.invert_yaxis(); ax.set_xlim(-1, 1)
    ax.set_xlabel("Rank-biserial r, OFF vs ON (95% CI)")
    ax.set_title("Beta–gamma PAC: effect size", fontsize=7.5)
    ax.legend(handles=[Line2D([], [], marker="o", color=C["red"], label="C4", ms=3.5),
                       Line2D([], [], marker="o", color=C["orange"], label="F4", ms=3.5),
                       Line2D([], [], marker="o", color=C["dark"], mfc="white", ls="", label="p ≥ .05", ms=3.5)],
              loc="upper left", fontsize=6.2, handlelength=1.2)
    panel(ax, "a", x=-0.62, y=1.02)
    # b: LMM
    bx = fig.add_subplot(gs[1])
    lrows = []
    for chan in ("C4", "F4"):
        L = D.lmm(chan)
        if L is None:
            continue
        L = L[L.outcome == "betagamma_MVLz"]
        for _, r in L.iterrows():
            lrows.append((r.covariates, chan, r.beta_OFFvsON, r.SE, r.p))
    if lrows:
        LR = pd.DataFrame(lrows, columns=["cov", "chan", "b", "se", "p"])
        nice = {"no covariates": "No covariates", "band power": "+ band power",
                "periodic beta + gamma power": "+ periodic β, γ power", "band power + EMG index": "+ band power, EMG",
                "beta waveform shape": "+ waveform shape", "all": "+ all covariates",
                "gamma power + muscle ICs": "+ γ power, muscle ICs"}
        covs = list(dict.fromkeys(LR["cov"]))
        for _, r in LR.iterrows():
            y = covs.index(r["cov"]) + (-0.14 if r.chan == "C4" else 0.14)
            col = C["red"] if r.chan == "C4" else C["orange"]
            bx.plot([r.b - 1.96 * r.se, r.b + 1.96 * r.se], [y, y], color=col, lw=1.0)
            bx.plot(r.b, y, "o", color=col, mfc=col if r.p < 0.05 else "white", ms=3.8, mew=1.0)
        bx.axvline(0, color=C["dark"], lw=0.6)
        bx.set_yticks(range(len(covs))); bx.set_yticklabels([nice.get(c, c) for c in covs])
        bx.invert_yaxis()
        bx.set_xlabel("OFF − ON, b (MVL$_z$)")
        bx.set_title("Mixed models", fontsize=7.5)
        panel(bx, "b", x=-0.75, y=1.02)
    save(fig, "fig_ch4_forest", out)


def fig_ch4_region_simulation(D, out):
    pv = D.fdata("region_sim_pvalues")
    need(pv)
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.1), sharey=True, gridspec_kw=dict(wspace=0.12))
    cols = [C["hc"], C["red"], C["teal"]]
    names = ["A  Whole map", "B  Circular box", "C  Cross-validated box"]
    bins = np.linspace(0, 1, 21)
    for ax, key, col, nm, lab in zip(axes, pv.columns, cols, names, "abc"):
        p = pv[key].values
        ax.hist(p, bins=bins, color=col, edgecolor="white", lw=0.4)
        ax.axhline(len(p) / 20, color=C["dark"], lw=0.7, ls="--")
        ax.set_title(nm, fontsize=7.5)
        ax.set_xlabel("p-value (OFF vs ON)")
        ax.text(0.97, 0.93, f"false positives\n{100 * np.mean(p < 0.05):.1f}%", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.8, color=col if col != C["hc"] else C["dark"], fontweight="bold")
        panel(ax, lab, x=-0.1 if lab != "a" else -0.25)
    axes[0].set_ylabel(f"Null data sets (of {len(pv)})")
    ymax = max(3 * len(pv) / 20, max(np.histogram(pv[c], bins)[0].max() for c in (pv.columns[0], pv.columns[2])) * 1.25)
    for ax, key in zip(axes, pv.columns):
        ax.set_ylim(0, ymax)
        cnt = np.histogram(pv[key], bins)[0]
        for k in np.where(cnt > ymax)[0]:
            ax.annotate(f"{cnt[k]}", xy=(bins[k] + 0.025, ymax), xytext=(bins[k] + 0.12, ymax * 0.78),
                        fontsize=6.5, color=C["red"], fontweight="bold",
                        arrowprops=dict(arrowstyle="-|>", color=C["red"], lw=0.7))
    axes[0].text(0.52, len(pv) / 20 * 1.04, "expected if no effect", fontsize=5.8, va="bottom", ha="center")
    save(fig, "fig_ch4_region_simulation", out)


def _cond_scatter(ax, x, y, cond, **k):
    for c in ("HC", "OFF", "ON"):
        m = cond == c
        ax.scatter(x[m], y[m], s=11, color=COND_COL[c], edgecolor="white", lw=0.3, label=COND_LAB[c], zorder=3, **k)


def fig_ch4_reliability(D, out):
    rec = D.rec("C4")
    need(rec)
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.7), gridspec_kw=dict(wspace=0.35))
    for ax, pac, title, lab in zip(axes, ("deltabeta", "betagamma"), ("Delta–beta PAC", "Beta–gamma PAC"), "ab"):
        h1, h2 = rec[f"{pac}_half1"].values, rec[f"{pac}_half2"].values
        icc = icc31(np.c_[h1, h2])
        _cond_scatter(ax, h1, h2, rec.cond.values)
        lo = np.nanmin(np.r_[h1, h2]); hi = np.nanmax(np.r_[h1, h2]); pad = 0.06 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=C["grey"], lw=0.7, ls="--", zorder=1)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); ax.set_aspect("equal")
        ax.set_xlabel("First half (MVL$_z$)"); ax.set_ylabel("Second half (MVL$_z$)")
        ax.set_title(title, fontsize=8)
        ax.text(0.04, 0.96, f"ICC(3,1) = {icc:.2f}".replace("0.", ".").replace("-.", "−."), transform=ax.transAxes,
                va="top", fontsize=7, fontweight="bold")
        panel(ax, lab, x=-0.25)
    axes[1].legend(loc="lower right", fontsize=6.2, handletextpad=0.2)
    save(fig, "fig_ch4_reliability", out)


def _spearman_line(ax, x, y, col=C["dark"], loc=(0.04, 0.96)):
    ok = np.isfinite(x) & np.isfinite(y)
    rho, p = stats.spearmanr(x[ok], y[ok])
    ax.text(*loc, f"ρ = {rho:.2f}".replace("0.", ".").replace("-.", "−.") + f", {p_text(p)}", transform=ax.transAxes,
            va="top", fontsize=6.8, color=col, zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0))
    sl, ic = np.polyfit(x[ok], y[ok], 1)
    xx = np.linspace(x[ok].min(), x[ok].max(), 10)
    ax.plot(xx, sl * xx + ic, color=col, lw=0.8, ls="--", zorder=2)


def fig_ch4_pac_emg(D, out):
    rc4, rf4 = D.rec("C4"), D.rec("F4")
    need(rc4)
    n_pan = 3 if rf4 is not None else 2
    fig, axes = plt.subplots(1, n_pan, figsize=(FULL, 2.35), gridspec_kw=dict(wspace=0.42))
    pans = [(rc4, "C4")] + ([(rf4, "F4")] if rf4 is not None else [])
    for ax, (rec, ch), lab in zip(axes, pans, "ab"):
        o, n, subj = D.paired(rec, "betagamma_MVLz")
        eo, en, _ = D.paired(rec, "emgIndex")
        ax.axhline(0, color=C["grey"], lw=0.5); ax.axvline(0, color=C["grey"], lw=0.5)
        ax.scatter(eo - en, o - n, s=14, color=C["off"], edgecolor="white", lw=0.3, zorder=3)
        _spearman_line(ax, eo - en, o - n)
        ax.set_xlabel("Δ EMG index, OFF − ON (dB)"); ax.set_ylabel(f"Δ β–γ PAC at {ch} (MVL$_z$)")
        ax.set_title(f"Medication effects, {ch}", fontsize=7.5)
        panel(ax, lab, x=-0.3)
    ax = axes[-1]
    _cond_scatter(ax, rc4.emgIndex.values, rc4.betagamma_MVLz.values, rc4.cond.values)
    _spearman_line(ax, rc4.emgIndex.values, rc4.betagamma_MVLz.values)
    ax.set_xlabel("EMG index, T7/T8 (dB)"); ax.set_ylabel("β–γ PAC at C4 (MVL$_z$)")
    ax.set_title("All recordings, C4", fontsize=7.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=6, handletextpad=0.1,
              columnspacing=0.6)
    panel(ax, "c" if n_pan == 3 else "b", x=-0.3)
    save(fig, "fig_ch4_pac_vs_emg", out)


def fig_ch4_clinical(D, out):
    cl = D.clinical()
    need(cl)
    cl = cl.set_index("subject")
    pans = [(D.rec(ch), ch) for ch in ("C4", "F4") if D.rec(ch) is not None]
    need(pans or None)
    fig, axes = plt.subplots(1, len(pans), figsize=(FULL if len(pans) == 2 else HALF, 2.55),
                             gridspec_kw=dict(wspace=0.35), squeeze=False)
    for ax, (rec, ch), lab in zip(axes[0], pans, "ab"):
        o, n, subj = D.paired(rec, "betagamma_MVLz")
        d = o - n
        du = np.array([cl.loc[s, "updrs_off"] - cl.loc[s, "updrs_on"] if s in cl.index else np.nan for s in subj])
        ax.axhline(0, color=C["grey"], lw=0.5); ax.axvline(0, color=C["grey"], lw=0.5)
        ax.scatter(du, d, s=16, color=C["red"] if ch == "C4" else C["orange"], edgecolor="white", lw=0.3, zorder=3)
        for xi, yi, s in zip(du, d, subj):
            ax.text(xi + 0.4, yi, s, fontsize=4.8, color=C["hc"], va="center")
        _spearman_line(ax, du, d)
        ax.set_xlabel("Δ UPDRS-III, OFF − ON (improvement)")
        ax.set_ylabel(f"Δ β–γ PAC at {ch}, OFF − ON (MVL$_z$)")
        ax.set_title(ch, fontsize=8)
        panel(ax, lab, x=-0.25)
    save(fig, "fig_ch4_clinical", out)


def fig_ch4_nesting(D, out):
    nest, rec, rc4 = D.fdata("nest_profile"), D.fdata("recordings"), D.rec("C4")
    need(nest, rec)
    M = nest[["b1", "b2", "b3", "b4", "b5", "b6"]].values
    M = M / M.mean(1, keepdims=True)
    cen = np.degrees(np.linspace(-np.pi, np.pi, 7)[:-1] + np.pi / 6)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.45), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.35))
    for c in ("HC", "OFF", "ON"):
        m = rec.cond.values == c
        mu = M[m].mean(0); se = M[m].std(0, ddof=1) / np.sqrt(m.sum())
        a1.errorbar(cen + {"HC": -6, "OFF": 0, "ON": 6}[c], mu, yerr=se, color=COND_COL[c], marker="o", ms=3,
                    lw=1.0, capsize=1.5, label=COND_LAB[c])
    a1.axhline(1, color=C["grey"], lw=0.6, ls=":")
    tt = np.linspace(-180, 180, 200)
    yl = a1.get_ylim(); amp = (yl[1] - yl[0]) * 0.08
    a1.plot(tt, yl[1] + amp + amp * np.cos(np.radians(tt)), color=C["dark"], lw=0.8, clip_on=False)
    a1.text(185, yl[1] + amp, "δ cycle", fontsize=6, va="center", clip_on=False)
    a1.set_ylim(yl)
    a1.set_xticks([-180, -120, -60, 0, 60, 120, 180])
    a1.set_xlabel("δ phase bin (deg)"); a1.set_ylabel("β–γ coupling (relative to mean)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=6.3)
    panel(a1, "a", x=-0.16, y=1.12)
    if rc4 is not None and "nestZ" in rc4:
        for i, c in enumerate(("HC", "OFF", "ON")):
            v = rc4.nestZ[rc4.cond == c].values
            jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(v))
            a2.scatter(i + jit, v, s=10, color=COND_COL[c], edgecolor="white", lw=0.3, zorder=3)
            a2.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="black", lw=1.4, zorder=4)
        a2.axhline(0, color=C["grey"], lw=0.6)
        a2.axhline(1.96, color=C["grey"], lw=0.6, ls="--"); a2.text(2.45, 1.96, "z = 1.96", fontsize=5.8, va="bottom", ha="right")
        a2.set_xticks([0, 1, 2]); a2.set_xticklabels([COND_LAB[c] for c in ("HC", "OFF", "ON")])
        a2.set_ylabel("Nesting index (z vs surrogates)")
        panel(a2, "b", x=-0.25, y=1.12)
    else:
        a2.axis("off")
    save(fig, "fig_ch4_nesting", out)


def fig_ch4_beta_cycle(D, out):
    cyc, tms, rec = D.fdata("beta_cycle"), D.fdata("beta_cycle_time_ms"), D.fdata("recordings")
    need(cyc, tms, rec)
    t = tms.t_ms.values
    M = cyc.drop(columns="idx").values
    M = M - M.mean(1, keepdims=True); M = M / (M.max(1, keepdims=True) - M.min(1, keepdims=True))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.35), gridspec_kw=dict(wspace=0.32))
    for c in ("HC", "OFF", "ON"):
        m = rec.cond.values == c
        mu, lo, hi = _mean_ci(M[m])
        a1.fill_between(t, lo, hi, color=COND_COL[c], alpha=0.18, lw=0)
        a1.plot(t, mu, color=COND_COL[c], lw=1.1, label=COND_LAB[c])
    a1.axvline(0, color=C["grey"], lw=0.5, ls=":")
    a1.set_xlabel("Time from trough (ms)"); a1.set_ylabel("Amplitude (normalized)")
    a1.set_title("Average high-amplitude β cycle at C4", fontsize=7.5)
    a1.legend(loc="lower right", fontsize=6.3)
    panel(a1, "a", x=-0.2)
    subj = rec[rec.group == "PD"].subject.unique()
    io = [rec.index[(rec.subject == s) & (rec.cond == "OFF")][0] for s in subj]
    iN = [rec.index[(rec.subject == s) & (rec.cond == "ON")][0] for s in subj]
    Dd = M[io] - M[iN]
    mu, lo, hi = _mean_ci(Dd)
    a2.fill_between(t, lo, hi, color=C["pink"], alpha=0.25, lw=0)
    a2.plot(t, mu, color=C["pink"], lw=1.1)
    a2.axhline(0, color=C["dark"], lw=0.6); a2.axvline(0, color=C["grey"], lw=0.5, ls=":")
    a2.set_xlabel("Time from trough (ms)"); a2.set_ylabel("OFF − ON (normalized)")
    a2.set_title(f"Within-patient difference (n = {len(subj)}, 95% CI)", fontsize=7.5)
    panel(a2, "b", x=-0.2)
    save(fig, "fig_ch4_beta_cycle", out)


# =============================================================================
# CHAPTER 5
# =============================================================================
def fig_ch5_evidence(D, out):
    fig, ax = canvas(FULL, 3.5, (0, 100), (0, 62))
    rbox(ax, 50, 55, 46, 8, fc="#FFF4E5", ec=C["orange"], lw=1.0)
    ax.text(50, 55, "Medication reduces beta–gamma PAC at C4\n(p = .004, r = .80)", ha="center", va="center",
            fontsize=7.6, fontweight="bold")
    left = [("Change in PAC unrelated to change in EMG", "ρ = .02 at C4, −.01 at F4"),
            ("Effect largest at C4, not at temporal muscle sites", "changes at C4 unrelated to T8 (ρ = .17)"),
            ("Preserved with amplitude-normalized estimators", "Tort MI and normalized MVL"),
            ("No change in beta power; not explained by waveform", "mixed model with shape: p = .007")]
    right = [("EMG index fell sharply with medication", "and so did high-γ power at C4"),
             ("Effect weakened by power + EMG covariates", "b = 1.06, p = .11 at C4"),
             ("PAC correlated with EMG across recordings", "ρ = .39 (all 46 recordings)"),
             ("Weaker with the common average reference", "p = .083; OFF–ON effect also at T8")]
    for side, items, x, col, fc, head in ((0, left, 25, C["green"], "#EEF7F3", "Supports a cortical origin"),
                                          (1, right, 75, C["red"], "#FBEDEC", "Points to a muscular contribution")):
        ax.text(x, 46.5, head, ha="center", va="center", fontsize=8, fontweight="bold", color=col)
        for i, (t1, t2) in enumerate(items):
            y = 39 - i * 9.2
            rbox(ax, x, y, 46, 7.6, fc=fc, ec=col, lw=0.7)
            ax.text(x, y + 1.4, t1, ha="center", va="center", fontsize=6.7, fontweight="bold")
            ax.text(x, y - 1.6, t2, ha="center", va="center", fontsize=6.3, color=C["dark"])
        arrow(ax, (50 + (-12 if side == 0 else 12), 50.8), (x, 49), color=col, lw=0.9)
    rbox(ax, 50, 3.6, 70, 6, fc="white", ec=C["dark"], lw=0.8, ls=(0, (3, 2)))
    ax.text(50, 3.6, "Conclusion: a cortical effect is likely, but a muscular contribution cannot be excluded\n"
                     "with scalp EEG alone; EMG-controlled or source-level replication is needed",
            ha="center", va="center", fontsize=6.6)
    save(fig, "fig_ch5_evidence_map", out)


# =============================================================================
# CHAPTER 6
# =============================================================================
def fig_ch6_roadmap(D, out):
    fig, ax = canvas(FULL, FULL * 0.32, (0, 100), (8, 40))
    stages = [("Group-level\neffect", "OFF > ON at C4\n(this thesis)", "done"),
              ("Independent\nreplication", "preregistered;\nnew cohort", "next"),
              ("Test–retest\nreliability", "ICC ≥ 0.9 across\nsessions", "todo"),
              ("Normative\ndata", "age-matched\nreference ranges", "todo"),
              ("Dose–\nresponse", "graded change over\na levodopa dose", "todo"),
              ("Short-segment\nestimation", "seconds, not\nminutes of data", "todo"),
              ("Individual\nclinical use", "titration, trials,\nstimulation", "goal")]
    n = len(stages); xs = np.linspace(8, 92, n); y = 23
    sty = {"done": (C["green"], "#E3F4EE"), "next": (C["orange"], "#FFF4E5"),
           "todo": (C["hc"], "white"), "goal": (C["navy"], "#E8EEF6")}
    ax.plot([xs[0], xs[-1]], [y, y], color=C["grey"], lw=2.2, zorder=1)
    ax.plot([xs[0], xs[1]], [y, y], color=C["green"], lw=2.2, zorder=1)
    for i, (t1, t2, st) in enumerate(stages):
        ec, fc = sty[st]
        ax.add_patch(Circle((xs[i], y), 2.4, facecolor=fc, edgecolor=ec, lw=1.2, zorder=3))
        ax.text(xs[i], y, "✓" if st == "done" else str(i + 1), ha="center", va="center", fontsize=7.5, fontfamily="DejaVu Sans",
                fontweight="bold", color=ec, zorder=4)
        ax.text(xs[i], y + 4.2, t1, ha="center", va="bottom", fontsize=7, fontweight="bold", color=C["dark"])
        ax.text(xs[i], y - 4.2, t2, ha="center", va="top", fontsize=6.2, color=C["dark"])
    rbox(ax, xs[0], y - 13.3, 12.5, 3.6, fc=C["green"], ec=C["green"], r=1.0)
    ax.text(xs[0], y - 13.3, "current position", ha="center", va="center", fontsize=6.4, color="white",
            fontweight="bold", zorder=4)
    ax.add_patch(FancyArrowPatch((xs[1] - 2, 36.5), (xs[-1] + 2, 36.5), arrowstyle="-|>", mutation_scale=9,
                                 color=C["hc"], lw=0.8))
    ax.text((xs[1] + xs[-1]) / 2, 37.6, "evidence required before individual use", ha="center", va="bottom",
            fontsize=6.4, color=C["hc"], style="italic")
    save(fig, "fig_ch6_roadmap", out)


# =============================================================================
FIGURES = {
    "ch1_concept": fig_ch1_concept,
    "ch2_circuit": fig_ch2_circuit,
    "ch2_pac_concept": fig_ch2_pac_concept,
    "ch2_circular": fig_ch2_circular,
    "ch3_dataflow": fig_ch3_dataflow,
    "ch3_pac_example": fig_ch3_pac_example,
    "ch3_aperiodic": fig_ch3_aperiodic,
    "ch3_waveform": fig_ch3_waveform,
    "ch4_psd": fig_ch4_psd,
    "ch4_channel_selection": fig_ch4_channel_selection,
    "ch4_spatial": fig_ch4_spatial,
    "ch4_forest": fig_ch4_forest,
    "ch4_region_simulation": fig_ch4_region_simulation,
    "ch4_reliability": fig_ch4_reliability,
    "ch4_pac_vs_emg": fig_ch4_pac_emg,
    "ch4_clinical": fig_ch4_clinical,
    "ch4_nesting": fig_ch4_nesting,
    "ch4_beta_cycle": fig_ch4_beta_cycle,
    "ch5_evidence_map": fig_ch5_evidence,
    "ch6_roadmap": fig_ch6_roadmap,
}


def check_inputs(D):
    """Print which input files were found, so missing files are easy to spot."""
    files = [D.res / "C4" / f for f in ("recording_level_features.csv", "group_comparisons_all_metrics.csv",
                                        "mixed_models.csv")]
    files += [D.res / "F4" / f for f in ("recording_level_features.csv", "group_comparisons_all_metrics.csv",
                                         "mixed_models.csv")]
    files += [D.repo / "data" / "clinical.csv"]
    files += [D.fd / f"{n}.csv" for n in ("recordings", "psd_target", "bandpower", "nest_profile", "beta_cycle",
                                          "beta_cycle_time_ms", "example_info", "example_signal", "example_pac",
                                          "example_phasebins", "example_vectors", "region_sim_pvalues")]
    if not D.repo.exists():
        print(f"  ERROR: repository folder does not exist: {D.repo}\n")
        return
    print("Input files:")
    for f in files:
        print(f"  [{'ok' if f.exists() else '--'}] {f.relative_to(D.repo)}")
    print()


def run(repo=None, out=None, only=None):
    r"""Make the figures. Use this from Jupyter, e.g.
        run(repo=r"C:\Users\RTX2080Ti\Documents\pd-eeg-pac")
        run(repo=r"...", only=["forest", "psd"])
    """
    if repo is None:
        repo = DEFAULT_REPO
    setup_style()
    D = Data(repo)
    out = Path(out) if out else Path(repo) / "figures" / "thesis"
    if isinstance(only, str):
        only = [only]
    todo = [k for k in FIGURES if not only or any(s in k for s in only)]
    print(f"Repository: {D.repo}\nOutput:     {out}\n")
    check_inputs(D)
    made, skipped = 0, []
    for k in todo:
        D.missing = []
        try:
            FIGURES[k](D, out); made += 1
        except Missing:
            skipped.append(k)
            miss = sorted({str(m.relative_to(D.repo)) if D.repo in m.parents else str(m) for m in D.missing})
            print(f"  skipped {k}: missing " + (", ".join(miss) if miss else "input data"))
    print(f"\n{made} figure(s) written" + (f"; skipped: {', '.join(skipped)}" if skipped else ""))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=None, help="repository root (default: DEFAULT_REPO at the top of this file)")
    ap.add_argument("--out", default=None, help="output folder (default: <repo>/figures/thesis)")
    ap.add_argument("--only", nargs="*", help="figure names (or parts of names) to make")
    ap.add_argument("--list", action="store_true", help="list figure names and exit")
    a, _unknown = ap.parse_known_args()        # ignore extra arguments (e.g. from Jupyter)
    if a.list:
        print("\n".join(FIGURES)); return
    run(a.repo, a.out, a.only)


if __name__ == "__main__":
    try:
        __file__                     # defined when run as a script
        _as_script = True
    except NameError:                # Jupyter / interactive
        _as_script = False
    if _as_script:
        main()
    else:
        run()                        # uses DEFAULT_REPO
