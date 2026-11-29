"""
fig_pipeline_illustrated.py  -  Thesis Figure 3.1 (illustrated analysis pipeline)

Panel A: data preparation and channel selection (Objective 1)
Panel B: phase-amplitude coupling (Objective 2)
Panel C: control and extension analyses

All small plots inside the boxes are schematic illustrations generated from
synthetic signals; they are not results.

Outputs: fig_pipeline_illustrated.pdf (vector) and .png (300 dpi).
Requires: numpy, matplotlib.   Run: python fig_pipeline_illustrated.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, Ellipse, Rectangle, Polygon,
                                Circle, FancyArrowPatch)

rng = np.random.default_rng(7)

# ------------------------------------------------------------------ style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
})
NAVY, TEAL, ORANGE, RED = "#1f3a5f", "#2a8c8a", "#e08a2e", "#c8382b"
GREY, DARK = "#8a8a8a", "#3d3d3d"
ROW = {  # edge colour, panel fill
    "A": (NAVY, "#eef3f8"),
    "B": (TEAL, "#edf6f5"),
    "C": ("#b8661f", "#fbf4ec"),
}
SKIN = "#f2e4e4"

fig = plt.figure(figsize=(7.2, 8.64))
ax = fig.add_axes([0, 0, 1, 1])
XL, YL = (-0.5, 100.5), (0, 120)


# ------------------------------------------------------------------ helpers
def panel(x0, y0, w, h, row, title, sub, tfs=7.4, sfs=5.9):
    edge, fill = ROW[row]
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                boxstyle="round,pad=0,rounding_size=1.6",
                                facecolor=fill, edgecolor=edge, lw=1.1, zorder=1))
    ax.text(x0 + w / 2, y0 + 8.6, title, ha="center", va="center",
            fontsize=tfs, fontweight="bold", color=NAVY, zorder=4)
    ax.text(x0 + w / 2, y0 + 4.2, sub, ha="center", va="center",
            fontsize=sfs, color=DARK, linespacing=1.15, zorder=4)
    # icon area (returned as a mapper from local [0,1] coords)
    ix0, iy0, iw, ih = x0 + 1.4, y0 + 12.2, w - 2.8, h - 13.8
    return lambda u, v: (ix0 + np.asarray(u) * iw, iy0 + np.asarray(v) * ih), (ix0, iy0, iw, ih)


def line(m, u, v, **kw):
    x, y = m(u, v)
    kw.setdefault("lw", 0.8)
    ax.plot(x, y, zorder=3, solid_capstyle="round", **kw)


def gap_arrow(xa, xb, y, color):
    ax.annotate("", xy=(xb, y), xytext=(xa, y), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0,
                                mutation_scale=8, shrinkA=0, shrinkB=0))


def row_title(y, letter, text, color):
    ax.text(0.6, y, letter, fontsize=13, fontweight="bold", color=color,
            va="center")
    ax.text(5.0, y, text, fontsize=9.6, fontweight="bold", color=color,
            va="center")


# geometry of the three rows
def row_x(n, gap):
    w = (100 - (n - 1) * gap) / n
    return [i * (w + gap) for i in range(n)], w


# ================================================================== ROW A
row_title(116.3, "A", "Data preparation and channel selection (Objective 1)", NAVY)
xs, w = row_x(5, 3.4)
yA, hA = 80.5, 31.5
mids = []

# A1 dataset ------------------------------------------------------
m, AREA = panel(xs[0], yA, w, hA, "A", "Open EEG data",
                "OpenNeuro ds002778\n32 ch, 512 Hz, ~3 min rest")
labels = [("HC  (n = 16)", 0.80), ("PD OFF  (n = 15)", 0.47), ("PD ON  (n = 15)", 0.14)]
for lab, v in labels:
    cx, cy = m(0.5, v)
    cw, ch = AREA[2] * 0.78, AREA[3] * 0.22
    ax.add_patch(Rectangle((cx - cw / 2, cy - ch / 2), cw, ch,
                           facecolor="#d8e5ef", edgecolor=DARK, lw=0.6, zorder=3))
    for dy, z in ((-ch / 2, 3), (ch / 2, 4)):
        ax.add_patch(Ellipse((cx, cy + dy), cw, ch * 0.42, facecolor="#d8e5ef",
                             edgecolor=DARK, lw=0.6, zorder=z))
    ax.text(cx, cy - ch * 0.08, lab, ha="center", va="center", fontsize=5.4,
            color=NAVY, zorder=5)

# A2 preprocessing --------------------------------------------------
m, AREA = panel(xs[1], yA, w, hA, "A", "Preprocessing",
                "FIR 0.1–249 Hz, Cz reference\nICA + ICLabel")
fx, fy = m([0.08, 0.92, 0.62, 0.62, 0.38, 0.38], [0.98, 0.98, 0.45, 0.0, 0.0, 0.45])
ax.add_patch(Polygon(np.c_[fx, fy], closed=True, facecolor="#dbe6ef",
                     edgecolor=DARK, lw=0.6, zorder=3))
t = np.linspace(0, 1, 300)
for k, v0 in enumerate([0.9, 0.83, 0.76, 0.69]):
    nz = np.convolve(rng.standard_normal(300), np.ones(5) / 5, mode="same")
    noisy = v0 + 0.035 * nz + 0.018 * np.sin(2 * np.pi * 7 * t + k)
    line(m, 0.16 + 0.68 * t, noisy, color=DARK, lw=0.45)
tt = np.linspace(0, 1, 200)
line(m, 0.5 + 0.07 * np.sin(2 * np.pi * 5 * tt), 0.4 * (1 - tt) + 0.03,
     color=NAVY, lw=0.9)

# A3 line-noise removal --------------------------------------------
m, AREA = panel(xs[2], yA, w, hA, "A", "Line-noise removal",
                "spectrum interpolation\n60 Hz and harmonics")
f = np.linspace(1, 250, 600)
base = 0.85 - 0.55 * np.log10(f) / np.log10(250) + 0.015 * rng.standard_normal(600)
spk = base.copy()
for f0, a in ((60, 0.32), (120, 0.2), (180, 0.14), (240, 0.1)):
    spk += a * np.exp(-0.5 * ((f - f0) / 0.9) ** 2)
line(m, f / 250, spk, color=ORANGE, lw=0.7, ls="-", alpha=0.9)
line(m, f / 250, base, color=NAVY, lw=0.9)
for f0 in (60, 120, 180, 240):
    x, y = m(f0 / 250, 1.0)
    ax.text(x, y, f"{f0}", ha="center", va="top", fontsize=4.8, color=ORANGE, zorder=4)
line(m, [0, 1], [0.03, 0.03], color=DARK, lw=0.5)
x, y = m(0.5, -0.06)
ax.text(x, y, "frequency (Hz)", ha="center", va="top", fontsize=4.8, color=DARK)

# A4 spectral analysis ---------------------------------------------
m, AREA = panel(xs[3], yA, w, hA, "A", "Spectral analysis",
                "Welch PSD, six bands\naperiodic (1/f) fit")
lf = np.linspace(0, 1, 300)                      # log-frequency axis 1-100 Hz
fz = 10 ** (lf * 2)
ap = 0.92 - 0.8 * lf
ps = ap + 0.18 * np.exp(-0.5 * ((fz - 10) / 1.6) ** 2) \
        + 0.10 * np.exp(-0.5 * ((fz - 21) / 4) ** 2) + 0.012 * rng.standard_normal(300)
beta = (fz >= 13) & (fz <= 30)
bx, by = m(lf[beta], ps[beta])
_, ab = m(lf[beta], ap[beta])
ax.fill_between(bx, ab, np.maximum(by, ab), color=TEAL, alpha=0.35, lw=0, zorder=3)
line(m, lf, ap, color=ORANGE, lw=0.8, ls=(0, (3, 2)))
line(m, lf, ps, color=NAVY, lw=0.9)
x, y = m(0.80, 0.62)
ax.text(x, y, "periodic\nbeta", fontsize=4.8, color=TEAL, ha="center", zorder=4)
ax.annotate("", xy=m(0.68, 0.42), xytext=m(0.78, 0.58), zorder=4,
            arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.5))
x, y = m(0.30, 0.38)
ax.text(x, y, "1/f fit", fontsize=4.8, color=ORANGE, ha="center", zorder=4)

# A5 channel selection (topomap) -----------------------------------
m, AREA = panel(xs[4], yA, w, hA, "A", "Channel selection",
                "31 ch × 6 bands × 3 contrasts\nleave-one-subject-out")
pos = {"Fp1": (-.3, .9), "Fp2": (.3, .9), "AF3": (-.33, .72), "AF4": (.33, .72),
       "F7": (-.75, .55), "F3": (-.42, .5), "Fz": (0, .48), "F4": (.42, .5),
       "F8": (.75, .55), "FC5": (-.65, .25), "FC1": (-.22, .25), "FC2": (.22, .25),
       "FC6": (.65, .25), "T7": (-.92, 0), "C3": (-.46, 0), "Cz": (0, 0),
       "C4": (.46, 0), "T8": (.92, 0), "CP5": (-.65, -.25), "CP1": (-.22, -.25),
       "CP2": (.22, -.25), "CP6": (.65, -.25), "P7": (-.75, -.55), "P3": (-.42, -.5),
       "Pz": (0, -.48), "P4": (.42, -.5), "P8": (.75, -.55), "PO3": (-.33, -.72),
       "PO4": (.33, -.72), "O1": (-.3, -.9), "Oz": (0, -.95), "O2": (.3, -.9)}
cx, cy = m(0.5, 0.5)
R = min(AREA[2], AREA[3]) * 0.46
ax.add_patch(Circle((cx, cy), R, facecolor="white", edgecolor=DARK, lw=0.7, zorder=3))
ax.add_patch(Polygon([(cx - 0.12 * R, cy + 0.99 * R), (cx, cy + 1.13 * R),
                      (cx + 0.12 * R, cy + 0.99 * R)], closed=False, fill=False,
                     edgecolor=DARK, lw=0.7, zorder=3))
for s in (-1, 1):
    ax.add_patch(Ellipse((cx + s * 1.04 * R, cy), 0.12 * R, 0.32 * R,
                         facecolor="white", edgecolor=DARK, lw=0.6, zorder=2.9))
comp = {"AF4", "F8", "FC2", "FC6", "Fz", "C3", "T7", "T8"}
for name, (px, py) in pos.items():
    x, y = cx + px * R * 0.9, cy + py * R * 0.9
    if name == "C4":
        ax.add_patch(Circle((x, y), 0.13 * R, facecolor=RED, edgecolor="none", zorder=5))
        ax.add_patch(Circle((x, y), 0.25 * R, facecolor=RED, alpha=0.2,
                            edgecolor="none", zorder=4))
        ax.text(x + 0.16 * R, y - 0.25 * R, "C4", fontsize=5.4, color=RED,
                fontweight="bold", zorder=6)
    elif name == "F4":
        ax.add_patch(Circle((x, y), 0.11 * R, facecolor=ORANGE, edgecolor="none", zorder=5))
        ax.text(x, y - 0.13 * R, "F4", ha="center", va="top", fontsize=5.4, color=ORANGE,
                fontweight="bold", zorder=6)
    elif name == "Cz":
        ax.add_patch(Circle((x, y), 0.06 * R, facecolor="white", edgecolor=GREY,
                            lw=0.5, zorder=5))
    else:
        fc = TEAL if name in comp else "#b9c3cc"
        ax.add_patch(Circle((x, y), 0.06 * R, facecolor=fc, edgecolor="none", zorder=5))

ymidA = yA + 12.2 + (hA - 13.8) / 2
for i in range(4):
    gap_arrow(xs[i] + w + 0.5, xs[i + 1] - 0.5, ymidA, NAVY)

# ================================================================== ROW B
row_title(75.3, "B", "Phase–amplitude coupling at C4 (primary) and F4 (secondary) (Objective 2)", TEAL)
yB, hB = 39.5, 31.5

# B1 band decomposition ---------------------------------------------
m, AREA = panel(xs[0], yB, w, hB, "B", "Band decomposition",
                "beta phase φ(t)\nhigh-gamma envelope a(t)")
t = np.linspace(0, 1, 600)
ph = 2 * np.pi * 6 * t
env = 0.5 + 0.5 * np.cos(ph)
raw = 0.12 * np.sin(ph) + 0.035 * env * np.sin(2 * np.pi * 70 * t) + 0.02 * rng.standard_normal(600)
line(m, t, 0.86 + raw, color=DARK, lw=0.5)
line(m, t, 0.52 + 0.12 * np.sin(ph), color=NAVY, lw=0.9)
g = env * np.sin(2 * np.pi * 70 * t)
line(m, t, 0.13 + 0.1 * g, color=TEAL, lw=0.4)
line(m, t, 0.13 + 0.1 * env, color=ORANGE, lw=0.8)
for v, lab, c in ((0.70, "raw", DARK), (0.35, "beta 13–30 Hz", NAVY), (0.27, "gamma 70–110 Hz", TEAL)):
    x, y = m(0.0, v)
    ax.text(x, y, lab, fontsize=4.8, color=c, va="center", zorder=5,
            bbox=dict(facecolor=ROW["B"][1], edgecolor="none", pad=0.4))

# B2 mean vector length ----------------------------------------------
m, AREA = panel(xs[1], yB, w, hB, "B", "Mean vector length",
                r"MVL = $|\langle a\,e^{i\varphi}\rangle|$")
cx, cy = m(0.5, 0.5)
R = min(AREA[2], AREA[3]) * 0.45
ax.add_patch(Circle((cx, cy), R, facecolor="white", edgecolor=DARK, lw=0.6, zorder=3))
ax.plot([cx - R, cx + R], [cy, cy], color="#cccccc", lw=0.5, zorder=3)
ax.plot([cx, cx], [cy - R, cy + R], color="#cccccc", lw=0.5, zorder=3)
phi = rng.uniform(-np.pi, np.pi, 70)
amp = 0.45 + 0.35 * np.cos(phi - 0.7) + 0.1 * rng.standard_normal(70)
ax.scatter(cx + R * amp * np.cos(phi), cy + R * amp * np.sin(phi), s=2.5,
           color=TEAL, zorder=4, lw=0)
mv = np.mean(amp * np.exp(1j * phi)) * 2.2
ax.add_patch(FancyArrowPatch((cx, cy), (cx + R * mv.real, cy + R * mv.imag),
                             arrowstyle="-|>", mutation_scale=7, color=RED,
                             lw=1.2, zorder=5))

# B3 surrogates --------------------------------------------------------
m, AREA = panel(xs[2], yB, w, hB, "B", "Surrogate normalization",
                "200 time-shift surrogates\n" r"$z$-score → MVL$_z$")
counts = np.exp(-0.5 * ((np.arange(14) - 5.5) / 2.3) ** 2)
for k, c in enumerate(counts):
    x0, y0 = m(0.05 + k * 0.05, 0.08)
    _, y1 = m(0, 0.08 + 0.75 * c)
    ax.add_patch(Rectangle((x0, y0), AREA[2] * 0.045, y1 - y0, facecolor="#b9c3cc",
                           edgecolor="white", lw=0.3, zorder=3))
line(m, [0.88, 0.88], [0.08, 0.86], color=RED, lw=1.2)
line(m, [0.02, 0.98], [0.08, 0.08], color=DARK, lw=0.5)
x, y = m(0.88, 0.92)
ax.text(x, y, "observed", fontsize=4.8, color=RED, ha="center", zorder=4)
x, y = m(0.36, 0.92)
ax.text(x, y, "surrogates", fontsize=4.8, color=GREY, ha="center", zorder=4)

# B4 comodulogram ------------------------------------------------------
m, AREA = panel(xs[3], yB, w, hB, "B", "Comodulogram",
                "δ–β and β–γ grids\nmean over the full grid")
P, A = np.meshgrid(np.linspace(13, 30, 18), np.linspace(70, 110, 21))
Z = 3.0 * np.exp(-0.5 * ((P - 26.5) / 1.8) ** 2) * np.exp(-0.5 * ((A - 84) / 14) ** 2) \
    + 1.6 * np.exp(-0.5 * ((P - 20) / 1.8) ** 2) * np.exp(-0.5 * ((A - 92) / 12) ** 2) \
    + 0.25 * rng.standard_normal(P.shape)
x0, y0 = m(0.14, 0.12)
x1, y1 = m(0.98, 1.0)
ax.imshow(Z, extent=[x0, x1, y0, y1], origin="lower", aspect="auto",
          cmap="YlOrRd", vmin=-0.8, vmax=3.6, zorder=3, interpolation="bilinear")
ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=DARK,
                       lw=0.5, zorder=4))
x, y = m(0.56, 0.0)
ax.text(x, y, "phase frequency", fontsize=4.6, ha="center", va="center", color=DARK)
x, y = m(0.05, 0.56)
ax.text(x, y, "amplitude freq.", fontsize=4.6, ha="center", va="center",
        rotation=90, color=DARK)

# B5 group statistics --------------------------------------------------
m, AREA = panel(xs[4], yB, w, hB, "B", "Group statistics",
                "Wilcoxon, rank-biserial r\nHolm, cluster permutation")
hc = 0.32 + 0.1 * rng.standard_normal(10)
off = 0.62 + 0.12 * rng.standard_normal(9)
on = off - 0.25 + 0.08 * rng.standard_normal(9)
for k in range(9):
    line(m, [0.5, 0.82], [off[k], on[k]], color="#9fb3c8", lw=0.5)
xh, yh = m(0.18 + 0.05 * rng.standard_normal(10), hc)
ax.scatter(xh, yh, s=5, color=GREY, zorder=4, lw=0)
xo, yo = m(np.full(9, 0.5), off)
ax.scatter(xo, yo, s=5, color=RED, zorder=4, lw=0)
xn, yn = m(np.full(9, 0.82), on)
ax.scatter(xn, yn, s=5, color=NAVY, zorder=4, lw=0)
for u, lab, c in ((0.18, "HC", GREY), (0.5, "OFF", RED), (0.82, "ON", NAVY)):
    x, y = m(u, -0.02)
    ax.text(x, y, lab, ha="center", va="top", fontsize=5.0, color=c,
            fontweight="bold", zorder=4)

ymidB = yB + 12.2 + (hB - 13.8) / 2
for i in range(4):
    gap_arrow(xs[i] + w + 0.5, xs[i + 1] - 0.5, ymidB, TEAL)

# ================================================================== ROW C
row_title(34.6, "C", "Control and extension analyses (tested for every coupling effect)",
          ROW["C"][0])
xc, wc = row_x(7, 1.6)
yC, hC = 1.0, 29.5
SUBF, TF = 5.3, 6.5

# C1 power and muscle
m, AREA = panel(xc[0], yC, wc, hC, "C", "Power & muscle",
                "mixed models with\npower and EMG index", TF, SUBF)
t = np.linspace(0, 1, 400)
emg = (0.035 + 0.05 * (t > 0.45) * (t < 0.8)) * rng.standard_normal(400)
line(m, t, 0.80 + emg, color=GREY, lw=0.4)
x, y = m(0.0, 0.95)
ax.text(x, y, "EMG (T7/T8)", fontsize=4.4, color=GREY, va="bottom", zorder=4)
cv = rng.uniform(0.05, 0.95, 14)
pa = 0.08 + 0.38 * cv + 0.05 * rng.standard_normal(14)
xx, yy = m(cv, pa)
ax.scatter(xx, yy, s=3.5, color=NAVY, lw=0, zorder=4)
line(m, [0.05, 0.95], [0.1, 0.42], color=ORANGE, lw=0.8)

# C2 waveform shape
m, AREA = panel(xc[1], yC, wc, hC, "C", "Waveform shape",
                "sharpness and\nrise–decay asymmetry", TF, SUBF)
t = np.linspace(0, 3, 500)
wv = np.sin(2 * np.pi * t) + 0.35 * np.sin(4 * np.pi * t + 0.6)
line(m, t / 3, 0.5 + 0.28 * wv / np.abs(wv).max(), color=NAVY, lw=0.9)
for k in range(3):
    seg = slice(k * 166, (k + 1) * 166)
    ip, it = np.argmax(wv[seg]) + k * 166, np.argmin(wv[seg]) + k * 166
    for idx, c in ((ip, ORANGE), (it, RED)):
        x, y = m(t[idx] / 3, 0.5 + 0.28 * wv[idx] / np.abs(wv).max())
        ax.scatter(x, y, s=5, color=c, zorder=5, lw=0)

# C3 estimator and reference
m, AREA = panel(xc[2], yC, wc, hC, "C", "Estimator & ref.",
                "Tort MI, normalized MVL\naverage reference", TF, SUBF)
bins = np.arange(18)
val = 1 + 0.45 * np.cos(2 * np.pi * (bins - 8.5) / 18)
val = val / val.max()
for k, vv in enumerate(val):
    x0, y0 = m(0.04 + k * 0.052, 0.06)
    _, y1 = m(0, 0.06 + 0.8 * vv)
    ax.add_patch(Rectangle((x0, y0), AREA[2] * 0.046, y1 - y0, facecolor=TEAL,
                           alpha=0.75, edgecolor="none", zorder=3))
line(m, [0.02, 0.98], [0.06, 0.06], color=DARK, lw=0.5)
x, y = m(0.5, -0.06)
ax.text(x, y, "phase bin", fontsize=4.4, ha="center", color=DARK)

# C4 reliability
m, AREA = panel(xc[3], yC, wc, hC, "C", "Reliability",
                "split-half ICC(3,1)\nsensitivity analyses", TF, SUBF)
h1 = rng.uniform(0.1, 0.9, 16)
h2 = np.clip(h1 + 0.1 * rng.standard_normal(16), 0.05, 0.95)
xx, yy = m(h1, h2)
ax.scatter(xx, yy, s=3.5, color=NAVY, lw=0, zorder=4)
line(m, [0.05, 0.95], [0.05, 0.95], color=GREY, lw=0.6, ls=(0, (2, 2)))
line(m, [0.02, 0.98], [0.02, 0.02], color=DARK, lw=0.5)
line(m, [0.02, 0.02], [0.02, 0.98], color=DARK, lw=0.5)
x, y = m(0.5, -0.07)
ax.text(x, y, "half 1", fontsize=4.4, ha="center", color=DARK)
x, y = m(-0.06, 0.5)
ax.text(x, y, "half 2", fontsize=4.4, ha="center", va="center", rotation=90, color=DARK)

# C5 region selection
m, AREA = panel(xc[4], yC, wc, hC, "C", "Region selection",
                "circular vs cross-valid.\n+ 500 null simulations", TF, SUBF)
Zn = rng.standard_normal((15, 18))
x0, y0 = m(0.04, 0.06)
x1, y1 = m(0.96, 0.98)
ax.imshow(Zn, extent=[x0, x1, y0, y1], origin="lower", aspect="auto",
          cmap="Greys", alpha=0.55, zorder=3, interpolation="nearest")
bw, bh = (x1 - x0) * 3 / 18, (y1 - y0) * 3 / 15
ax.add_patch(Rectangle((x0 + (x1 - x0) * 11 / 18, y0 + (y1 - y0) * 9 / 15), bw, bh,
                       fill=False, edgecolor=RED, lw=1.1, zorder=5))
ax.add_patch(Rectangle((x0 + (x1 - x0) * 3 / 18, y0 + (y1 - y0) * 3 / 15), bw, bh,
                       fill=False, edgecolor=TEAL, lw=1.1, ls=(0, (2, 1)), zorder=5))
ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=DARK,
                       lw=0.5, zorder=4))

# C6 nesting
m, AREA = panel(xc[5], yC, wc, hC, "C", "Nesting",
                "β–γ coupling by\nδ phase (6 bins)", TF, SUBF)
t = np.linspace(0, 1, 300)
cols = ["#d8e5ef", "#f6e3cf"]
for k in range(6):
    x0, y0 = m(k / 6, 0.05)
    ax.add_patch(Rectangle((x0, y0), AREA[2] / 6, AREA[3] * 0.9,
                           facecolor=cols[k % 2], edgecolor="none", zorder=2.5))
line(m, t, 0.55 + 0.3 * np.cos(2 * np.pi * t), color=NAVY, lw=1.0)
bt = 0.55 + 0.3 * np.cos(2 * np.pi * t) + 0.06 * np.sin(2 * np.pi * 16 * t)
line(m, t, bt, color=TEAL, lw=0.45)

# C7 clinical
m, AREA = panel(xc[6], yC, wc, hC, "C", "Clinical links",
                "ΔPAC vs ΔUPDRS-III,\nLEDD, duration", TF, SUBF)
d1 = rng.uniform(0.1, 0.9, 15)
d2 = np.clip(0.2 + 0.5 * d1 + 0.15 * rng.standard_normal(15), 0.05, 0.95)
xx, yy = m(d1, d2)
ax.scatter(xx, yy, s=3.5, color=RED, lw=0, zorder=4)
line(m, [0.02, 0.98], [0.02, 0.02], color=DARK, lw=0.5)
line(m, [0.02, 0.02], [0.02, 0.98], color=DARK, lw=0.5)
x, y = m(0.5, -0.07)
ax.text(x, y, "Δ UPDRS-III", fontsize=4.4, ha="center", color=DARK)
x, y = m(-0.06, 0.5)
ax.text(x, y, "Δ PAC", fontsize=4.4, ha="center", va="center", rotation=90, color=DARK)

ax.set_xlim(*XL)
ax.set_ylim(*YL)
ax.set_aspect("auto")
ax.axis("off")
fig.savefig("fig_pipeline_illustrated.pdf", dpi=300)
fig.savefig("fig_pipeline_illustrated.png", dpi=300)
print("Saved fig_pipeline_illustrated.pdf / .png")
