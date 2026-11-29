"""
fig_montage.py  -  Thesis Figure 3.2: 32-channel BioSemi montage with the
analysis electrodes highlighted.

Outputs: fig_montage.pdf (vector) and fig_montage.png (300 dpi).
Requires: numpy, matplotlib.   Run: python fig_montage.py

Electrode positions use the standard spherical (BESA) coordinates of the
10-20 system, shown as an azimuthal equidistant projection (as in EEGLAB):
theta = angle from the vertex (negative = left hemisphere), phi = azimuth.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Polygon
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
})
NAVY, TEAL, ORANGE, RED, PURPLE = "#1f3a5f", "#2a8c8a", "#e08a2e", "#c8382b", "#7a5195"
GREY, DARK = "#b9c3cc", "#3d3d3d"

# ---------------------------------------------------------- electrode positions
#            theta  phi
BESA = {
    "Fp1": (-92, -72), "Fp2": (92, 72),
    "AF3": (-74, -65), "AF4": (74, 65),
    "F7":  (-92, -36), "F3":  (-60, -51), "Fz": (45, 90), "F4": (60, 51), "F8": (92, 36),
    "FC5": (-72, -21), "FC1": (-32, -45), "FC2": (32, 45), "FC6": (72, 21),
    "T7":  (-92, 0),   "C3":  (-46, 0),   "Cz": (0, 0),   "C4": (46, 0),  "T8": (92, 0),
    "CP5": (-72, 21),  "CP1": (-32, 45),  "CP2": (32, -45), "CP6": (72, -21),
    "P7":  (-92, 36),  "P3":  (-60, 51),  "Pz": (45, -90), "P4": (60, -51), "P8": (92, -36),
    "PO3": (-74, 65),  "PO4": (74, -65),
    "O1":  (-92, 72),  "Oz":  (92, -90),  "O2": (92, -72),
}


def xy(theta, phi):
    r = theta / 90.0
    return r * np.cos(np.deg2rad(phi)), r * np.sin(np.deg2rad(phi))


POS = {k: xy(*v) for k, v in BESA.items()}

# ---------------------------------------------------------- electrode roles
ROLE = {"C4": "primary", "F4": "secondary",
        "AF4": "neigh", "F8": "neigh", "FC2": "neigh", "FC6": "neigh", "Fz": "neigh",
        "C3": "homol", "T7": "emg", "T8": "emg",
        "Cz": "ref", "Fp1": "excl", "Fp2": "excl"}
STYLE = {  # face, edge, size (radius), label colour, bold
    "primary":   (RED, RED, 0.060, RED, True),
    "secondary": (ORANGE, ORANGE, 0.052, ORANGE, True),
    "neigh":     (TEAL, TEAL, 0.040, TEAL, True),
    "homol":     (NAVY, NAVY, 0.040, NAVY, True),
    "emg":       (PURPLE, PURPLE, 0.040, PURPLE, True),
    "ref":       ("white", DARK, 0.034, DARK, False),
    "excl":      ("white", GREY, 0.030, "#7f8a94", False),
    "other":     (GREY, GREY, 0.030, "#55606a", False),
}

fig, ax = plt.subplots(figsize=(5.6, 6.3))
ax.set_aspect("equal")
ax.axis("off")

# ---------------------------------------------------------- head outline
HR = 1.10
ax.add_patch(Circle((0, 0), HR, facecolor="white", edgecolor=DARK, lw=1.3, zorder=1))
ax.add_patch(Polygon([(-0.13, HR * 0.993), (0, HR + 0.14), (0.13, HR * 0.993)],
                     closed=False, fill=False, edgecolor=DARK, lw=1.3, zorder=1))
for s in (-1, 1):
    ax.add_patch(Ellipse((s * (HR + 0.045), 0), 0.11, 0.36, facecolor="white",
                         edgecolor=DARK, lw=1.3, zorder=0.5))

# halo around C4
cx, cy = POS["C4"]
ax.add_patch(Circle((cx, cy), 0.13, facecolor=RED, alpha=0.15, edgecolor="none", zorder=2))

# ---------------------------------------------------------- electrodes
for name, (x, y) in POS.items():
    role = ROLE.get(name, "other")
    fc, ec, rad, lc, bold = STYLE[role]
    ax.add_patch(Circle((x, y), rad, facecolor=fc, edgecolor=ec,
                        lw=1.0 if role in ("ref", "excl") else 0, zorder=3))
    # label placement: below the dot, except on the posterior rim
    SIDE = {"O1": (-1, 0), "O2": (1, 0)}                 # beside the dot
    if name in SIDE:
        sx = SIDE[name][0]
        lx, ly, ha, va = x + sx * (rad + 0.03), y, ("right" if sx < 0 else "left"), "center"
    elif np.hypot(x, y) > 0.95 and y < -0.2:             # P7, P8, Oz: above
        lx, ly, ha, va = x, y + rad + 0.03, "center", "bottom"
    else:
        lx, ly, ha, va = x, y - (rad + 0.035), "center", "top"
    ax.text(lx, ly, name, ha=ha, va=va, fontsize=8.3 if bold else 7.3,
            color=lc, fontweight="bold" if bold else "normal", zorder=4)
    if role == "ref":
        ax.text(x, y + rad + 0.03, "ref.", ha="center", va="bottom", fontsize=6.5,
                color=DARK, style="italic", zorder=4)

# ---------------------------------------------------------- legend
handles = [
    Line2D([], [], marker="o", ls="", ms=10, mfc=RED, mec=RED, label="C4: primary electrode"),
    Line2D([], [], marker="o", ls="", ms=9, mfc=ORANGE, mec=ORANGE, label="F4: secondary electrode"),
    Line2D([], [], marker="o", ls="", ms=7, mfc=TEAL, mec=TEAL,
           label="F4 neighbours (AF4, F8, FC2, FC6, Fz)"),
    Line2D([], [], marker="o", ls="", ms=7, mfc=NAVY, mec=NAVY, label="C3: homologous left site"),
    Line2D([], [], marker="o", ls="", ms=7, mfc=PURPLE, mec=PURPLE,
           label="T7, T8: muscle-dominated sites (EMG index)"),
    Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=DARK, label="Cz: reference"),
    Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=GREY,
           label="Fp1, Fp2: excluded from channel selection"),
    Line2D([], [], marker="o", ls="", ms=6, mfc=GREY, mec=GREY, label="other electrodes"),
]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2,
          frameon=False, fontsize=7.4, handletextpad=0.3, columnspacing=1.2,
          labelspacing=0.6)

ax.set_xlim(-1.3, 1.3)
ax.set_ylim(-1.25, 1.3)
fig.savefig("fig_montage.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig("fig_montage.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
print("Saved fig_montage.pdf / .png")
