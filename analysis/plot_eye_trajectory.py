# -*- coding: utf-8 -*-
"""
Alejandro Rodriguez-Garcia 09/09/2026
    
    Plotting angular eye trajectory from pantilt trajectory file.

"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator


# =============================================================
# Configuration
# =============================================================

TRAJ_PATH = Path(
    r"H:\Desktop\Github\ActiveVisSim\out\example\obj_00011\rot_el+030.0_az+315.0\DEBUG\traj_pantilt.dat"
)

DEBUG_DIR = TRAJ_PATH.parent

# First fixation outputs
OUT_FIRST_FIXATION_PNG = DEBUG_DIR / "first_fixation_trajectory.png"
OUT_FIRST_FIXATION_SVG = DEBUG_DIR / "first_fixation_trajectory.svg"

# Eye position vs time outputs
OUT_TIME_PNG = DEBUG_DIR / "eye_position_vs_time.png"
OUT_TIME_SVG = DEBUG_DIR / "eye_position_vs_time.svg"

# Duration of the first fixation [s].
FIRST_FIXATION_S = 0.1

# Raster output resolution
DPI = 600


# =============================================================
# Load trajectory
# =============================================================

data = np.genfromtxt(
    TRAJ_PATH,
    names=True,
    dtype=np.float64,
)

data = np.atleast_1d(data)

t_s = data["t_us"] * 1e-6
pan = data["pan_arcmin"]
tilt = data["tilt_arcmin"]

print(f"Loaded: {TRAJ_PATH}")
print(f"Samples: {len(data)}")
print(f"Duration: {t_s[-1]:.3f} s")

print(
    f"Pan range : "
    f"{pan.min():.6g} to {pan.max():.6g} arcmin"
)

print(
    f"Tilt range: "
    f"{tilt.min():.6g} to {tilt.max():.6g} arcmin"
)


# =============================================================
# Helper: coloured trajectory
# =============================================================

def make_coloured_line(
    ax,
    x,
    y,
    t,
    linewidth=1.6,
):
    """
    Plot a trajectory whose colour encodes time.
    """

    points = np.column_stack(
        (x, y)
    )

    segments = np.stack(
        [
            points[:-1],
            points[1:],
        ],
        axis=1,
    )

    lc = LineCollection(
        segments,
        cmap="viridis",
        linewidth=linewidth,
    )

    lc.set_array(
        t[:-1]
    )

    ax.add_collection(
        lc
    )

    return lc


# =============================================================
# FIGURE 1
# First-fixation angular trajectory only
# =============================================================

first_mask = t_s <= FIRST_FIXATION_S

if np.count_nonzero(first_mask) >= 2:

    pan_first = pan[first_mask]
    tilt_first = tilt[first_mask]
    t_first = t_s[first_mask]

    print(
        f"First fixation samples: "
        f"{len(t_first)}"
    )

    print(
        f"First fixation Pan range : "
        f"{pan_first.min():.6g} to "
        f"{pan_first.max():.6g} arcmin"
    )

    print(
        f"First fixation Tilt range: "
        f"{tilt_first.min():.6g} to "
        f"{tilt_first.max():.6g} arcmin"
    )

    # ---------------------------------------------------------
    # Figure
    # ---------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(3.2, 3.2)
    )

    lc = make_coloured_line(
        ax,
        pan_first,
        tilt_first,
        t_first,
        linewidth=1.6,
    )

    lc.set_clim(
        t_first.min(),
        t_first.max(),
    )

    # ---------------------------------------------------------
    # Axis ranges
    # ---------------------------------------------------------

    pan_range = max(
        np.ptp(pan_first),
        1e-12,
    )

    tilt_range = max(
        np.ptp(tilt_first),
        1e-12,
    )

    pan_margin = 0.10 * pan_range
    tilt_margin = 0.10 * tilt_range

    ax.set_xlim(
        pan_first.min() - pan_margin,
        pan_first.max() + pan_margin,
    )

    ax.set_ylim(
        tilt_first.min() - tilt_margin,
        tilt_first.max() + tilt_margin,
    )

    # ---------------------------------------------------------
    # Labels
    # ---------------------------------------------------------

    ax.set_xlabel(
        "Pan [H] (arcmin)"
    )

    ax.set_ylabel(
        "Tilt [V] (arcmin)"
    )

    # Square plotting box, but independent x/y scaling.
    ax.set_box_aspect(1)

    # ---------------------------------------------------------
    # Tick formatting
    # ---------------------------------------------------------

    ax.xaxis.set_major_locator(
        MaxNLocator(nbins=5)
    )

    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=5)
    )

    ax.ticklabel_format(
        axis="x",
        style="sci",
        scilimits=(-2, 2),
        useOffset=False,
    )

    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(-2, 2),
        useOffset=False,
    )

    ax.tick_params(
        direction="out"
    )

    # ---------------------------------------------------------
    # Box on
    # ---------------------------------------------------------

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)

    # ---------------------------------------------------------
    # Time colourbar
    # ---------------------------------------------------------

    cbar = fig.colorbar(
        lc,
        ax=ax,
        orientation="horizontal",
        pad=0.18,
        fraction=0.055,
    )

    cbar.set_label(
        "Time (ms)"
    )

    ticks_s = np.linspace(
        t_first.min(),
        t_first.max(),
        6,
    )

    cbar.set_ticks(ticks_s)

    cbar.set_ticklabels(
        [f"{t * 1000:.0f}" for t in ticks_s]
    )

    # ---------------------------------------------------------
    # Save PNG
    # ---------------------------------------------------------

    fig.savefig(
        OUT_FIRST_FIXATION_PNG,
        dpi=DPI,
        bbox_inches="tight",
    )

    # ---------------------------------------------------------
    # Save SVG
    # ---------------------------------------------------------

    fig.savefig(
        OUT_FIRST_FIXATION_SVG,
        bbox_inches="tight",
    )

    plt.close(fig)

else:

    print(
        f"WARNING: insufficient samples in first "
        f"{FIRST_FIXATION_S:.3f} s."
    )


# =============================================================
# FIGURE 2
# Angular eye position versus time
# =============================================================

fig, ax = plt.subplots(
    figsize=(3.2, 3.2)
)


# -------------------------------------------------------------
# Trajectories
# -------------------------------------------------------------

ax.plot(
    t_s,
    tilt,
    linewidth=1.6,
    color="navy",
    label="Tilt [V]",
)

ax.plot(
    t_s,
    pan,
    linewidth=1.6,
    color="orangered",
    label="Pan [H]",
)


# -------------------------------------------------------------
# Labels
# -------------------------------------------------------------

ax.set_xlabel(
    "Time (s)"
)

ax.set_ylabel(
    "Position (arcmin)"
)


# -------------------------------------------------------------
# Square plotting box
# -------------------------------------------------------------

ax.set_box_aspect(1)


# -------------------------------------------------------------
# Box on
# -------------------------------------------------------------

for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(0.8)


# -------------------------------------------------------------
# Ticks
# -------------------------------------------------------------

ax.tick_params(
    direction="out"
)

ax.xaxis.set_major_locator(
    MaxNLocator(nbins=6)
)

ax.yaxis.set_major_locator(
    MaxNLocator(nbins=6)
)


# -------------------------------------------------------------
# Legend
# -------------------------------------------------------------

ax.legend(
    frameon=False,
    loc="best",
)


# -------------------------------------------------------------
# Layout
# -------------------------------------------------------------

fig.tight_layout()


# -------------------------------------------------------------
# Save PNG
# -------------------------------------------------------------

fig.savefig(
    OUT_TIME_PNG,
    dpi=DPI,
    bbox_inches="tight",
)


# -------------------------------------------------------------
# Save SVG
# -------------------------------------------------------------

fig.savefig(
    OUT_TIME_SVG,
    bbox_inches="tight",
)

plt.close(fig)


# =============================================================
# Done
# =============================================================

print()
print("Saved figures:")
print(f"  {OUT_FIRST_FIXATION_PNG}")
print(f"  {OUT_FIRST_FIXATION_SVG}")
print(f"  {OUT_TIME_PNG}")
print(f"  {OUT_TIME_SVG}")