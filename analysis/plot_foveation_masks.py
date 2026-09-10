# -*- coding: utf-8 -*-
"""
Alejandro Rodriguez-Garcia 09/09/2026
    
    Foveation mask visualization for event and RGB foveation.

"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# =============================================================
# Configuration
# =============================================================

W = 128
H = 128

CX = W // 2
CY = H // 2

# Event foveation
FOV_PERCENTAGE = 0.15

# RGB foveation
SIGMA0 = 1e-8
SIGMA_MAX = 50.0

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ANALYSIS_DIR.parent

OUT_DIR = PROJECT_DIR / "out" / "foveation_masks"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 600


# =============================================================
# Event Gaussian keep-probability map
# =============================================================

def gaussian_keep_probability_map(
    cx,
    cy,
    percentage,
    H,
    W,
    eps=1e-12,
):
    sigma_y = max(
        1.0,
        float(percentage) * float(H),
    )

    sigma_x = max(
        1.0,
        float(percentage) * float(W),
    )

    X, Y = np.meshgrid(
        np.arange(W, dtype=np.float32),
        np.arange(H, dtype=np.float32),
    )

    G = np.exp(
        -0.5 * (
            ((X - cx) / (sigma_x + eps)) ** 2
            +
            ((Y - cy) / (sigma_y + eps)) ** 2
        )
    )

    return G


# =============================================================
# RGB eccentricity-dependent blur map
# =============================================================

def eccentricity_blur_map(
    cx,
    cy,
    H,
    W,
    sigma0=1e-8,
    sigma_max=50.0,
):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    r = np.sqrt(
        (xx - cx) ** 2
        +
        (yy - cy) ** 2
    )

    # Exact normalization used in foveate_blur()
    r_max = np.sqrt(
        W ** 2
        +
        H ** 2
    )

    sigma_map = (
        sigma0
        +
        (sigma_max - sigma0)
        * (r / (r_max + 1e-8))
    )

    return sigma_map


# =============================================================
# Save
# =============================================================

def save_figure(fig, name):

    for ext in ("png", "svg"):

        fig.savefig(
            OUT_DIR / f"{name}.{ext}",
            dpi=DPI if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=0.02,
        )


# =============================================================
# Main
# =============================================================

if __name__ == "__main__":

    keep_map = gaussian_keep_probability_map(
        cx=CX,
        cy=CY,
        percentage=FOV_PERCENTAGE,
        H=H,
        W=W,
    )

    blur_map = eccentricity_blur_map(
        cx=CX,
        cy=CY,
        H=H,
        W=W,
        sigma0=SIGMA0,
        sigma_max=SIGMA_MAX,
    )

    # =========================================================
    # Event probability
    # =========================================================

    fig, ax = plt.subplots(
        figsize=(3.0, 3.2)
    )

    im = ax.imshow(
        keep_map,
        cmap="magma",
        origin="upper",
        vmin=0.0,
        vmax=1.0,
        interpolation="bilinear",
    )

    ax.plot(
        CX,
        CY,
        "+",
        color="lime",
        markersize=10,
        markeredgewidth=1.5,
    )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")

    cbar = fig.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        fraction=0.06,
        pad=0.04,
        aspect=20,
    )

    cbar.set_label(
        "Event probability",
        fontsize=18,
    )

    cbar.set_ticks([
        0.0,
        0.5,
        1.0,
    ])

    cbar.ax.tick_params(
        length=0,
        pad=2,
    )

    save_figure(
        fig,
        "gaussian_keep_probability_map",
    )

    # =========================================================
    # Blur sigma
    # =========================================================

    fig2, ax2 = plt.subplots(
        figsize=(3.0, 3.2)
    )

    im2 = ax2.imshow(
        blur_map,
        cmap="bone",
        origin="upper",
        vmin=float(blur_map.min()),
        vmax=float(blur_map.max()),
        interpolation="bilinear",
    )

    ax2.plot(
        CX,
        CY,
        "+",
        color="lime",
        markersize=10,
        markeredgewidth=1.5,
    )

    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_aspect("equal")

    cbar2 = fig2.colorbar(
        im2,
        ax=ax2,
        orientation="horizontal",
        fraction=0.06,
        pad=0.04,
        aspect=20,
    )

    cbar2.set_label(
        r"Blur $\sigma$ (px)",
        fontsize=18,
    )

    # Use the ACTUAL sigma values of this map
    blur_min = float(blur_map.min())
    blur_max = float(blur_map.max())

    cbar2.set_ticks(
        np.linspace(
            blur_min,
            blur_max,
            6,
        )
    )

    cbar2.ax.tick_params(
        length=0,
        pad=2,
    )

    save_figure(
        fig2,
        "eccentricity_dependent_blur_map",
    )

    # =========================================================
    # Information
    # =========================================================

    print(
        f"Event Gaussian sigma: "
        f"{FOV_PERCENTAGE * W:.2f} px"
    )

    print(
        f"Actual blur sigma range: "
        f"{blur_min:.3f} - {blur_max:.3f} px"
    )

    print(
        f"Saved to: {OUT_DIR.resolve()}"
    )

    plt.show()