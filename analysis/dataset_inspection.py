# -*- coding: utf-8 -*-
"""
Alejandro Rodriguez-Garcia 09/09/2026
    
    Example of consecutive foveations and the saccadic action linking them.

"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# ============================================================
# Project paths
# ============================================================

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ANALYSIS_DIR.parent

DPI = 600


# ============================================================
# Helpers
# ============================================================

def load_images(roi_dir):

    roi_dir = Path(roi_dir)

    files = sorted(
        [
            p
            for p in roi_dir.iterdir()
            if p.suffix.lower() in {
                ".png",
                ".jpg",
                ".jpeg",
                ".bmp",
                ".tif",
                ".tiff",
            }
        ]
    )

    if len(files) == 0:
        raise RuntimeError(
            f"No images found in:\n{roi_dir}"
        )

    return files


def load_saccades_dxdy(saccades_path):

    saccades_path = Path(saccades_path)

    df = pd.read_csv(
        saccades_path,
        sep=r"\s+",
        engine="python",
    )

    required = {
        "t_us",
        "dx_px",
        "dy_px",
    }

    missing = required.difference(
        df.columns
    )

    if missing:
        raise ValueError(
            f"Missing columns in {saccades_path}: {missing}\n"
            f"Found: {list(df.columns)}"
        )

    df = df[
        [
            "t_us",
            "dx_px",
            "dy_px",
        ]
    ].copy()

    for col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    df = (
        df
        .dropna()
        .reset_index(drop=True)
    )

    return df


def get_object_id(object_dir):

    """
    Extract obj_XXXXX from an object path.

    Example:
        .../sweep_00000/obj_00011/rot_el+030.0_az+315.0

    returns:
        obj_00011
    """

    object_dir = Path(
        object_dir
    )

    for part in reversed(
        object_dir.parts
    ):

        if part.startswith("obj_"):
            return part

    return object_dir.name


# ============================================================
# Plot helpers
# ============================================================

def draw_action_on_image(
    ax,
    img,
    dx,
    dy,
):

    """
    Action convention:

        +dx = right
        -dx = left
        +dy = up
        -dy = down

    Image coordinates:

        +x = right
        +y = down

    Therefore:

        image_dx = dx
        image_dy = -dy
    """

    H, W = img.shape[:2]

    cx = W // 2
    cy = H // 2

    target_x = cx + dx
    target_y = cy - dy

    # --------------------------------------------------------
    # Image
    # --------------------------------------------------------

    ax.imshow(
        img
    )

    # --------------------------------------------------------
    # Saccade vector
    # --------------------------------------------------------

    # ax.annotate(
    #     "",
    #     xy=(
    #         target_x,
    #         target_y,
    #     ),
    #     xytext=(
    #         cx,
    #         cy,
    #     ),
    #     arrowprops=dict(
    #         arrowstyle="-|>",
    #         color="#18A999",
    #         linewidth=2.4,
    #         mutation_scale=16,
    #         shrinkA=0,
    #         shrinkB=0,
    #     ),
    #     zorder=4,
    # )

    # --------------------------------------------------------
    # Retinal centre
    # --------------------------------------------------------

    ax.plot(
        cx,
        cy,
        "+",
        color="lime",
        markersize=12,
        markeredgewidth=2.0,
        zorder=5,
    )

    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    # ax.scatter(
    #     target_x,
    #     target_y,
    #     s=40,
    #     facecolor="#F2C14E",
    #     edgecolor="black",
    #     linewidth=0.6,
    #     zorder=5,
    # )

    ax.set_xlim(
        0,
        W,
    )

    ax.set_ylim(
        H,
        0,
    )

    ax.axis(
        "off"
    )


def draw_center_on_image(
    ax,
    img,
):

    H, W = img.shape[:2]

    cx = W // 2
    cy = H // 2

    ax.imshow(
        img
    )

    ax.plot(
        cx,
        cy,
        "+",
        color="lime",
        markersize=12,
        markeredgewidth=2.0,
        zorder=5,
    )

    ax.set_xlim(
        0,
        W,
    )

    ax.set_ylim(
        H,
        0,
    )

    ax.axis(
        "off"
    )


def draw_cartesian_action(
    ax,
    dx,
    dy,
    limit,
):

    """
    Direct representation of saccades_dxdy.dat.

        +dx = right
        +dy = up
    """

    # --------------------------------------------------------
    # Cartesian axes
    # --------------------------------------------------------

    ax.axhline(
        0,
        color="0.78",
        linewidth=0.8,
        zorder=0,
    )

    ax.axvline(
        0,
        color="0.78",
        linewidth=0.8,
        zorder=0,
    )

    # --------------------------------------------------------
    # Action vector
    # --------------------------------------------------------

    ax.annotate(
        "",
        xy=(
            dx,
            dy,
        ),
        xytext=(
            0,
            0,
        ),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#18A999",
            linewidth=2.4,
            mutation_scale=16,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=3,
    )

    # --------------------------------------------------------
    # Origin
    # --------------------------------------------------------

    ax.scatter(
        0,
        0,
        s=30,
        facecolor="white",
        edgecolor="black",
        linewidth=0.8,
        zorder=4,
    )

    # --------------------------------------------------------
    # Endpoint
    # --------------------------------------------------------

    ax.scatter(
        dx,
        dy,
        s=40,
        facecolor="#F2C14E",
        edgecolor="black",
        linewidth=0.6,
        zorder=4,
    )

    # --------------------------------------------------------
    # Axes
    # --------------------------------------------------------

    ax.set_xlim(
        -limit,
        limit,
    )

    ax.set_ylim(
        -limit,
        limit,
    )

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.set_xlabel(
        r"$\Delta x$ (px)",
        fontsize=18,
    )

    ax.set_ylabel(
        r"$\Delta y$ (px)",
        fontsize=18,
    )

    ax.tick_params(
        labelsize=10,
        length=2,
    )

    ax.spines[
        "top"
    ].set_visible(
        False
    )

    ax.spines[
        "right"
    ].set_visible(
        False
    )


# ============================================================
# Main plotting function
# ============================================================

def plot_roi_roi_saccade_in(
    roi_files,
    saccades,
    out_dir,
    roi_start=0,
    roi_end=3,
):

    if roi_end <= roi_start:

        raise ValueError(
            "roi_end must be greater than roi_start."
        )

    if roi_end >= len(
        roi_files
    ):

        raise ValueError(
            f"roi_end={roi_end} but only "
            f"{len(roi_files)} ROI images exist."
        )

    if roi_end > len(
        saccades
    ):

        raise ValueError(
            f"roi_end={roi_end} but only "
            f"{len(saccades)} saccades exist."
        )

    n_show = (
        roi_end
        - roi_start
    )

    # ========================================================
    # Common Cartesian scale
    # ========================================================

    selected = saccades.iloc[
        roi_start:roi_end
    ]

    max_action = max(
        64.0,
        float(
            np.abs(
                selected[
                    [
                        "dx_px",
                        "dy_px",
                    ]
                ].to_numpy()
            ).max()
        ),
    )

    limit = (
        1.15
        * max_action
    )

    # ========================================================
    # Figure
    #
    # Each COLUMN is one transition:
    #
    #       t -> t+1        t+1 -> t+2       ...
    #
    #       s_{t+1}         s_{t+2}
    #
    #       s_t             s_{t+1}
    #
    #       a_{t,t+1}       a_{t+1,t+2}
    #
    # ========================================================

    fig, axes = plt.subplots(
        3,
        n_show,
        figsize=(
            3.8 * n_show,
            9.0,
        ),
        squeeze=False,
    )

    # ========================================================
    # Transitions
    # ========================================================

    for i, t in enumerate(
        range(
            roi_start,
            roi_end,
        )
    ):

        # ----------------------------------------------------
        # Load s_t
        # ----------------------------------------------------

        with Image.open(
            roi_files[t]
        ) as img:

            roi_t = img.convert(
                "RGB"
            )

        # ----------------------------------------------------
        # Load s_{t+1}
        # ----------------------------------------------------

        with Image.open(
            roi_files[t + 1]
        ) as img:

            roi_tp1 = img.convert(
                "RGB"
            )

        img_t = np.asarray(
            roi_t
        )

        img_tp1 = np.asarray(
            roi_tp1
        )

        # ----------------------------------------------------
        # Load a_{t,t+1}
        # ----------------------------------------------------

        row = saccades.iloc[
            t
        ]

        time_us = float(
            row[
                "t_us"
            ]
        )

        dx = float(
            row[
                "dx_px"
            ]
        )

        dy = float(
            row[
                "dy_px"
            ]
        )

        print(
            f"ROI[{t}] -> ROI[{t + 1}] | "
            f"t={time_us:.0f} us | "
            f"dx={dx:+.1f}, "
            f"dy={dy:+.1f}"
        )

        # ====================================================
        # ROW 1: s_{t+1}
        # ====================================================

        ax = axes[
            0,
            i,
        ]

        draw_center_on_image(
            ax,
            img_tp1,
        )

        # ax.set_title(
        #     rf"$s_{{{t + 1}}}$",
        #     fontsize=16,
        #     pad=6,
        # )

        # ====================================================
        # ROW 2: s_t
        # ====================================================

        ax = axes[
            1,
            i,
        ]

        draw_action_on_image(
            ax,
            img_t,
            dx,
            dy,
        )

        # ax.set_title(
        #     rf"$s_{{{t}}}$",
        #     fontsize=16,
        #     pad=6,
        # )

        # ====================================================
        # ROW 3: a_{t,t+1}
        # ====================================================

        ax = axes[
            2,
            i,
        ]

        draw_cartesian_action(
            ax,
            dx,
            dy,
            limit=limit,
        )

        # ax.set_title(
        #     rf"$a_{{{t},{t + 1}}}$",
        #     fontsize=16,
        #     pad=6,
        # )

    # ========================================================
    # Layout
    # ========================================================

    fig.tight_layout(
        h_pad=1.0,
        w_pad=1.2,
    )

    # ========================================================
    # Output
    # ========================================================

    out_dir = Path(
        out_dir
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure_name = (
        f"roi_{roi_start:03d}_{roi_end:03d}"
        f"_saccade_inspection"
    )

    out_png = (
        out_dir
        / f"{figure_name}.png"
    )

    out_svg = (
        out_dir
        / f"{figure_name}.svg"
    )

    fig.savefig(
        out_png,
        dpi=DPI,
        bbox_inches="tight",
    )

    fig.savefig(
        out_svg,
        bbox_inches="tight",
    )

    print()
    print(
        f"Saved: {out_png}"
    )
    print(
        f"Saved: {out_svg}"
    )

    plt.show()

    plt.close(
        fig
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # Dataset input
    #
    # Absolute input path is fine.
    # ========================================================

    # OBJECT_DIR = Path(
    #     r"E:\datasets\fovDataset\FOVEA-4K\sweep_00000"
    #     r"\obj_00011"
    #     r"\rot_el+30.0_az+315.0"
    # )

    OBJECT_DIR = Path(
        r"H:\Desktop\Github\ActiveVisSim\out\example"
        r"\obj_00011"
        r"\rot_el+030.0_az+315.0"
    )

    ROI_DIR = (
        OBJECT_DIR
        / "RGB"
        / "fov_blur"
        # / "EVENTS"
        # / "fov_events"
        
    )

    SACCADES_PATH = (
        OBJECT_DIR
        / "saccades_dxdy.dat"
    )

    roi_start = 0
    roi_end = 3

    # ========================================================
    # Output
    #
    # ========================================================

    OBJECT_ID = get_object_id(
        OBJECT_DIR
    )

    OUT_DIR = (
        PROJECT_DIR
        / "out"
        / "dataset_inspection"
        / OBJECT_ID
    )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Load
    # ========================================================

    roi_files = load_images(
        ROI_DIR
    )

    saccades = load_saccades_dxdy(
        SACCADES_PATH
    )

    # ========================================================
    # Information
    # ========================================================

    print()
    print("=" * 70)
    print("DIRECT DATASET INSPECTION")
    print("=" * 70)

    print(
        f"Object dir = {OBJECT_DIR}"
    )

    print(
        f"ROI dir    = {ROI_DIR}"
    )

    print(
        f"Saccades   = {SACCADES_PATH}"
    )

    print(
        f"N ROI      = {len(roi_files)}"
    )

    print(
        f"N saccades = {len(saccades)}"
    )

    print(
        f"ROI range  = "
        f"{roi_start} -> {roi_end}"
    )

    print(
        f"Output dir = {OUT_DIR}"
    )

    print("=" * 70)
    print()

    # ========================================================
    # Plot
    # ========================================================

    plot_roi_roi_saccade_in(
        roi_files=roi_files,
        saccades=saccades,
        out_dir=OUT_DIR,
        roi_start=roi_start,
        roi_end=roi_end,
    )