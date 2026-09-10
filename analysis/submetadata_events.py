# -*- coding: utf-8 -*-
"""
Validate FOVEA-4K metadata and identify objects with abnormally sparse event data.

The script performs two checks:
1. Structural completeness: expected saccades and image files exist.
2. Event-density completeness: the mean number of events per foveated event
   window is at least EVENT_THRESHOLD_FRACTION times the median object mean.

The dataset root is fixed in DATA_ROOT. The script does not delete or modify
dataset folders. It reads the dataset metadata.csv and writes analysis outputs to:

    out/submetadata_events/

Input:
- metadata_00000_04000.csv: the original metadata file.

Outputs:
- metadata.csv: all input rows with updated validation status and event statistics.
- object_event_stats.csv: one diagnostic row per structurally complete object.
- event_activity_distribution.{png,pdf,svg}: event-density diagnostic figure.
"""

import argparse
import csv
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
DATA_ROOT = Path(
    r"C:\Users\c3055922\Documents\DATASETS\FOVEA-4K\sweep_00000"
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "out" / "submetadata_events"

METADATA_IN = DATA_ROOT / "metadata_00000_04000.csv"
METADATA_OUT = OUTPUT_DIR / "metadata.csv"
OBJECT_STATS_OUT = OUTPUT_DIR / "object_event_stats.csv"
PLOT_OUTPUT_BASE = OUTPUT_DIR / "event_activity_distribution"

N_EXPECTED_FRAMES = 126
EVENT_THRESHOLD_FRACTION = 0.05
EVENT_REL_DIR = Path("EVENTS") / "fov_events"
EVENT_GLOB = "ev_fov_*.dat"

REQUIRED_ROI_DIRS = [
    Path("RGB") / "crops",
    Path("RGB") / "fov_black",
    Path("RGB") / "fov_blur",
    Path("LUM") / "crops",
    Path("LUM") / "fov_black",
    Path("LUM") / "fov_blur",
    Path("EVENTS") / "crops",
    Path("EVENTS") / "fov_events",
]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_MAX_WORKERS = min(32, (os.cpu_count() or 4) * 4)


# -----------------------------------------------------------------------------
# Plot aesthetics
# -----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.top": False,
    "ytick.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# -----------------------------------------------------------------------------
# Metadata parsing
# -----------------------------------------------------------------------------
def read_metadata(path: Path) -> pd.DataFrame:
    """Read the dataset's whole-row-quoted CSV and normalise residual quotes."""
    df = pd.read_csv(path, encoding="utf-8-sig", quoting=csv.QUOTE_NONE)
    df.columns = [str(column).strip().strip('"') for column in df.columns]

    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].astype(str).str.strip().str.strip('"')
        df.loc[df[column].eq("nan"), column] = ""

    required = {"object_id", "view_id"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"{path.name} must contain columns: {', '.join(sorted(missing))}"
        )
    return df


# -----------------------------------------------------------------------------
# Structural checks
# -----------------------------------------------------------------------------
def has_subfolders(folder: Path) -> bool:
    try:
        with os.scandir(folder) as iterator:
            return any(entry.is_dir() for entry in iterator)
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return False


def count_images(folder: Path) -> int:
    try:
        with os.scandir(folder) as iterator:
            return sum(
                1
                for entry in iterator
                if entry.is_file()
                and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTS
            )
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return 0


def count_valid_saccades(path: Path) -> int:
    """
    Mirror FOVEvent._load_fixations() filtering for saccades.dat:
    retain all rows with finite dx_px/dy_px values, including zero displacement.
    """
    try:
        handle = open(path, "r", encoding="utf-8", errors="replace")
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return 0

    with handle:
        header = [str(column).strip().lower() for column in handle.readline().split()]
        if "dx_px" not in header or "dy_px" not in header:
            return 0

        index_x = header.index("dx_px")
        index_y = header.index("dy_px")
        minimum_length = max(index_x, index_y) + 1

        count = 0
        for line in handle:
            parts = line.split()
            if len(parts) < minimum_length:
                continue
            try:
                dx = float(parts[index_x])
                dy = float(parts[index_y])
            except ValueError:
                continue
            if not (math.isfinite(dx) and math.isfinite(dy)):
                continue
            
            count += 1

    return count


def structural_view_check(view_dir: Path) -> Tuple[bool, str]:
    if not view_dir.is_dir():
        return False, "missing_view_dir"

    n_saccades = count_valid_saccades(view_dir / "saccades.dat")
    if n_saccades < N_EXPECTED_FRAMES:
        return False, f"saccades has {n_saccades}/{N_EXPECTED_FRAMES}"

    for relative_dir in REQUIRED_ROI_DIRS:
        n_images = count_images(view_dir / relative_dir)
        if n_images < N_EXPECTED_FRAMES:
            return False, (
                f"{relative_dir.as_posix()} has "
                f"{n_images}/{N_EXPECTED_FRAMES} images"
            )

    return True, "ok"


# -----------------------------------------------------------------------------
# Binary event counting
# -----------------------------------------------------------------------------
def count_dat_events(path: Path) -> int:
    """
    Count events in one FoveateDB binary .dat file without decoding all events.

    The file begins with text lines prefixed by '%'. The next two bytes encode
    the event-record width in big-endian order (8 bytes in the supplied data).
    The remaining payload consists of fixed-width event records.
    """
    try:
        with path.open("rb") as handle:
            while True:
                position = handle.tell()
                line = handle.readline()
                if line == b"":
                    raise ValueError("missing binary payload")
                if not line.startswith(b"%"):
                    handle.seek(position)
                    break

            record_size_raw = handle.read(2)
            if len(record_size_raw) != 2:
                raise ValueError("missing event-record size")

            record_size = int.from_bytes(record_size_raw, byteorder="big")
            if record_size <= 0 or record_size > 64:
                raise ValueError(f"invalid event-record size: {record_size}")

            payload_start = handle.tell()
            file_size = path.stat().st_size
            payload_bytes = file_size - payload_start

            if payload_bytes < 0 or payload_bytes % record_size != 0:
                raise ValueError(
                    f"payload has {payload_bytes} bytes, not divisible by "
                    f"record size {record_size}"
                )

            return payload_bytes // record_size
    except (FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        raise ValueError(str(exc)) from exc


def event_window_stats(
    view_dir: Path,
    expected_windows: int = N_EXPECTED_FRAMES,
) -> Tuple[bool, str, Dict[str, float]]:
    """Compute event counts across the foveated event windows of one view."""
    event_dir = view_dir / EVENT_REL_DIR
    event_files = sorted(event_dir.glob(EVENT_GLOB))

    if len(event_files) < expected_windows:
        return False, (
            f"{EVENT_REL_DIR.as_posix()} has "
            f"{len(event_files)}/{expected_windows} event .dat files"
        ), {}

    # Match the 126 windows used by the dataset configuration. Extra files are
    # ignored deliberately rather than changing the metric between objects.
    event_files = event_files[:expected_windows]

    try:
        counts = np.asarray([count_dat_events(path) for path in event_files], dtype=np.int64)
    except ValueError as exc:
        return False, f"invalid event file: {exc}", {}

    stats = {
        "event_windows": int(counts.size),
        "event_total": int(counts.sum()),
        "event_mean_per_window": float(counts.mean()),
        "event_median_per_window": float(np.median(counts)),
        "event_min_per_window": int(counts.min()),
        "event_max_per_window": int(counts.max()),
        "event_zero_windows": int(np.count_nonzero(counts == 0)),
        "event_zero_fraction": float(np.mean(counts == 0)),
    }
    return True, "ok", stats


def check_row(
    data_root: Path,
    object_id: str,
    view_id: str,
    object_has_views: bool,
) -> Dict[str, object]:
    if not object_has_views:
        return {
            "status": "failed_empty",
            "reason": "object directory missing or contains no views",
        }

    view_dir = data_root / object_id / view_id
    complete, reason = structural_view_check(view_dir)
    if not complete:
        return {"status": "failed_mid", "reason": reason}

    event_ok, event_reason, event_stats = event_window_stats(view_dir)
    if not event_ok:
        return {"status": "failed_mid", "reason": event_reason}

    return {"status": "ok", "reason": "ok", **event_stats}


# -----------------------------------------------------------------------------
# Object-level filtering
# -----------------------------------------------------------------------------
def build_object_statistics(
    df: pd.DataFrame,
    threshold_fraction: float,
) -> Tuple[pd.DataFrame, float, float, set]:
    """
    Aggregate event counts per object and identify objects below the threshold.

    Objects with any structurally failed row are not used to estimate the event
    median and are not retained in the trimmed metadata.
    """
    grouped_status = df.groupby("object_id", sort=False)["status"]
    structurally_complete = grouped_status.apply(lambda values: bool((values == "ok").all()))
    complete_objects = set(structurally_complete[structurally_complete].index)

    complete_rows = df[df["object_id"].isin(complete_objects)].copy()
    if complete_rows.empty:
        raise RuntimeError("No structurally complete objects were found.")

    object_stats = (
        complete_rows.groupby("object_id", sort=False)
        .agg(
            object_event_total=("event_total", "sum"),
            object_event_windows=("event_windows", "sum"),
            object_zero_windows=("event_zero_windows", "sum"),
        )
        .reset_index()
    )
    object_stats["object_mean_events_per_window"] = (
        object_stats["object_event_total"] / object_stats["object_event_windows"]
    )
    object_stats["object_zero_window_fraction"] = (
        object_stats["object_zero_windows"] / object_stats["object_event_windows"]
    )

    global_median = float(object_stats["object_mean_events_per_window"].median())
    if not math.isfinite(global_median) or global_median <= 0:
        raise RuntimeError(
            "The median object event count is zero or invalid. The proposed "
            "relative threshold cannot be estimated reliably."
        )

    threshold = threshold_fraction * global_median
    object_stats["event_median_reference"] = global_median
    object_stats["event_threshold"] = threshold
    object_stats["fraction_of_global_median"] = (
        object_stats["object_mean_events_per_window"] / global_median
    )
    object_stats["keep_event_density"] = (
        object_stats["object_mean_events_per_window"] >= threshold
    )

    low_event_objects = set(
        object_stats.loc[~object_stats["keep_event_density"], "object_id"]
    )
    return object_stats, global_median, threshold, low_event_objects


# -----------------------------------------------------------------------------
# Diagnostic plot
# -----------------------------------------------------------------------------
def plot_event_activity_distribution(
    object_stats: pd.DataFrame,
    global_median: float,
    threshold: float,
    threshold_fraction: float,
    retained_objects: set,
    output_base: Path,
) -> None:
    """Plot object-level mean event activity and save PNG, PDF, and SVG."""

    values = object_stats["object_mean_events_per_window"].to_numpy(dtype=float)
    positive_values = values[np.isfinite(values) & (values > 0)]

    if positive_values.size == 0:
        raise RuntimeError(
            "No positive object event means are available for plotting."
        )

    plotted_minimum = min(float(positive_values.min()), threshold)
    plotted_maximum = max(float(positive_values.max()), global_median)

    lower = 10 ** np.floor(np.log10(plotted_minimum))
    upper = 10 ** np.ceil(np.log10(plotted_maximum))

    if lower == upper:
        lower /= 10.0
        upper *= 10.0

    bins = np.logspace(
        np.log10(lower),
        np.log10(upper),
        60,
    )

    # Compact single-column-style figure suitable for paper panels.
    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    ax.hist(
        positive_values,
        bins=bins,
        color="0.45",
        edgecolor="none",
        linewidth=0,
        zorder=2,
    )

    ax.set_xscale("log")

    # Shade the low-event region excluded by the selected threshold.
    ax.axvspan(
        lower,
        threshold,
        color="0.90",
        zorder=0,
    )

    ax.axvline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=1.2,
        zorder=3,
    )

    ax.axvline(
        global_median,
        color="0.35",
        linestyle=":",
        linewidth=1.0,
        zorder=3,
    )

    ax.set_xlabel("Mean events per temporal window")
    ax.set_ylabel("Number of objects")

    ax.text(
        0.04,
        0.95,
        (
            f"{threshold_fraction:g} × median\n"
            f"({threshold:.1f} events/window)"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )

    ax.text(
        0.97,
        0.95,
        f"Retained: {len(retained_objects):,}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        which="both",
        direction="out",
        top=False,
        right=False,
    )

    fig.tight_layout(pad=0.6)

    output_base.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_base.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
    )

    fig.savefig(
        output_base.with_suffix(".pdf"),
        bbox_inches="tight",
    )

    fig.savefig(
        output_base.with_suffix(".svg"),
        bbox_inches="tight",
    )

    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate FOVEA-4K metadata and identify low-event objects."
        )
    )

    parser.add_argument(
        "--event-threshold-fraction",
        type=float,
        default=EVENT_THRESHOLD_FRACTION,
        help=(
            "Minimum fraction of the global median mean event count "
            "(default: 0.05)."
        ),
    )

    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Maximum number of parallel filesystem-check workers.",
    )

    args = parser.parse_args()

    if not (0 < args.event_threshold_fraction < 1):
        raise ValueError(
            "--event-threshold-fraction must be between 0 and 1."
        )

    if args.max_workers < 1:
        raise ValueError(
            "--max-workers must be at least 1."
        )

    data_root = DATA_ROOT.resolve()
    metadata_in = METADATA_IN
    metadata_out = METADATA_OUT
    object_stats_out = OBJECT_STATS_OUT
    plot_output_base = PLOT_OUTPUT_BASE

    if not data_root.is_dir():
        raise FileNotFoundError(
            f"Dataset root not found:\n{data_root}"
        )

    if not metadata_in.is_file():
        raise FileNotFoundError(
            f"Input metadata not found:\n{metadata_in}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # Load input metadata
    # -------------------------------------------------------------------------
    df = read_metadata(metadata_in)

    object_ids = df["object_id"].astype(str).tolist()
    view_ids = df["view_id"].astype(str).tolist()

    # -------------------------------------------------------------------------
    # Row-level structural and event checks
    # -------------------------------------------------------------------------
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        unique_objects = list(dict.fromkeys(object_ids))

        object_has_views = dict(
            zip(
                unique_objects,
                pool.map(
                    lambda object_id: has_subfolders(
                        data_root / object_id
                    ),
                    unique_objects,
                ),
            )
        )

        results = list(
            pool.map(
                lambda pair: check_row(
                    data_root,
                    pair[0],
                    pair[1],
                    object_has_views[pair[0]],
                ),
                zip(object_ids, view_ids),
            )
        )

    # Replace/update validation columns in the input metadata.
    # Existing columns such as status/reason are intentionally overwritten
    # by the newly computed QC results.
    result_df = pd.DataFrame(results)

    for column in result_df.columns:
        df[column] = result_df[column].values

    # -------------------------------------------------------------------------
    # Object-level event-density statistics
    # -------------------------------------------------------------------------
    (
        object_stats,
        global_median,
        threshold,
        low_event_objects,
    ) = build_object_statistics(
        df,
        threshold_fraction=args.event_threshold_fraction,
    )

    # Mark structurally valid objects below the event-density threshold.
    low_mask = (
        df["object_id"].isin(low_event_objects)
        & df["status"].eq("ok")
    )

    df.loc[
        low_mask,
        "status",
    ] = "failed_low_events"

    df.loc[
        low_mask,
        "reason",
    ] = (
        "object mean event count below "
        f"{args.event_threshold_fraction:.1%} of global median"
    )

    # Add object-level diagnostics to every corresponding metadata row.
    object_mean_map = object_stats.set_index("object_id")[
        "object_mean_events_per_window"
    ]

    df["object_mean_events_per_window"] = (
        df["object_id"].map(object_mean_map)
    )

    df["event_median_reference"] = global_median
    df["event_threshold"] = threshold

    # An object is retained only when every row/view remains valid.
    final_object_ok = df.groupby("object_id")["status"].apply(
        lambda values: bool((values == "ok").all())
    )

    retained_objects = set(
        final_object_ok[final_object_ok].index
    )

    object_stats["retained"] = (
        object_stats["object_id"].isin(retained_objects)
    )

    object_stats = object_stats.sort_values(
        "object_mean_events_per_window",
        ascending=True,
    )

    # -------------------------------------------------------------------------
    # Save analysis outputs
    # -------------------------------------------------------------------------
    df.to_csv(
        metadata_out,
        index=False,
    )

    object_stats.to_csv(
        object_stats_out,
        index=False,
    )

    plot_event_activity_distribution(
        object_stats=object_stats,
        global_median=global_median,
        threshold=threshold,
        threshold_fraction=args.event_threshold_fraction,
        retained_objects=retained_objects,
        output_base=plot_output_base,
    )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    n_original_objects = df["object_id"].nunique()
    n_retained_objects = len(retained_objects)
    n_removed_objects = (
        n_original_objects - n_retained_objects
    )

    n_retained_rows = int(
        df["object_id"].isin(retained_objects).sum()
    )

    print()
    print("=" * 80)
    print("FOVEA-4K EVENT-DENSITY QC")
    print("=" * 80)

    print(f"Dataset root:                {data_root}")
    print(f"Input metadata:              {metadata_in}")
    print(f"Output directory:            {OUTPUT_DIR}")
    print()

    print(f"Validated metadata:          {metadata_out}")
    print(f"Object event diagnostics:    {object_stats_out}")
    print(
        f"Activity plot (PNG):         "
        f"{plot_output_base.with_suffix('.png')}"
    )
    print(
        f"Activity plot (PDF):         "
        f"{plot_output_base.with_suffix('.pdf')}"
    )
    print(
        f"Activity plot (SVG):         "
        f"{plot_output_base.with_suffix('.svg')}"
    )

    print()
    print(f"Expected windows per view:   {N_EXPECTED_FRAMES}")
    print(
        f"Event source:                "
        f"{EVENT_REL_DIR.as_posix()}/{EVENT_GLOB}"
    )

    print()
    print(
        f"Global median events/window: "
        f"{global_median:.6f}"
    )
    print(
        f"Low-event threshold:         "
        f"{threshold:.6f} "
        f"({args.event_threshold_fraction:.1%} of median)"
    )

    print()
    print(f"Original objects:            {n_original_objects}")
    print(f"Objects retained:            {n_retained_objects}")
    print(f"Objects excluded:            {n_removed_objects}")
    print(f"Original rows:               {len(df)}")
    print(f"Rows belonging to retained:  {n_retained_rows}")

    print()
    print("Row status counts:")
    print(
        df["status"]
        .value_counts(dropna=False)
        .to_string()
    )

    # print(
    #     "\nLowest 20 structurally complete objects "
    #     "by events/window:"
    # )

    # columns = [
    #     "object_id",
    #     "object_mean_events_per_window",
    #     "fraction_of_global_median",
    #     "object_zero_window_fraction",
    #     "retained",
    # ]

    # print(
    #     object_stats[
    #         columns
    #     ]
    #     .head(20)
    #     .to_string(index=False)
    # )


if __name__ == "__main__":
    main()
