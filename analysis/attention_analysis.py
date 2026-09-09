# -*- coding: utf-8 -*-
"""
Alejandro Rodriguez-Garcia

attention_analysis.py

Attention/grouping parameter sweep and first-fixation evaluation
using SSIM and MSE.

Outputs:
    analysis/att_analysis/sim_00001
    analysis/att_analysis/sim_00002
    ...
    analysis/att_analysis/metadata.csv
"""

from __future__ import annotations

import copy
import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path

import bpy
import cv2
import numpy as np
import torch
from mathutils import Vector
from skimage.metrics import structural_similarity as ssim


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ANALYSIS_DIR.parent
SIM_DIR = PROJECT_DIR / "sim"
SRC_DIR = PROJECT_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

import utils
from dvs_sensor_blender import Blender_DvsSensor
from event_buffer import EventBuffer
from event_display import EventDisplay
from att_module import (
    initialise_attention,
    run_attention,
    make_attention_debug_panel,
)


# =====================================================================
# USER SETTINGS
# =====================================================================

OBJ_ID = "obj_00001"
DATASET_TYPE = "toys"

OBJECT_PATH = (
    PROJECT_DIR
    / "data"
    / "objects"
    / "example"
    / "airplane"
    / "airplane_010"
    / "airplane_010.blend"
)

# Save all analysis outputs inside analysis/
OUTPUT_PATH = PROJECT_DIR / "out" / "example" / "att_analysis"

# Parameters remain in sim/
PARAM_PATH = SIM_DIR / "datagen_ex_params.json"

GPU = 1
SEED = 0
DEBUG_MODE = True

BASE_AZIM = 315.0
BASE_ELEV = 30.0

# Fixation analysis only
NUM_FRAMES_ANALYSIS = 110   # 100 ms integration + init frame + margin


# ---------------------------------------------------------------------
# Sweep settings
# ---------------------------------------------------------------------

SIZE_KRN_128 = [10, 12, 13, 14]
R0_128 = [2, 4, 6, 8]

FLTR_RESIZE_128_LIST = [
    [1.0, 1.0],
    [1.5, 1.5],
]

THICK_128_LIST = [1.0, 2.0, 3.0]
NUM_PYR_128 = 3

# Baseline 512
FLTR_RESIZE_512 = [2.0, 2.0]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def normalize_to_u8(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - x.min()

    den = x.max() - x.min()

    if den < 1e-8:
        return np.zeros_like(x, dtype=np.uint8)

    return (
        255.0
        * x
        / (den + 1e-8)
    ).astype(np.uint8)


def compute_mse(
    a: np.ndarray,
    b: np.ndarray,
) -> float:

    a = a.astype(np.float32)
    b = b.astype(np.float32)

    return float(
        np.mean(
            (a - b) ** 2
        )
    )


def compute_ssim_mse(
    pred_map: np.ndarray,
    ref_map: np.ndarray,
):
    pred_u8 = normalize_to_u8(pred_map)
    ref_u8 = normalize_to_u8(ref_map)

    mse_val = compute_mse(
        pred_u8,
        ref_u8,
    )

    ssim_val = float(
        ssim(
            pred_u8,
            ref_u8,
            data_range=255,
        )
    )

    return (
        ssim_val,
        mse_val,
        pred_u8,
        ref_u8,
    )


def render_alpha_mask_from_current_view(
    scn,
    out_path: Path,
) -> np.ndarray:

    old_filepath = scn.render.filepath
    old_color_mode = scn.render.image_settings.color_mode
    old_file_format = scn.render.image_settings.file_format
    old_film_transparent = scn.render.film_transparent

    try:
        scn.render.filepath = str(out_path)

        scn.render.image_settings.file_format = "PNG"
        scn.render.image_settings.color_mode = "RGBA"
        scn.render.film_transparent = True

        bpy.ops.render.render(
            write_still=True
        )

        rgba = cv2.imread(
            str(out_path),
            cv2.IMREAD_UNCHANGED,
        )

        if (
            rgba is None
            or rgba.ndim != 3
            or rgba.shape[2] < 4
        ):
            raise RuntimeError(
                f"Could not read RGBA alpha render from {out_path}"
            )

        alpha = rgba[:, :, 3]

        return (
            (alpha > 0)
            .astype(np.uint8)
            * 255
        )

    finally:
        scn.render.filepath = old_filepath
        scn.render.image_settings.color_mode = old_color_mode
        scn.render.image_settings.file_format = old_file_format
        scn.render.film_transparent = old_film_transparent


def save_eval_overlay(
    rgb_bgr: np.ndarray,
    pred_u8: np.ndarray,
    ref_u8: np.ndarray,
    out_path: Path,
):

    pred_color = cv2.applyColorMap(
        pred_u8,
        getattr(
            cv2,
            "COLORMAP_PARULA",
            cv2.COLORMAP_VIRIDIS,
        ),
    )

    ref_color = cv2.applyColorMap(
        ref_u8,
        getattr(
            cv2,
            "COLORMAP_PARULA",
            cv2.COLORMAP_VIRIDIS,
        ),
    )

    panel = np.hstack(
        [
            rgb_bgr,
            pred_color,
            ref_color,
        ]
    )

    cv2.imwrite(
        str(out_path),
        panel,
    )


def make_sim_id(i: int) -> str:
    return f"sim_{i:05d}"


def build_sweep_configs(
    base_cfg: dict,
) -> list[dict]:

    att0 = base_cfg["attention_parameters"]

    configs = []

    # -----------------------------------------------------------------
    # 1 baseline at 512, unchanged
    # -----------------------------------------------------------------

    configs.append(
        {
            "analysis_mode": "baseline_512",
            "resolution": 512,
            "size_krn": int(att0["size_krn"]),
            "r0": float(att0["r0"]),
            "thick": float(att0["thick"]),
            "num_pyr": int(att0["num_pyr"]),
            "fltr_resize_perc": list(
                FLTR_RESIZE_512
            ),
        }
    )

    # -----------------------------------------------------------------
    # Full 128 sweep
    # 4 size_krn x 4 r0 x 2 fltr_resize x 3 thick = 96 runs
    # -----------------------------------------------------------------

    for (
        size_krn,
        r0,
        fltr_resize,
        thick,
    ) in itertools.product(
        SIZE_KRN_128,
        R0_128,
        FLTR_RESIZE_128_LIST,
        THICK_128_LIST,
    ):

        configs.append(
            {
                "analysis_mode": "sweep_128",
                "resolution": 128,
                "size_krn": int(size_krn),
                "r0": float(r0),
                "thick": float(thick),
                "num_pyr": int(NUM_PYR_128),
                "fltr_resize_perc": list(
                    fltr_resize
                ),
            }
        )

    return configs


def apply_cfg_to_params(
    base_cfg: dict,
    cfg: dict,
) -> dict:

    params = copy.deepcopy(
        base_cfg
    )

    params["render_parameters"]["resolution"] = int(
        cfg["resolution"]
    )

    params["DVS_camera"]["resX"] = int(
        cfg["resolution"]
    )

    params["DVS_camera"]["resY"] = int(
        cfg["resolution"]
    )

    # Shorten run for analysis
    params["Simulation"]["num_frames"] = int(
        NUM_FRAMES_ANALYSIS
    )

    attp = params["attention_parameters"]

    attp["size_krn"] = int(
        cfg["size_krn"]
    )

    attp["r0"] = float(
        cfg["r0"]
    )

    attp["thick"] = float(
        cfg["thick"]
    )

    attp["num_pyr"] = int(
        cfg["num_pyr"]
    )

    attp["fltr_resize_perc"] = list(
        cfg["fltr_resize_perc"]
    )

    return params


def run_one_analysis(
    cfg: dict,
    base_params: dict,
    out_run: Path,
) -> dict:

    t0 = time.perf_counter()

    out_run.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUT_DIRS = {
        "rgb": out_run / "RGB",
        "eval": out_run / "EVAL",
        "tmp": out_run / "tmp",
    }

    for d in OUT_DIRS.values():
        d.mkdir(
            parents=True,
            exist_ok=True,
        )

    DEBUG_DIRS = None

    if DEBUG_MODE:

        OUT_DEBUG = (
            out_run
            / "DEBUG"
        )

        DEBUG_DIRS = {
            "debug_rgb": (
                OUT_DEBUG
                / "RGB_VIS"
            ),
            "debug_event": (
                OUT_DEBUG
                / "EVENT_VIS"
            ),
            "debug_att": (
                OUT_DEBUG
                / "ATT_VIS"
            ),
        }

        for d in DEBUG_DIRS.values():
            d.mkdir(
                parents=True,
                exist_ok=True,
            )

    data_gen_params = apply_cfg_to_params(
        base_params,
        cfg,
    )

    # -----------------------------------------------------------------
    # Scene
    # -----------------------------------------------------------------

    utils.clear_scene()

    scn = bpy.context.scene

    scn.render.engine = "CYCLES"
    scn.cycles.device = "GPU"

    utils.set_cycles_device(
        GPU,
        compute_device_type="CUDA",
    )

    scn.cycles.seed = SEED
    scn.cycles.use_animated_seed = False

    render_parameters = (
        data_gen_params[
            "render_parameters"
        ]
    )

    utils.apply_settings(
        scn,
        render_parameters,
    )

    # -----------------------------------------------------------------
    # Object
    # -----------------------------------------------------------------

    obj = utils.load_obj(
        scn,
        str(OBJECT_PATH),
        DATASET_TYPE,
    )

    bpy.ops.mesh.customdata_custom_splitnormals_clear()

    bpy.ops.object.editmode_toggle()

    bpy.ops.mesh.normals_make_consistent(
        inside=False
    )

    bpy.ops.object.editmode_toggle()

    vertices = np.array(
        [
            v.co
            for v
            in obj.data.vertices
        ]
    )

    obj.scale = (
        obj.scale
        * 0.45
        / np.max(
            np.abs(vertices)
        )
    )

    bpy.ops.object.transform_apply(
        scale=True,
        location=True,
        rotation=True,
    )

    obj.location = Vector(
        (
            0.0,
            0.0,
            0.0,
        )
    )

    utils.apply_rot(
        obj,
        "Y",
        BASE_AZIM,
    )

    utils.apply_rot(
        obj,
        "X",
        BASE_ELEV,
    )

    bpy.ops.object.transform_apply(
        scale=False,
        location=False,
        rotation=True,
    )

    # -----------------------------------------------------------------
    # Light
    # -----------------------------------------------------------------

    light_params = (
        data_gen_params[
            "light_parameters"
        ]
    )

    utils.make_area_lamp(
        light_params[
            "area_light_location"
        ],
        light_params[
            "area_light_rotation"
        ],
        size_x=light_params[
            "area_size_x"
        ],
        size_y=light_params[
            "area_size_y"
        ],
        strength=light_params[
            "area_strength"
        ],
        temp=light_params[
            "light_temperature"
        ],
    )

    # -----------------------------------------------------------------
    # Camera / DVS
    # -----------------------------------------------------------------

    dvs_params = (
        data_gen_params[
            "DVS_camera"
        ]
    )

    ppsee = Blender_DvsSensor(
        "Sensor"
    )

    ppsee.set_sensor(
        nx=dvs_params["resX"],
        ny=dvs_params["resY"],
        pp=dvs_params["pixel_pitch"],
    )

    ppsee.set_dvs_sensor(
        th_pos=dvs_params[
            "dvs_th_pos"
        ],
        th_neg=dvs_params[
            "dvs_th_neg"
        ],
        th_n=dvs_params[
            "dvs_th_noise"
        ],
        lat=dvs_params[
            "dvs_latency"
        ],
        tau=dvs_params[
            "dvs_tau"
        ],
        jit=dvs_params[
            "dvs_jitter"
        ],
        bgnp=dvs_params[
            "dvs_background_rate_on"
        ],
        bgnn=dvs_params[
            "dvs_background_rate_off"
        ],
        ref=dvs_params[
            "dvs_refractory"
        ],
    )

    ppsee.set_sensor_optics(
        dvs_params[
            "focal_length"
        ]
    )

    ppsee.cam.data.sensor_width = (
        dvs_params[
            "sensor_width_mm"
        ]
    )

    ppsee.cam.data.sensor_height = (
        32
        * (
            ppsee.def_y
            / ppsee.def_x
        )
    )

    ppsee.set_position(
        dvs_params[
            "position_world"
        ]
    )

    ppsee.enable_look_at_drift_and_microsaccades(
        target_obj=obj,
        drift_sigma_deg=dvs_params[
            "drift_sigma_deg"
        ],
        microsaccade_rate_hz=dvs_params[
            "microsaccade_rate_hz"
        ],
        microsaccade_amp_deg=dvs_params[
            "microsaccade_amp_deg"
        ],
        microsaccade_dur_ms=dvs_params[
            "microsaccade_dur_ms"
        ],
        seed=SEED,
    )

    ppsee.init_thresholds()

    noise_pos_name = str(
        dvs_params.get(
            "noise_pos",
            "",
        )
    ).strip()

    noise_neg_name = str(
        dvs_params.get(
            "noise_neg",
            "",
        )
    ).strip()

    if (
        noise_pos_name
        and noise_neg_name
    ):

        NOISE_POS = (
            PROJECT_DIR
            / "data"
            / "lux"
            / noise_pos_name
        )

        NOISE_NEG = (
            PROJECT_DIR
            / "data"
            / "lux"
            / noise_neg_name
        )

        if (
            NOISE_POS.exists()
            and NOISE_NEG.exists()
        ):

            ppsee.init_bgn_hist(
                str(NOISE_POS),
                str(NOISE_NEG),
            )

            print(
                "Using measured noise histograms:"
                f"\n  {NOISE_POS}"
                f"\n  {NOISE_NEG}"
            )

        else:

            print(
                "WARNING: noise histogram files not found; "
                "using bgnp/bgnn only"
            )

    else:

        print(
            "INFO: noise histograms disabled; "
            "using bgnp/bgnn only"
        )

    if (
        ppsee.cam.name
        not in scn.collection.objects
    ):
        scn.collection.objects.link(
            ppsee.cam
        )

    scn.camera = ppsee.cam

    # -----------------------------------------------------------------
    # Simulation timing
    # -----------------------------------------------------------------

    sim_params = (
        data_gen_params[
            "Simulation"
        ]
    )

    num_frames = int(
        sim_params[
            "num_frames"
        ]
    )

    fps = float(
        sim_params[
            "fps"
        ]
    )

    dt = 1.0 / fps

    dvs_dt = int(
        round(
            dt * 1e6
        )
    )

    ev = EventBuffer(
        sim_params[
            "ev_buffer"
        ]
    )

    ed = EventDisplay(
        "Events",
        ppsee.def_x,
        ppsee.def_y,
        sim_params[
            "evDisplay_buffer"
        ],
        render=sim_params[
            "evDisplay_render"
        ],
        display_time=True,
    )

    dvs_initialized = False
    ev_png_idx = 0

    # -----------------------------------------------------------------
    # Attention
    # -----------------------------------------------------------------

    attp = (
        data_gen_params[
            "attention_parameters"
        ]
    )

    attp["theta"] = (
        float(
            attp["theta"]
        )
        * np.pi
    )

    attp["thetas"] = np.linspace(
        0.0,
        2.0 * np.pi,
        int(
            attp[
                "n_thetas"
            ]
        ),
        dtype=np.float32,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    net_attention = initialise_attention(
        device,
        attp,
    )

    dvs_fixation_elapsed = 0

    state = "STATE_FIXATE"

    att_window = torch.zeros(
        (
            1,
            ppsee.def_y,
            ppsee.def_x,
        ),
        dtype=torch.float32,
        device=device,
    )

    result = {
        "status": "failed",
        "ssim": np.nan,
        "mse": np.nan,
        "frame_idx": -1,
        "att_x": -1,
        "att_y": -1,
        "runtime_s": np.nan,
    }

    # -----------------------------------------------------------------
    # Simulation
    # -----------------------------------------------------------------

    for p in range(
        num_frames
    ):

        ppsee.update_time(
            dt
        )

        if DEBUG_MODE:

            frame_path = (
                DEBUG_DIRS[
                    "debug_rgb"
                ]
                / f"frame_{p:05d}.png"
            )

        else:

            frame_path = (
                OUT_DIRS[
                    "tmp"
                ]
                / "tmp_frame.png"
            )

        scn.render.filepath = str(
            frame_path
        )

        bpy.ops.render.render(
            write_still=1
        )

        im_bgr = cv2.imread(
            str(frame_path),
            cv2.IMREAD_COLOR,
        )

        if im_bgr is None:

            raise RuntimeError(
                f"Could not read render: "
                f"{frame_path}"
            )

        if DEBUG_MODE:

            im_vis = im_bgr.copy()

            cv2.putText(
                im_vis,
                f"{p * dt:7.3f} s",
                (
                    5,
                    15,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (
                    255,
                    255,
                    255,
                ),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(
                "Blender",
                im_vis,
            )

            cv2.waitKey(
                1
            )

        L = (
            cv2.cvtColor(
                im_bgr,
                cv2.COLOR_BGR2LUV,
            )[:, :, 0]
            / 255.0
            * 1e4
        )

        if not dvs_initialized:

            ppsee.init_image(
                L
            )

            dvs_initialized = True

            continue

        pk = ppsee.update(
            L,
            dvs_dt,
        )

        if state == "STATE_FIXATE":

            if pk.i > 0:

                xs = (
                    pk.x[:pk.i]
                    .astype(
                        np.int32
                    )
                )

                ys = (
                    pk.y[:pk.i]
                    .astype(
                        np.int32
                    )
                )

                valid = (
                    (0 <= xs)
                    & (xs < ppsee.def_x)
                    & (0 <= ys)
                    & (ys < ppsee.def_y)
                )

                att_window[
                    0,
                    ys[valid],
                    xs[valid],
                ] = 255

            dvs_fixation_elapsed += dvs_dt

            if (
                dvs_fixation_elapsed
                >= int(
                    round(
                        float(
                            attp[
                                "fixation_time"
                            ]
                        )
                        * 1e6
                    )
                )
            ):

                (
                    saliency_map,
                    salmax_coords,
                    probs_map,
                    sal_raw,
                    probs_raw,
                ) = run_attention(
                    att_window,
                    net_attention,
                    device,
                    (
                        ppsee.def_y,
                        ppsee.def_x,
                    ),
                    int(
                        attp[
                            "num_pyr"
                        ]
                    ),
                    float(
                        attp[
                            "beta"
                        ]
                    ),
                )

                att_x = int(
                    salmax_coords[1]
                )

                att_y = int(
                    salmax_coords[0]
                )

                raw_u8 = (
                    att_window
                    .detach()
                    .cpu()
                    .numpy()
                    .squeeze(0)
                )

                raw_u8 = np.clip(
                    raw_u8,
                    0,
                    255,
                ).astype(
                    np.uint8
                )

                att_panel = (
                    make_attention_debug_panel(
                        raw_u8,
                        saliency_map,
                        probs_map,
                        att_x,
                        att_y,
                    )
                )

                cv2.imwrite(
                    str(
                        OUT_DIRS[
                            "eval"
                        ]
                        / "attention_debug.png"
                    ),
                    att_panel,
                )

                if DEBUG_MODE:

                    cv2.imwrite(
                        str(
                            DEBUG_DIRS[
                                "debug_att"
                            ]
                            / f"att_{p:05d}.png"
                        ),
                        att_panel,
                    )

                    cv2.imshow(
                        "Attention debug",
                        att_panel,
                    )

                    cv2.waitKey(
                        1
                    )

                cv2.imwrite(
                    str(
                        OUT_DIRS[
                            "rgb"
                        ]
                        / "frame_eval.png"
                    ),
                    im_bgr,
                )

                mask_path = (
                    OUT_DIRS[
                        "eval"
                    ]
                    / "gt_mask.png"
                )

                ref_mask = (
                    render_alpha_mask_from_current_view(
                        scn,
                        mask_path,
                    )
                )

                (
                    ssim_val,
                    mse_val,
                    pred_u8,
                    ref_u8,
                ) = compute_ssim_mse(
                    sal_raw,
                    ref_mask,
                )

                np.save(
                    OUT_DIRS[
                        "eval"
                    ]
                    / "sal_raw.npy",
                    sal_raw,
                )

                np.save(
                    OUT_DIRS[
                        "eval"
                    ]
                    / "probs_raw.npy",
                    probs_raw,
                )

                cv2.imwrite(
                    str(
                        OUT_DIRS[
                            "eval"
                        ]
                        / "saliency_vis.png"
                    ),
                    pred_u8,
                )

                cv2.imwrite(
                    str(
                        OUT_DIRS[
                            "eval"
                        ]
                        / "reference_vis.png"
                    ),
                    ref_u8,
                )

                save_eval_overlay(
                    im_bgr,
                    pred_u8,
                    ref_u8,
                    OUT_DIRS[
                        "eval"
                    ]
                    / "overlay.png",
                )

                run_metrics = {
                    "frame_idx": int(
                        p
                    ),
                    "time_us": int(
                        p
                        * dvs_dt
                    ),
                    "resX": int(
                        ppsee.def_x
                    ),
                    "resY": int(
                        ppsee.def_y
                    ),
                    "size_krn": int(
                        cfg[
                            "size_krn"
                        ]
                    ),
                    "r0": float(
                        cfg[
                            "r0"
                        ]
                    ),
                    "thick": float(
                        cfg[
                            "thick"
                        ]
                    ),
                    "num_pyr": int(
                        cfg[
                            "num_pyr"
                        ]
                    ),
                    "fltr_resize_perc": list(
                        cfg[
                            "fltr_resize_perc"
                        ]
                    ),
                    "ssim": float(
                        ssim_val
                    ),
                    "mse": float(
                        mse_val
                    ),
                    "att_x": int(
                        att_x
                    ),
                    "att_y": int(
                        att_y
                    ),
                    "object_path": str(
                        OBJECT_PATH
                    ),
                    "obj_id": str(
                        OBJ_ID
                    ),
                    "base_azim": float(
                        BASE_AZIM
                    ),
                    "base_elev": float(
                        BASE_ELEV
                    ),
                    "seed": int(
                        SEED
                    ),
                }

                with open(
                    OUT_DIRS[
                        "eval"
                    ]
                    / "metrics.json",
                    "w",
                    encoding="utf-8",
                ) as f:

                    json.dump(
                        run_metrics,
                        f,
                        indent=2,
                    )

                result.update(
                    {
                        "status": "ok",
                        "ssim": float(
                            ssim_val
                        ),
                        "mse": float(
                            mse_val
                        ),
                        "frame_idx": int(
                            p
                        ),
                        "att_x": int(
                            att_x
                        ),
                        "att_y": int(
                            att_y
                        ),
                    }
                )

                break

        if DEBUG_MODE:

            did_render = ed.update(
                pk,
                dvs_dt,
            )

            if did_render:

                events_display_path = (
                    DEBUG_DIRS[
                        "debug_event"
                    ]
                    / f"events_{ev_png_idx:05d}.png"
                )

                ed.save_png(
                    str(
                        events_display_path
                    )
                )

                ev_png_idx += 1

        ev.increase_ev(
            pk
        )

    cv2.destroyAllWindows()

    result[
        "runtime_s"
    ] = (
        time.perf_counter()
        - t0
    )

    return result


# =====================================================================
# Main
# =====================================================================

def main():

    out_root = Path(
        OUTPUT_PATH
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        str(PARAM_PATH),
        "r",
        encoding="utf-8",
    ) as f:

        base_params = json.load(
            f
        )

    sweep_cfgs = build_sweep_configs(
        base_params
    )

    print(
        f"Total simulations to run: "
        f"{len(sweep_cfgs)}"
    )

    print(
        "Breakdown: "
        "1 baseline at 512 + "
        "96 full sweeps at 128"
    )

    print(
        f"Frames per simulation: "
        f"{NUM_FRAMES_ANALYSIS}"
    )

    print(
        f"Output directory: "
        f"{out_root}"
    )

    metadata_rows = []

    for (
        i,
        cfg,
    ) in enumerate(
        sweep_cfgs,
        start=1,
    ):

        sim_id = make_sim_id(
            i
        )

        out_run = (
            out_root
            / sim_id
        )

        print(
            f"[{sim_id}] "
            f"mode={cfg['analysis_mode']} "
            f"res={cfg['resolution']} "
            f"krn={cfg['size_krn']} "
            f"r0={cfg['r0']} "
            f"thick={cfg['thick']} "
            f"pyr={cfg['num_pyr']} "
            f"resize={cfg['fltr_resize_perc']}"
        )

        try:

            result = run_one_analysis(
                cfg,
                base_params,
                out_run,
            )

            status = result[
                "status"
            ]

        except Exception as e:

            print(
                f"[{sim_id}] FAILED: "
                f"{e}"
            )

            result = {
                "status": "failed",
                "ssim": np.nan,
                "mse": np.nan,
                "frame_idx": -1,
                "att_x": -1,
                "att_y": -1,
                "runtime_s": np.nan,
            }

            status = "failed"

        metadata_rows.append(
            {
                "sim_id": sim_id,
                "status": status,
                "analysis_mode": cfg[
                    "analysis_mode"
                ],
                "resolution": int(
                    cfg[
                        "resolution"
                    ]
                ),
                "size_krn": int(
                    cfg[
                        "size_krn"
                    ]
                ),
                "r0": float(
                    cfg[
                        "r0"
                    ]
                ),
                "thick": float(
                    cfg[
                        "thick"
                    ]
                ),
                "num_pyr": int(
                    cfg[
                        "num_pyr"
                    ]
                ),
                "fltr_resize_perc_x": float(
                    cfg[
                        "fltr_resize_perc"
                    ][0]
                ),
                "fltr_resize_perc_y": float(
                    cfg[
                        "fltr_resize_perc"
                    ][1]
                ),
                "ssim": result[
                    "ssim"
                ],
                "mse": result[
                    "mse"
                ],
                "frame_idx": result[
                    "frame_idx"
                ],
                "att_x": result[
                    "att_x"
                ],
                "att_y": result[
                    "att_y"
                ],
                "runtime_s": result[
                    "runtime_s"
                ],
                "object_path": str(
                    OBJECT_PATH
                ),
                "obj_id": str(
                    OBJ_ID
                ),
                "dataset_type": str(
                    DATASET_TYPE
                ),
                "base_azim": float(
                    BASE_AZIM
                ),
                "base_elev": float(
                    BASE_ELEV
                ),
                "seed": int(
                    SEED
                ),
            }
        )

    metadata_csv = (
        out_root
        / "metadata.csv"
    )

    with open(
        metadata_csv,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                metadata_rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            metadata_rows
        )

    print(
        f"\nDone. Metadata saved to: "
        f"{metadata_csv}"
    )


if __name__ == "__main__":
    main()