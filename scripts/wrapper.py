# -*- coding: utf-8 -*-
"""


"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

CODES_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODES_DIR.parent
SIM_DIR = PROJECT_DIR / "sim"
SIMULATION_SCRIPT = SIM_DIR / "simulation_online.py"

DEFAULT_OBJECTS_DIR = PROJECT_DIR / "data" / "objects" / "toys4k_blend_files"
FALLBACK_OBJECTS_DIR = PROJECT_DIR / "data" / "example"
# DEFAULT_SWEEP_ROOT = PROJECT_DIR / "out" / "online"
DEFAULT_SWEEP_ROOT = r"E:\datasets\trial\out\online"
# DEFAULT_SWEEP_ROOT = r"E:\datasets\fovDataset\out\online"
DEFAULT_INDEX_JSON = PROJECT_DIR / "data" / "jsons" / "toys_dict_example.json" # toys_dict_example.json
DEFAULT_AZIMUTHS = (315,)
DEFAULT_ELEVATIONS = (30,)


def resolve_sweep_name(seed: int) -> str:
    return f"sweep_{seed:05d}"

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run simulation sweep over orientation grid.")
    parser.add_argument("--sweep_name", default=None, help="Name for this sweep folder.")
    parser.add_argument("--seed", type=int, default=0, help="Single seed reused for every run.")
    parser.add_argument("--objects_dir", default=str(DEFAULT_OBJECTS_DIR), help="Dataset root containing category folders.")
    parser.add_argument(
        "--index_json",
        default=str(DEFAULT_INDEX_JSON),
        help="Dataset index JSON. Use empty string to disable.",
    )
    parser.add_argument("--start", type=int, default=0, help="Start index over indexed object list.")
    parser.add_argument("--end", type=int, default=None, help="End index (exclusive) over indexed object list.")
    parser.add_argument("--sweep_root", default=str(DEFAULT_SWEEP_ROOT), help="Root output folder for sweeps.")
    parser.add_argument("--param_path", default=str(SIM_DIR / "datagen_on_params.json"), help="Simulation params JSON.")
    parser.add_argument("--dataset_type", default="toys", help="one of toys/modelnet/shapenet")
    parser.add_argument("--gpu", type=int, default=1, help="GPU index forwarded to simulation_online.py")
    parser.add_argument("--azimuths", type=float, nargs="+", default=list(DEFAULT_AZIMUTHS), help="Azimuth list in degrees.")
    parser.add_argument("--elevations", type=float, nargs="+", default=list(DEFAULT_ELEVATIONS), help="Elevation list in degrees.")
    parser.add_argument("--debug", action="store_true", help="Forward --debug to simulation script.")

    if argv is not None:
        parse_argv = argv
    elif "--" in sys.argv:
        parse_argv = sys.argv[sys.argv.index("--") + 1 :]
    else:
        parse_argv = sys.argv[1:]

    args, unknown = parser.parse_known_args(parse_argv)
    if unknown:
        print(f"[wrapper] Ignoring unknown arguments: {unknown}")
    return args


def resolve_existing_dir(raw_path: str) -> Path:
    candidate = Path(raw_path).expanduser()
    probes = [candidate]
    if not candidate.is_absolute():
        probes.extend([PROJECT_DIR / candidate, Path.cwd() / candidate])
    if candidate == DEFAULT_OBJECTS_DIR:
        probes.extend(
            [
                FALLBACK_OBJECTS_DIR,
                Path.cwd() / "data" / "objects" / "example",
                Path.cwd() / "data" / "example",
            ]
        )

    for p in probes:
        if p.exists() and p.is_dir():
            return p.resolve()
    raise FileNotFoundError(f"Objects directory not found: {raw_path}")


def get_id_info(obj_path: Path, dataset_type: str, objects_root: Path) -> tuple[str, str, str]:
    rel = obj_path.relative_to(objects_root)
    parts = rel.parts
    if dataset_type == "toys":
        if len(parts) < 3:
            return "unknown", obj_path.stem, obj_path.stem
        # expected: <split>/<category>/<sample>/<sample>.blend
        return parts[-3], parts[-2], obj_path.stem
    if dataset_type == "modelnet":
        if len(parts) < 2:
            return "unknown", obj_path.stem, obj_path.stem
        return parts[-2], obj_path.stem, obj_path.stem
    if dataset_type == "shapenet":
        if len(parts) < 3:
            return "unknown", obj_path.stem, obj_path.stem
        return parts[-3], parts[-2], obj_path.stem
    if len(parts) >= 2:
        return parts[-2], obj_path.stem, obj_path.stem
    return "unknown", obj_path.stem, obj_path.stem


def discover_objects(objects_dir: Path, index_json: str | None) -> list[Path]:
    if index_json and str(index_json).strip():
        idx = Path(index_json).expanduser()
        if not idx.is_absolute():
            idx_cwd = Path.cwd() / idx
            idx_proj = PROJECT_DIR / idx
            idx = idx_cwd if idx_cwd.exists() else idx_proj
        if idx.exists():
            with idx.open("r", encoding="utf-8") as f:
                data_dict = json.load(f)
            objects: list[Path] = []
            for category, rel_paths in data_dict.items():
                for rel in rel_paths:
                    p = objects_dir / category / rel
                    if p.suffix.lower() != ".blend":
                        p = p.with_suffix(".blend")
                    if p.exists() and p.is_file():
                        objects.append(p)
                    else:
                        print(f"[wrapper] Skipping missing indexed object: {p}")
            if not objects:
                raise RuntimeError(f"No valid .blend files from index JSON: {idx}")
            return sorted(objects)
        print(f"[wrapper] Index JSON not found ({idx}); falling back to recursive .blend discovery.")

    blend_files = sorted(p for p in objects_dir.rglob("*.blend") if p.is_file())
    if not blend_files:
        raise RuntimeError(f"No .blend files found under: {objects_dir}")
    return blend_files


def make_obj_id(index: int, obj_path: Path, objects_root: Path, dataset_type: str) -> str:
    category, object_sample, _ = get_id_info(obj_path, dataset_type, objects_root)
    # safe = f"{category}_{object_sample}".replace(" ", "_").replace("-", "_")
    # return f"obj_{index:05d}_{safe}"
    return f"obj_{index:05d}"

def format_rot_folder(elevation: float, azimuth: float) -> str:
    # Exact format requested: rot_el+030.0_az+060.0 (order el then az; always sign; 1 decimal; width 5 incl sign)
    return f"rot_el{elevation:+05.1f}_az{azimuth:+05.1f}"


def run_simulation_python(
    run_dir: Path,
    obj_path: Path,
    obj_id: str,
    dataset_type: str,
    seed: int,
    gpu: int,
    azimuth: float,
    elevation: float,
    param_path: Path,
    debug: bool,
) -> tuple[int, float]:
    """
    Run simulation_online.py with current interpreter. No logs are written.
    Returns (return_code, runtime_s).
    """
    sim_args = [
        "--obj_id",
        obj_id,
        "--dataset_type",
        dataset_type,
        "--object_path",
        str(obj_path),
        "--output_path",
        str(run_dir),
        "--param_path",
        str(param_path),
        "--gpu",
        str(gpu),
        "--seed",
        str(seed),
        "--base_azim",
        str(azimuth),
        "--base_elev",
        str(elevation),
    ]
    if debug:
        sim_args.append("--debug")

    # Keep Blender-style separator for compatibility with existing scripts
    cmd = [sys.executable, str(SIMULATION_SCRIPT), "--", *sim_args]

    start = time.perf_counter()
    p = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    runtime_s = time.perf_counter() - start
    return int(p.returncode), runtime_s


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    sweep_root = Path(args.sweep_root)
    sweep_name = resolve_sweep_name(args.seed)
    sweep_dir = sweep_root / sweep_name
    sweep_dir.mkdir(parents=True, exist_ok=True)

    objects_dir = resolve_existing_dir(args.objects_dir)
    objects_all = discover_objects(objects_dir, args.index_json)
    end = len(objects_all) if args.end is None else min(args.end, len(objects_all))
    start = max(0, args.start)
    objects = objects_all[start:end]

    print(f"[wrapper] objects_dir={objects_dir}")
    print(f"[wrapper] objects_total={len(objects_all)} selected=[{start}:{end}] -> {len(objects)}")
    print(f"[wrapper] python={sys.executable}")

    # Requested metadata schema
    fieldnames = [
        "sweep_name",
        "dataset_type",
        "status",
        "seed",
        "object_id",
        "objrct_category",   # (typo kept exactly as requested)
        "object_sample",
        "view_id",           # rot_el+030.0_az+060.0
        "elevation_deg",
        "azimut_deg",        # (typo kept exactly as requested)
        "runtime_s",
        "started_at_utc",
    ]

    run_rows: list[dict] = []

    for local_idx, obj_path in enumerate(objects, start=1):
        global_idx = start + local_idx
        category, object_sample, _object_name = get_id_info(obj_path, args.dataset_type, objects_dir)
        obj_id = make_obj_id(global_idx, obj_path, objects_dir, args.dataset_type)

        for az in args.azimuths:
            for el in args.elevations:
                rot_folder = format_rot_folder(float(el), float(az))

                # New layout: sweep/object/rot/seed/
                run_dir = sweep_dir / obj_id / rot_folder
                run_dir.mkdir(parents=True, exist_ok=True)

                started_at = datetime.now(timezone.utc).isoformat()

                ret, runtime_s = run_simulation_python(
                    run_dir=run_dir,
                    obj_path=obj_path,
                    obj_id=obj_id,
                    dataset_type=args.dataset_type,
                    seed=args.seed,
                    gpu=args.gpu,
                    azimuth=float(az),
                    elevation=float(el),
                    param_path=Path(args.param_path),
                    debug=args.debug,
                )

                status = "ok" if ret == 0 else "failed"

                run_rows.append(
                    {
                        "sweep_name": sweep_name,
                        "dataset_type": args.dataset_type,
                        "status": status,
                        "seed": args.seed,
                        "object_id": obj_id,
                        "objrct_category": category,
                        "object_sample": object_sample,
                        "view_id": rot_folder,
                        "elevation_deg": float(el),
                        "azimut_deg": float(az),
                        "runtime_s": f"{runtime_s:.4f}",
                        "started_at_utc": started_at,
                    }
                )

    # metadata.csv
    metadata_name = f"metadata_{start:05d}_{end:05d}_seed{args.seed}.csv"
    metadata_path = sweep_dir / metadata_name
    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(run_rows)

    ok = sum(1 for r in run_rows if r["status"] == "ok")
    fail = len(run_rows) - ok

    print(f"Sweep complete: {sweep_name}")
    print(f"Runs: {len(run_rows)}, ok: {ok}, failed: {fail}")
    print(f"Metadata: {metadata_path}")

    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())