#!/usr/bin/env python3
"""Structured orientation sweep wrapper for sim/simulation_online.py."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

CODES_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODES_DIR.parent
SIM_DIR = PROJECT_DIR / "sim"
SIMULATION_SCRIPT = SIM_DIR / "simulation_online.py"

DEFAULT_OBJECTS_DIR = PROJECT_DIR / "data" / "objects" / "example"
FALLBACK_OBJECTS_DIR = PROJECT_DIR / "data" / "example"
DEFAULT_SWEEP_ROOT = PROJECT_DIR / "out" / "online" / "sweeps"
DEFAULT_INDEX_JSON = PROJECT_DIR / "data" / "jsons" / "toys_dict_example.json"
DEFAULT_AZIMUTHS = (60.0, 120.0, 180.0, 270.0, 360.0)
DEFAULT_ELEVATIONS = (30.0, 60.0, 90.0)

def shell_quote(arg: str) -> str:
    if not arg:
        return '""'
    if any(ch in arg for ch in [' ', '\t', '"']):
        return '"' + arg.replace('"', '\"') + '"'
    return arg


def resolve_sweep_name(sweep_name: str | None) -> str:
    if sweep_name:
        return sweep_name
    return f"sweep_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run online simulation sweep over orientation grid.")
    parser.add_argument("--sweep_name", default=None, help="Name for this sweep folder.")
    parser.add_argument("--seed", type=int, default=0, help="Single seed reused for every run.")
    parser.add_argument("--blender_bin", default="blender", help="Blender executable path.")
    parser.add_argument("--objects_dir", default=str(DEFAULT_OBJECTS_DIR), help="Dataset root containing category folders.")
    parser.add_argument("--index_json", default=str(DEFAULT_INDEX_JSON), help="Dataset index JSON (default: data/jsons/toys_dict.json). Use empty string to disable.")
    parser.add_argument("--start", type=int, default=0, help="Start index over indexed object list.")
    parser.add_argument("--end", type=int, default=None, help="End index (exclusive) over indexed object list.")
    parser.add_argument("--sweep_root", default=str(DEFAULT_SWEEP_ROOT), help="Root output folder for sweeps.")
    parser.add_argument("--param_path", default=str(SIM_DIR / "datagen_off_params.json"), help="Simulation params JSON.")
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
        probes.extend([FALLBACK_OBJECTS_DIR, Path.cwd() / "data" / "objects" / "example", Path.cwd() / "data" / "example"])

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
        # expected structure for example dataset: <split>/<category>/<sample>/<sample>.blend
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
    safe = f"{category}_{object_sample}".replace(" ", "_").replace("-", "_")
    return f"obj_{index:05d}_{safe}"


def make_view_id(obj_id: str, azimuth: float, elevation: float) -> str:
    az = int(round(float(azimuth) * 10.0))
    el = int(round(float(elevation) * 10.0))
    return f"{obj_id}_az{az:+05d}_el{el:+05d}".replace("+", "p").replace("-", "m")


def run_blender(
    blender_bin: str,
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
) -> tuple[int, float, Path]:
    log_path = run_dir / "run.log"
    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(SIMULATION_SCRIPT),
        "--",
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
        cmd.append("--debug")

    cmd_str = " ".join(shell_quote(x) for x in cmd)
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write("COMMAND:\n")
        lf.write(cmd_str + "\n\n")
    ret = os.system(f"{cmd_str} >> {shell_quote(str(log_path))} 2>&1")
    runtime_s = time.perf_counter() - start
    return int(ret), runtime_s, log_path


def collect_run_files(run_root: Path) -> Iterable[Path]:
    for path in sorted(run_root.rglob("*")):
        if path.is_file():
            yield path


def infer_file_group(path: Path) -> str:
    parts = set(path.parts)
    if "RGB" in parts:
        return "rgb"
    if "EVENTS" in parts:
        return "events"
    if "LUM" in parts:
        return "luminance"
    if "DEBUG" in parts:
        return "debug"
    if path.suffix == ".dat":
        return "signals"
    return "other"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sweep_root = Path(args.sweep_root)
    sweep_name = resolve_sweep_name(args.sweep_name)
    sweep_dir = sweep_root / sweep_name
    runs_dir = sweep_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    objects_dir = resolve_existing_dir(args.objects_dir)
    objects_all = discover_objects(objects_dir, args.index_json)
    end = len(objects_all) if args.end is None else min(args.end, len(objects_all))
    start = max(0, args.start)
    objects = objects_all[start:end]

    print(f"[wrapper] objects_dir={objects_dir}")
    print(f"[wrapper] objects_total={len(objects_all)} selected=[{start}:{end}] -> {len(objects)}")

    run_rows = []
    file_rows = []
    run_counter = 0

    for obj_idx, obj_path in enumerate(objects, start=1):
        category, object_sample, object_name = get_id_info(obj_path, args.dataset_type, objects_dir)
        obj_id = make_obj_id(obj_idx, obj_path, objects_dir, args.dataset_type)
        for az in args.azimuths:
            for el in args.elevations:
                run_counter += 1
                run_id = f"run_{run_counter:05d}"
                run_dir = runs_dir / run_id
                run_dir.mkdir(parents=True, exist_ok=True)

                started_at = datetime.now(timezone.utc).isoformat()
                ret, runtime_s, log_path = run_blender(
                    blender_bin=args.blender_bin,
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
                view_id = make_view_id(obj_id, float(az), float(el))

                run_rows.append(
                    {
                        "sweep_name": sweep_name,
                        "run_id": run_id,
                        "status": status,
                        "return_code": ret,
                        "seed": args.seed,
                        "dataset_type": args.dataset_type,
                        "object_category": category,
                        "object_sample": object_sample,
                        "object_name": object_name,
                        "object_path": str(obj_path),
                        "object_id": obj_id,
                        "view_id": view_id,
                        "azimuth_deg": float(az),
                        "elevation_deg": float(el),
                        "runtime_s": f"{runtime_s:.4f}",
                        "started_at_utc": started_at,
                        "log_path": str(log_path.relative_to(sweep_dir)),
                    }
                )

                if ret != 0:
                    continue

                for produced_file in collect_run_files(run_dir):
                    file_rows.append(
                        {
                            "sweep_name": sweep_name,
                            "run_id": run_id,
                            "object_id": obj_id,
                            "object_category": category,
                            "object_sample": object_sample,
                            "object_name": object_name,
                            "seed": args.seed,
                            "view_id": view_id,
                            "azimuth_deg": float(az),
                            "elevation_deg": float(el),
                            "file_group": infer_file_group(produced_file),
                            "file_relpath": str(produced_file.relative_to(sweep_dir)),
                        }
                    )

    metadata_path = sweep_dir / "metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(run_rows[0].keys()) if run_rows else [
            "sweep_name", "run_id", "status", "return_code", "seed", "dataset_type", "object_category",
            "object_sample", "object_name", "object_path", "object_id", "view_id", "azimuth_deg", "elevation_deg", "runtime_s", "started_at_utc", "log_path"
        ])
        writer.writeheader()
        writer.writerows(run_rows)

    dataset_index_path = sweep_dir / "dataset_sweep_id.csv"
    with dataset_index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(file_rows[0].keys()) if file_rows else [
            "sweep_name", "run_id", "object_id", "object_category", "object_sample", "object_name", "seed", "view_id", "azimuth_deg", "elevation_deg", "file_group", "file_relpath"
        ])
        writer.writeheader()
        writer.writerows(file_rows)

    dataloader_index_path = sweep_dir / "dataloader_index.csv"
    with dataloader_index_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "sweep_name",
            "run_id",
            "view_id",
            "object_id",
            "object_category",
            "object_sample",
            "object_name",
            "dataset_type",
            "seed",
            "azimuth_deg",
            "elevation_deg",
            "status",
            "rgb_fov_blur_dir",
            "rgb_fov_black_dir",
            "rgb_crops_dir",
            "lum_fov_blur_dir",
            "lum_fov_black_dir",
            "lum_crops_dir",
            "events_fov_dir",
            "events_crops_dir",
            "log_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in run_rows:
            run_dir_rel = Path("runs") / row["run_id"]
            writer.writerow(
                {
                    "sweep_name": row["sweep_name"],
                    "run_id": row["run_id"],
                    "view_id": row["view_id"],
                    "object_id": row["object_id"],
                    "object_category": row["object_category"],
                    "object_sample": row["object_sample"],
                    "object_name": row["object_name"],
                    "dataset_type": row["dataset_type"],
                    "seed": row["seed"],
                    "azimuth_deg": row["azimuth_deg"],
                    "elevation_deg": row["elevation_deg"],
                    "status": row["status"],
                    "rgb_fov_blur_dir": str(run_dir_rel / "RGB" / "fov_blur"),
                    "rgb_fov_black_dir": str(run_dir_rel / "RGB" / "fov_black"),
                    "rgb_crops_dir": str(run_dir_rel / "RGB" / "crops"),
                    "lum_fov_blur_dir": str(run_dir_rel / "LUM" / "fov_blur"),
                    "lum_fov_black_dir": str(run_dir_rel / "LUM" / "fov_black"),
                    "lum_crops_dir": str(run_dir_rel / "LUM" / "crops"),
                    "events_fov_dir": str(run_dir_rel / "EVENTS" / "fov_events"),
                    "events_crops_dir": str(run_dir_rel / "EVENTS" / "crops"),
                    "log_path": row["log_path"],
                }
            )

    summary_path = sweep_dir / "runs.log"
    with summary_path.open("w", encoding="utf-8") as f:
        ok = sum(1 for row in run_rows if row["status"] == "ok")
        fail = len(run_rows) - ok
        f.write(f"sweep_name={sweep_name}\n")
        f.write(f"objects_dir={objects_dir}\n")
        f.write(f"objects_selected={len(objects)}\n")
        f.write(f"total_runs={len(run_rows)}\n")
        f.write(f"ok={ok}\n")
        f.write(f"failed={fail}\n")
        f.write(f"metadata_csv={metadata_path.name}\n")
        f.write(f"dataset_index_csv={dataset_index_path.name}\n")
        f.write(f"dataloader_index_csv={dataloader_index_path.name}\n")

    print(f"Sweep complete: {sweep_name}")
    print(f"Runs: {len(run_rows)}, ok: {sum(1 for r in run_rows if r['status'] == 'ok')}, failed: {sum(1 for r in run_rows if r['status'] != 'ok')}")
    print(f"Metadata: {metadata_path}")
    print(f"Dataset index: {dataset_index_path}")
    print(f"Dataloader index: {dataloader_index_path}")
    return 0 if all(r["status"] == "ok" for r in run_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
