# -*- coding: utf-8 -*-

import csv
import json
from pathlib import Path
from datetime import datetime, timezone

# ---- paths ----
index_json = Path(r"toys_dict.json")
output_csv = Path(r"metadata.csv")

# ---- sweep settings ----
sweep_name = "sweep_00000"
dataset_type = "toys"
seed = 0
azimuths = [315.0]
elevations = [30.0]
status = "metadata_only"

# Use this if you want only a subset
start = 0
end = None  # e.g. 100

# ---- load json ----
with open(index_json, "r", encoding="utf-8") as f:
    data = json.load(f)

objects = []
for category, rel_paths in data.items():
    for rel_path in rel_paths:
        p = Path(rel_path)
        objects.append((category, p.parts[-2], p.stem))

print("Total objects in JSON:", len(objects))

if end is None:
    end = len(objects)

objects = objects[start:end]

# ---- write metadata ----
output_csv.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "sweep_name",
    "dataset_type",
    "status",
    "seed",
    "object_id",
    "objrct_category",
    "object_sample",
    "view_id",
    "elevation_deg",
    "azimut_deg",
    "runtime_s",
    "started_at_utc",
]

with open(output_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for global_idx, (category, object_sample, object_name) in enumerate(objects, start=start):
        object_id = f"obj_{global_idx + 1:05d}"

        for el in elevations:
            for az in azimuths:
                view_id = f"rot_el{el:+05.1f}_az{az:+05.1f}"

                writer.writerow({
                    "sweep_name": sweep_name,
                    "dataset_type": dataset_type,
                    "status": status,
                    "seed": seed,
                    "object_id": object_id,
                    "objrct_category": category,
                    "object_sample": object_sample,
                    "view_id": view_id,
                    "elevation_deg": el,
                    "azimut_deg": az,
                    "runtime_s": "",
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                })

print("Selected objects:", len(objects))
print("Metadata saved to:", output_csv)