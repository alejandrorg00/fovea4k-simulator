# -*- coding: utf-8 -*-
"""
Created on Tue Dec 16 17:37:55 2025

@author: c3055922
"""

import os
import random
import pickle
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader


# -----------------------------
# Utils
# -----------------------------
def identity(x):
    return x


def _load_fixations(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No existe: {path}")

    if path.endswith(".pkl"):
        with open(path, "rb") as f:
            fx = pickle.load(f)
        fx = np.asarray(fx, dtype=np.float32)
        if fx.ndim != 2 or fx.shape[1] != 2:
            raise ValueError(f"fixational_xy debe ser Nx2, got {fx.shape} en {path}")
        return fx

    if path.endswith(".npy"):
        fx = np.load(path).astype(np.float32)
        if fx.ndim != 2 or fx.shape[1] != 2:
            raise ValueError(f"fixational_xy debe ser Nx2, got {fx.shape} en {path}")
        return fx

    if path.endswith(".dat"):
        # Nuevo formato real:
        # t_us dx_px dy_px
        # Hay muchísimas filas a cero y solo las no nulas corresponden
        # a las instancias guardadas como imágenes.
        df = pd.read_csv(path, sep=r"\s+", engine="python")
        df.columns = [str(c).strip().lower() for c in df.columns]

        if "dx_px" not in df.columns or "dy_px" not in df.columns:
            raise ValueError(
                f"saccades.dat debe contener columnas dx_px y dy_px. "
                f"Columnas encontradas: {list(df.columns)}"
            )

        fx = df[["dx_px", "dy_px"]].apply(pd.to_numeric, errors="coerce").values.astype(np.float32)

        valid = np.isfinite(fx).all(axis=1)
        fx = fx[valid]

        # Nos quedamos solo con las filas no nulas, que son las que se alinean
        # con las imágenes exportadas.
        nonzero = np.any(np.abs(fx) > 1e-8, axis=1)
        fx = fx[nonzero]

        if fx.ndim != 2 or fx.shape[1] != 2:
            raise ValueError(f"saccades.dat debe terminar como Nx2, got {fx.shape} en {path}")

        return fx.astype(np.float32)

    raise ValueError(f"Extensión no soportada para fixational_xy: {path}")


def _is_image_file(fn):
    fn = fn.lower()
    return (
        fn.endswith(".png")
        or fn.endswith(".jpg")
        or fn.endswith(".jpeg")
        or fn.endswith(".bmp")
        or fn.endswith(".tif")
        or fn.endswith(".tiff")
    )


def _load_roi_source(path):
    """
    ROI puede estar como:
      - .pkl (lista/array de frames)
      - directorio con imágenes (png/jpg/...)
    """
    if os.path.isdir(path):
        files = sorted([os.path.join(path, f) for f in os.listdir(path) if _is_image_file(f)])
        if len(files) == 0:
            raise ValueError(f"Directorio ROI vacío (sin imágenes): {path}")
        return {"type": "dir", "files": files}

    if os.path.isfile(path) and path.endswith(".pkl"):
        with open(path, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, (list, tuple, np.ndarray)):
            raise TypeError(f"ROI pkl debe ser list/tuple/ndarray, got {type(data)} en {path}")
        return {"type": "pkl", "data": data}

    raise FileNotFoundError(f"No existe ROI source válido en: {path}")


def _get_roi_frame(roi_source, t):
    if roi_source["type"] == "dir":
        return Image.open(roi_source["files"][t])

    frame = roi_source["data"][t]

    if isinstance(frame, Image.Image):
        return frame

    if torch.is_tensor(frame):
        frame = frame.detach().cpu().numpy()

    frame = np.asarray(frame)

    if frame.dtype != np.uint8:
        if frame.max() <= 1.0 + 1e-6:
            frame = (frame * 255.0).clip(0, 255).astype(np.uint8)
        else:
            frame = frame.clip(0, 255).astype(np.uint8)

    return Image.fromarray(frame)


# -----------------------------
# Dataset
# -----------------------------
class EvSaccadeEvent(Dataset):
    """
    Samples two ROI frames from the same object and returns a pixel saccade as the action.

    New expected layout:
      data_root/
        metadata.csv
        obj_00001/
          rot_el+30.0_az+315.0/
            saccades.dat
            EVENTS/
              crops/
              fov_events/
            LUM/
              crops/
              fov_black/
              fov_blur/
            RGB/
              crops/
              fov_black/
              fov_blur/

    Output (train):
      ((roi1, roi2, action), y, id_obj)

    Importante en este dataset:
    - saccades.dat no se usa como posiciones absolutas independientes
    - se usa el vector de desplazamiento entre instancias consecutivas
    - por tanto solo se deben emparejar frames consecutivos
    """

    def __init__(
        self,
        data_root,
        transform,
        time_range=1,
        mode="ROI_event_crops",
        n_fixations_per_obj=51,
        cache_per_object=True,
    ):
        self.data_root = os.path.join(data_root)
        self.base_root = data_root
        self.transform = transform
        self.time_range = time_range
        self.mode = mode
        self.cache_per_object = cache_per_object

        self.n_views_per_obj = int(n_fixations_per_obj)
        if self.n_views_per_obj < 1:
            raise ValueError("n_fixations_per_obj must be >= 1")

        if self.time_range not in (0, 1):
            raise ValueError(
                "En este dataset time_range solo puede ser 0 o 1, "
                "porque el vector debe cogerse entre instancias consecutivas."
            )

        annotations_file = "metadata.csv"
        df = pd.read_csv(os.path.join(data_root, annotations_file)).reset_index(drop=True)

        if "object_id" not in df.columns:
            raise ValueError("metadata.csv must contain column: object_id")

        if "objrct_category" in df.columns:
            category_col = "objrct_category"
        elif "object_name" in df.columns:
            category_col = "object_name"
        else:
            raise ValueError("metadata.csv must contain either 'objrct_category' or 'object_name'")

        if "view_id" not in df.columns:
            raise ValueError("metadata.csv must contain column: view_id")

        if "status" in df.columns:
            df = df[df["status"].astype(str).str.lower() == "ok"].reset_index(drop=True)

        self.df = df
        self.category_col = category_col

        self.objects = df["object_id"].astype(str).tolist()
        self.o_categories = df[category_col].astype(str).tolist()
        self.view_ids = df["view_id"].astype(str).tolist()

        self.categories = sorted(pd.unique(df[category_col].astype(str)))

        self.cat_map = {c: k for k, c in enumerate(sorted(self.categories))}
        self.inv_cat_map = {v: k for k, v in self.cat_map.items()}

        self.obj_map = {o: k for k, o in enumerate(self.objects)}
        self.inv_obj_map = {v: k for k, v in self.obj_map.items()}

        self._fix_cache = {}
        self._roi_cache = {}

        print("Dataset length", len(self), "| n_fixations_per_obj", self.n_views_per_obj)

    def __len__(self):
        return len(self.obj_map) * self.n_views_per_obj

    def _obj_dir(self, obj_id, view_id):
        return os.path.join(self.base_root, obj_id, view_id)

    def _resolve_mode_path(self, obj_dir):
        """
        Mapea nombres legacy a la nueva estructura de carpetas.
        """
        mode_map = {
            # Events
            "ROI_event_crops": os.path.join("EVENTS", "crops"),
            "ROI_event_foveation": os.path.join("EVENTS", "fov_events"),
            # Luminance
            "ROI_lum_crops": os.path.join("LUM", "crops"),
            "ROI_lum_fovblack": os.path.join("LUM", "fov_black"),
            "ROI_lum_fovblur": os.path.join("LUM", "fov_blur"),
            # RGB
            "ROI_rgb_crops": os.path.join("RGB", "crops"),
            "ROI_rgb_fovblack": os.path.join("RGB", "fov_black"),
            "ROI_rgb_fovblur": os.path.join("RGB", "fov_blur"),
        }

        rel = mode_map.get(self.mode, self.mode)
        return os.path.join(obj_dir, rel)

    def _paths_for_obj(self, obj_id):
        obj_idx = self.obj_map[obj_id]
        view_id = self.view_ids[obj_idx]
        obj_dir = self._obj_dir(obj_id, view_id)

        fix_candidates = [
            os.path.join(obj_dir, "saccades.dat"),
            os.path.join(obj_dir, "fixational_xy.pkl"),
            os.path.join(obj_dir, "fixational_xy.npy"),
        ]
        fix_path = next((p for p in fix_candidates if os.path.exists(p)), None)
        if fix_path is None:
            raise FileNotFoundError(f"Could not find fixations for {obj_id}. Tried: {fix_candidates}")

        roi_candidates = []

        resolved_mode_path = self._resolve_mode_path(obj_dir)
        roi_candidates.append(resolved_mode_path)

        # Compatibilidad con esquema antiguo
        roi_candidates.extend([
            os.path.join(obj_dir, f"{self.mode}.pkl"),
            os.path.join(obj_dir, self.mode),
        ])

        roi_path = next((p for p in roi_candidates if os.path.exists(p)), None)
        if roi_path is None:
            raise FileNotFoundError(f"Could not find ROI '{self.mode}' for {obj_id}. Tried: {roi_candidates}")

        return fix_path, roi_path

    def _get_fixations(self, obj_id):
        if self.cache_per_object and obj_id in self._fix_cache:
            return self._fix_cache[obj_id]

        fix_path, _ = self._paths_for_obj(obj_id)
        fx = _load_fixations(fix_path)

        if self.cache_per_object:
            self._fix_cache[obj_id] = fx
        return fx

    def _get_roi_source(self, obj_id):
        key = (obj_id, self.mode)
        if self.cache_per_object and key in self._roi_cache:
            return self._roi_cache[key]

        _, roi_path = self._paths_for_obj(obj_id)
        roi_source = _load_roi_source(roi_path)

        if self.cache_per_object:
            self._roi_cache[key] = roi_source
        return roi_source

    def __getitem__(self, idx):
        id_obj = idx // self.n_views_per_obj
        id_frame = idx % self.n_views_per_obj

        obj_id = self.objects[id_obj]
        category = self.o_categories[id_obj]

        fx = self._get_fixations(obj_id)
        roi_source = self._get_roi_source(obj_id)

        T_roi = len(roi_source["files"]) if roi_source["type"] == "dir" else len(roi_source["data"])
        T = min(len(fx), T_roi)

        if T < 2:
            raise ValueError(f"{obj_id} has only T={T} frames; need >=2")

        # Limitamos t1 para poder formar un par consecutivo válido
        t1 = id_frame % T
        if self.time_range == 1 and t1 >= T - 1:
            t1 = T - 2

        roi1 = _get_roi_frame(roi_source, t1)

        if self.time_range == 0:
            action = torch.zeros((2,), dtype=torch.float32)
            return (self.transform(roi1), self.transform(roi1), action), self.cat_map[category], id_obj

        # En este dataset el vector se coge entre instancias consecutivas.
        roi2 = _get_roi_frame(roi_source, t1 + 1)

        # NOTE: only bc how action  has been saved this time
        H, W = np.array(roi1).shape[:2]
        cx = W // 2
        cy = H // 2
        action = torch.tensor([fx[t1, 0] - cx, fx[t1, 1] - cy],dtype=torch.float32)
        # should be as follows
        # action = torch.tensor(fix1 - fix2, dtype=torch.float32)


        return (self.transform(roi1),self.transform(roi2),action,t1,t1 + 1), self.cat_map[category], id_obj

# -----------------------------
# Collate for PIL batches
# -----------------------------
def collate_pil(batch):
    return batch


# -----------------------------
# Plot: ROI1 | ROI2 | Saccade
# -----------------------------
def plot_batch_roi_roi_saccade(batch, dataset, n_show=4):
    import matplotlib.pyplot as plt

    n_show = min(n_show, len(batch))
    plt.figure(figsize=(12, 3.5 * n_show))

    for i in range(n_show):
        (roi1, roi2, action, t1, new_t), y, id_obj = batch[i]

        label_name = dataset.inv_cat_map[int(y)]
        object_name = dataset.objects[int(id_obj)]

        plt.subplot(n_show, 3, 3 * i + 1)
        plt.imshow(np.array(roi1), cmap="gray")
        plt.title(f"ROI 1 (t={t1})")
        plt.axis("off")
        
        plt.subplot(n_show, 3, 3 * i + 2)
        plt.imshow(np.array(roi2), cmap="gray")
        plt.title(f"ROI 2 (t={new_t})")
        plt.axis("off")

        ax = plt.subplot(n_show, 3, 3 * i + 3)

        dx = float(action[0])
        dy = float(action[1])

        ax.axhline(0, linewidth=1, alpha=0.3)
        ax.axvline(0, linewidth=1, alpha=0.3)
        ax.grid(True, alpha=0.25)

        ax.arrow(
            0, 0,
            dx, dy,
            length_includes_head=True,
            head_width=max(2.0, 0.06 * max(abs(dx), abs(dy), 1.0)),
            head_length=max(2.0, 0.10 * max(abs(dx), abs(dy), 1.0)),
            linewidth=2,
        )

        # Axis tight alrededor del vector real, sin normalizar
        margin = max(5.0, 0.15 * max(abs(dx), abs(dy), 1.0))
        xmin = min(0.0, dx) - margin
        xmax = max(0.0, dx) + margin
        ymin = min(0.0, dy) - margin
        ymax = max(0.0, dy) + margin

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="box")

        ax.set_title(
            f"Saccade raw\n"
            f"{object_name} | {label_name}\n"
            f"dx={dx:.1f}px, dy={dy:.1f}px"
        )
        ax.set_xlabel("dx (px)")
        ax.set_ylabel("dy (px)")

    plt.tight_layout()
    plt.show()

def plot_batch_roi_roi_saccade_in(batch, dataset, n_show=4):
    import matplotlib.pyplot as plt

    n_show = min(n_show, len(batch))
    plt.figure(figsize=(10, 4 * n_show))

    for i in range(n_show):
        (roi1, roi2, action, t1, new_t), y, id_obj = batch[i]

        label_name = dataset.inv_cat_map[int(y)]
        object_name = dataset.objects[int(id_obj)]

        img1 = np.array(roi1)
        img2 = np.array(roi2)

        H, W = img1.shape[:2]

        dx = float(action[0])
        dy = float(action[1])

        # centro de la imagen (origen de la saccada)
        cx = W // 2
        cy = H // 2

        # -------- ROI1 + flecha --------
        ax1 = plt.subplot(n_show, 2, 2 * i + 1)
        ax1.imshow(img1, cmap="gray")

        ax1.arrow(
            cx, cy,                 # origen en el centro
            dx, dy,                 # desplazamiento
            color="red",
            linewidth=2,
            head_width=max(3.0, 0.05 * max(abs(dx), abs(dy), 1.0)),
            head_length=max(3.0, 0.08 * max(abs(dx), abs(dy), 1.0)),
            length_includes_head=True
        )

        ax1.set_title(
            f"ROI1 + saccade\n"
            f"{object_name} | {label_name}\n"
            f"dx={dx:.1f}, dy={dy:.1f}"
        )
        ax1.axis("off")

        # -------- ROI2 --------
        ax2 = plt.subplot(n_show, 2, 2 * i + 2)
        ax2.imshow(img2, cmap="gray")
        ax2.set_title(f"ROI2 (t={new_t})")
        ax2.axis("off")

    plt.tight_layout()
    plt.show()

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    DATA_ROOT = r"E:\datasets\fovDataset\out\online\sweep_00000"

    dataset_train = EvSaccadeEvent(
        data_root=DATA_ROOT,
        transform=identity,
        time_range=1,
        mode="ROI_rgb_fovblur",
        n_fixations_per_obj=41,
        cache_per_object=True,
    )

    dataloader_train = DataLoader(
        dataset_train,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_pil
    )

    batch = next(iter(dataloader_train))
    plot_batch_roi_roi_saccade_in(batch, dataset_train, n_show=2)