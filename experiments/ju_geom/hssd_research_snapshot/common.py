"""Shared loaders for the HSSD research experiments (pilot v1 protocol).

Reads the reproduced v1 score caches under workspace/, never the shared dataset's
pilot outputs. scores[i] has shape (2, cells, 36): z-scored vision and z-scored
acoustic over the identical (cell, yaw) bank. Test caches are opened only by
scripts that have already fixed their configuration on train/val.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np

JU = Path(__file__).resolve().parents[1]
ROOT = JU / "workspace" / "hssd_root"
V1 = ROOT / "ReliabilityFusion" / "pilots" / "v1"
OUT = JU / "outputs" / "hssd_research"
SPLITS = json.loads((V1 / "bank_index.json").read_text())["selection"]


def save_npz_atomic(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        np.savez(handle, **arrays)
    with zipfile.ZipFile(temporary) as archive:
        invalid_entry = archive.testzip()
        if invalid_entry is not None:
            raise OSError(f"Invalid array {invalid_entry} in {temporary}")
    temporary.replace(path)


def scene_dirs(split):
    return [V1 / "score_cache" / split / s for s in SPLITS[split]]


def load_scene(folder, mmap=True):
    d = {k: np.load(folder / f"{k}.npy", mmap_mode="r" if (mmap and k == "scores") else None)
         for k in ("scores", "features", "target_expectations", "truth", "xy")}
    d["queries"] = json.loads((folder / "queries.json").read_text())
    d["scene"] = folder.name
    return d


def errors(xy, truth, cell, yaw_bin):
    """Position error (m) and wrapped yaw error (deg) for chosen (cell, yaw bin) arrays."""
    xy, truth = np.asarray(xy), np.asarray(truth)
    e = np.linalg.norm(xy[cell] - truth[:, :2], axis=1)
    ye = np.abs((np.asarray(yaw_bin) * 10 - truth[:, 2] + 180) % 360 - 180)
    return e, ye


def metrics(e, ye):
    e, ye = np.asarray(e), np.asarray(ye)
    out = {f"R@{t:g}m": float((e <= t).mean()) for t in (0.1, 0.5, 1.0, 2.0, 5.0)}
    out["R@1m30deg"] = float(((e <= 1) & (ye <= 30)).mean())
    out["median_m"] = float(np.median(e)); out["median_yaw_deg"] = float(np.median(ye))
    out["n"] = int(len(e))
    return out


def paired_ci(a_ok, b_ok, boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(a_ok, float) - np.asarray(b_ok, float)
    m = d[rng.integers(0, len(d), (boot, len(d)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def nms_modes(score_xy, xy, k=10, radius=1.5):
    """Greedy NMS over per-cell scores: indices of up to k separated peaks."""
    order = np.argsort(-score_xy, kind="stable"); keep = []
    for c in order:
        if all(np.linalg.norm(xy[c] - xy[j]) > radius for j in keep):
            keep.append(int(c))
            if len(keep) == k:
                break
    return np.array(keep)
