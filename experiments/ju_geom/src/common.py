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

from hssd_paths import JU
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


def scene_ids(split):
    return json.loads((ROOT / "manifests/scene_splits_v1.json").read_text())[split]


def require_scenes(split, scenes):
    unexpected = sorted(set(scenes) - set(scene_ids(split)))
    if unexpected:
        raise ValueError(f"Scenes outside the {split} split: {unexpected}")


def query_pose_indices(truth, xyz, yaw):
    """Match ordered or filtered feature rows to score-cache poses, with wrapped yaw."""
    truth = np.asarray(truth)
    xy = np.asarray(xyz)[:, [0, 2]]
    yaw = np.asarray(yaw)
    if len(truth) == len(xy) == len(yaw):
        dyaw = (truth[:, 2] - yaw + 180) % 360 - 180
        if np.allclose(truth[:, :2], xy, rtol=0, atol=1e-4) and np.all(np.abs(dyaw) <= 1e-4):
            return np.arange(len(xy))
    if len(xy) != len(yaw):
        raise ValueError("Query position and yaw counts differ")
    indices = []
    for position, heading in zip(xy, yaw):
        dyaw = (truth[:, 2] - heading + 180) % 360 - 180
        match = np.flatnonzero(np.all(np.abs(truth[:, :2] - position) <= 1e-4, axis=1) & (np.abs(dyaw) <= 1e-4))
        if len(match) != 1:
            raise ValueError(f"Expected one cache query for pose {position} / {heading}, found {len(match)}")
        indices.append(match[0])
    if len(set(indices)) != len(indices):
        raise ValueError("Multiple feature rows match the same cache query")
    return np.array(indices, dtype=int)


def require_query_order(truth, xyz, yaw):
    indices = query_pose_indices(truth, xyz, yaw)
    if not np.array_equal(indices, np.arange(len(truth))):
        raise ValueError("Query poses are missing or out of order relative to the score cache")


def cluster_delta_ci(deltas, counts, boot=10000, seed=0):
    """Paired scene bootstrap for a query-pooled difference, using scene totals."""
    deltas, counts = np.asarray(deltas), np.asarray(counts)
    if deltas.shape != counts.shape or deltas.ndim != 1 or not len(counts) or np.any(counts <= 0):
        raise ValueError("Expected one mean difference and a positive query count per scene")
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(counts), (boot, len(counts)))
    estimates = (deltas * counts)[draw].sum(1) / counts[draw].sum(1)
    return np.quantile(estimates, [.025, .975]).tolist()


def paired_scene_ci(a_ok, b_ok, scenes, reference_scenes):
    if not np.array_equal(scenes, reference_scenes) or np.shape(a_ok) != np.shape(b_ok) or np.shape(a_ok) != np.shape(scenes):
        raise ValueError("The paired comparisons must use the same ordered query scenes")
    _, scene_index, counts = np.unique(scenes, return_inverse=True, return_counts=True)
    differences = np.asarray(a_ok, float) - np.asarray(b_ok, float)
    return cluster_delta_ci(np.bincount(scene_index, weights=differences) / counts, counts)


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
