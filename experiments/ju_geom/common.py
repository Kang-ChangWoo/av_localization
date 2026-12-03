"""Shared loaders and metrics for the ju_geom experiments.

Everything here reads the per-query tables that scripts/extract_mode_table.py
already wrote, so no visual backbone or candidate grid is touched. Test tables
are only opened after a configuration has been fixed on the validation rooms.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
AN = REPO / "outputs" / "analysis"
TH = (0.1, 0.5, 1.0, 2.0, 5.0)

# (dataset, backbone) -> (val tag, test tag), all with the in-domain projection,
# i.e. exactly the tables behind feasible/results/VAL_<ds>_fixed_indomain*.json
TAGS = {
    ("replica", "f3loc"): ("f3loc_mono_valprojR", "f3loc_mono_proj"),
    ("replica", "unloc"): ("unloc_valprojR", "unloc_uproj"),
    ("replica", "disco"): ("disco_rrp_valprojR", "disco_rrpprojR"),
    ("replica", "srl"): ("semrayloc_valprojR", "semraylocprojR"),
    ("mp3d", "f3loc"): ("f3loc_mono_valmp3dprojM", "f3loc_mono_mp3d12proj"),
    ("mp3d", "unloc"): ("unloc_valmp3dprojM", "unloc_mp3d12proj"),
    ("mp3d", "disco"): ("disco_rrp_valmp3dprojM", "disco_rrp_mp3d12proj"),
    ("mp3d", "srl"): ("semrayloc_valmp3dprojM", "semrayloc_mp3d12projM"),
}
COND = "raw_scan_open"


def headline_json(ds: str, bb: str) -> dict:
    name = f"VAL_{ds}_fixed_indomain" + ("_srl" if bb == "srl" else "") + ".json"
    return json.loads((REPO / "feasible" / "results" / name).read_text())["results"][bb]["selected"]


def read_csv(p: Path) -> dict[str, np.ndarray]:
    from room_cv_eval import read
    return read(p)


def load_fields(tag: str) -> dict:
    z = np.load(AN / f"fields_{COND}_{tag}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def load_queries(tag: str) -> dict[str, np.ndarray]:
    return read_csv(AN / f"queries_{COND}_{tag}.csv")


def recalls(err: np.ndarray, yaw_err: np.ndarray | None = None) -> dict:
    err = np.asarray(err, float)
    out = {f"R@{t:g}m": float((err < t).mean()) for t in TH}
    out["median_m"] = float(np.median(err))
    if yaw_err is not None:
        out["R@1m30deg"] = float(((err < 1.0) & (np.asarray(yaw_err) <= 30)).mean())
    out["n"] = int(len(err))
    return out


def paired_ci(a_ok: np.ndarray, b_ok: np.ndarray, boot: int = 10000, seed: int = 0) -> list[float]:
    """95% bootstrap CI of mean(a_ok) - mean(b_ok) over paired queries."""
    rng = np.random.default_rng(seed)
    d = a_ok.astype(float) - b_ok.astype(float)
    idx = rng.integers(0, len(d), size=(boot, len(d)))
    m = d[idx].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def cluster_ci(a_ok, b_ok, scenes, boot: int = 10000, seed: int = 0) -> list[float] | None:
    """Room-clustered bootstrap: rooms are resampled, not queries. None if < 5 rooms."""
    scenes = np.asarray(scenes)
    rooms = np.unique(scenes)
    if len(rooms) < 5:
        return None
    rng = np.random.default_rng(seed)
    d = a_ok.astype(float) - b_ok.astype(float)
    per = [d[scenes == r] for r in rooms]
    ms = []
    for _ in range(boot):
        pick = rng.integers(0, len(rooms), len(rooms))
        cat = np.concatenate([per[i] for i in pick])
        ms.append(cat.mean())
    return [float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))]


def orn_err_deg(pred_rad, gt_rad):
    d = (np.asarray(pred_rad, float) - np.asarray(gt_rad, float)) % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d) / np.pi * 180.0
