#!/usr/bin/env python3
"""Paired (observed, floorplan-twin) query features in the colleague encoder's format (E, C, N) for
input-level alignment experiments (cycle 12). One npz per scene: E_o, C_o, N_o, E_t, C_t, N_t, xyz, yaw.
Scenes: pilot train/val scenes from the v1 bank_index (default) or --all 116 train scenes from the
positive_pairs_v1 schedules. CPU, threads."""
from __future__ import annotations

import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

JU = Path(__file__).resolve().parents[1]
ROOT = JU / "workspace" / "hssd_root"
SNAP = ROOT / "AcousticContrastive/tools/full_dense_val/ccc4a5b23d16a997"
sys.path.insert(0, str(SNAP)); sys.path.insert(1, str(JU / "hssd_research"))
from common import OUT, V1
from colleague_encoder_eval import query_feats

DEST = OUT / "twin_pairs_feat"


def one(split, scene, sched_path):
    out = DEST / split / f"{scene}.npz"
    if out.exists():
        return
    q = json.loads((ROOT / sched_path).read_text())["queries"]
    with ThreadPoolExecutor(24) as ex:
        of = list(ex.map(lambda x: query_feats(ROOT / x["observed_rir_path"], x["channel_roll"]), q))
        tf = list(ex.map(lambda x: query_feats(ROOT / x["fp_rir_path"], x["channel_roll"]), q))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, E_o=np.stack([f[0] for f in of]), C_o=np.stack([f[1] for f in of]), N_o=np.stack([f[2] for f in of]),
             E_t=np.stack([f[0] for f in tf]), C_t=np.stack([f[1] for f in tf]), N_t=np.stack([f[2] for f in tf]),
             xyz=np.array([x["centre_xyz_m"] for x in q], np.float32), yaw=np.array([x["world_yaw_deg"] for x in q], np.float32))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--all", action="store_true"); a = p.parse_args()
    t0 = time.time()
    if a.all:
        for s in json.loads((ROOT / "manifests/scene_splits_v1.json").read_text())["train"]:
            sp = Path("RIR/manifests/positive_pairs_v1/schedules/train") / f"{s}.json"
            if (ROOT / sp).exists():
                one("train_all", s, sp); print("done", s, f"{time.time() - t0:.0f}s", flush=True)
    else:
        for e in json.loads((V1 / "bank_index.json").read_text())["scenes"]:
            one(e["split"], e["scene_id"], e["observation_schedule_path"]); print("done", e["split"], e["scene_id"], f"{time.time() - t0:.0f}s", flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
