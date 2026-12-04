#!/usr/bin/env python3
"""Add envelope features (colleague encoder's third input) to the lite 19-scene val banks: same files and order
as lite_val_bank.py (bank: base-000 record per cell; queries: Observed RIRs rolled into the bank frame).
Writes outputs/hssd_research/lite_val/<scene>_env.npz with envelope (n,6,252) f16 and q_envelope (m,6,252) f16."""
from __future__ import annotations

import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

JU = Path(__file__).resolve().parents[1]
ROOT = JU / "workspace" / "hssd_root"
SNAP = ROOT / "AcousticContrastive/tools/full_dense_val/ccc4a5b23d16a997"
sys.path.insert(0, str(SNAP)); sys.path.insert(1, str(JU / "hssd_research"))
from acoustic_branch.envelope_cache import extract as env_extract
from common import OUT

DEST = OUT / "lite_val"; SPLIT = "val"


def env(path):
    try:
        return env_extract(np.load(path)).astype(np.float32)
    except Exception:
        return None


def main():
    for s in json.loads((ROOT / "manifests/scene_splits_v1.json").read_text())[SPLIT]:
        out = DEST / f"{s}_env.npz"
        if out.exists():
            continue
        t0 = time.time()
        sp = ROOT / f"RIR/manifests/dense_banks_v1/schedules/{SPLIT}/{s}.json"
        if not sp.exists():
            sp = ROOT / f"ReliabilityFusion/pilots/v1/candidate_schedules/{SPLIT}/{s}.json"
        cells = json.loads(sp.read_text())["positions"]
        files = [ROOT / f"RIR/FP/{SPLIT}/{s}/records/p{c['pose_id']:07d}/base_acoustic_yaw_000.npy" for c in cells]
        with ThreadPoolExecutor(24) as ex:
            F = list(ex.map(env, files))
        N = np.stack([f if f is not None else np.zeros((6, 252), np.float32) for f in F]).astype(np.float16)
        q = json.loads((ROOT / f"RIR/manifests/positive_pairs_v1/schedules/{SPLIT}/{s}.json").read_text())["queries"]
        with ThreadPoolExecutor(24) as ex:
            Q = list(ex.map(env, [ROOT / x["observed_rir_path"] for x in q]))
        QN = np.stack([np.roll(f if f is not None else np.zeros((6, 252), np.float32), int(x["channel_roll"]), axis=0) for f, x in zip(Q, q)]).astype(np.float16)
        base = np.load(DEST / f"{s}.npz"); assert len(base["energy"]) == len(N) and len(base["q_energy"]) == len(QN)
        np.savez(out, envelope=N, q_envelope=QN, valid=np.array([f is not None for f in F]), q_valid=np.array([f is not None for f in Q]))
        print(f"{s}: bank {len(N)} queries {len(QN)} {time.time() - t0:.0f}s", flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
