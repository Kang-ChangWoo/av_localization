#!/usr/bin/env python3
"""Evaluation expansion (lite): acoustic-only localisation protocol on ALL 19 val scenes.

Bank: the dense_fp_bank_v1 grid cells (0.2 m, p3000000+) of every val scene, ONE physical base
heading (000) per cell -> 6 headings per cell via the 6 cyclic microphone rolls (the training
recipe's roll convention). Queries: every furnished Observed query of the positive_pairs_v1 val
schedule (channel-rolled into the bank frame). Features: the frozen extractor. Output per scene:
outputs/hssd_research/lite_val/<scene>.npz. IO-bound on the NAS -> thread pool. Resumable.
The pilot's 3 val scenes are included so the lite protocol can be calibrated against the full one.
"""
from __future__ import annotations

import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
from acoustic_branch.features import extract, roll_features
from common import OUT, ROOT

DEST = OUT / "lite_val"; DEST.mkdir(parents=True, exist_ok=True)
SPLIT = "val"


def feat(path):
    try:
        return extract(np.load(path))
    except Exception as e:
        return None


def main():
    scenes = json.loads((ROOT / "manifests/scene_splits_v1.json").read_text())[SPLIT]
    for s in scenes:
        out = DEST / f"{s}.npz"
        if out.exists():
            continue
        t0 = time.time()
        sp = ROOT / f"RIR/manifests/dense_banks_v1/schedules/{SPLIT}/{s}.json"
        if not sp.exists():                                   # pilot val scenes: their dense bank is the pilot's own schedule
            sp = ROOT / f"ReliabilityFusion/pilots/v1/candidate_schedules/{SPLIT}/{s}.json"
        sched = json.loads(sp.read_text())
        cells = sched["positions"]
        files = [ROOT / f"RIR/FP/{SPLIT}/{s}/records/p{c['pose_id']:07d}/base_acoustic_yaw_000.npy" for c in cells]
        with ThreadPoolExecutor(24) as ex:
            F = list(ex.map(feat, files))
        ok = np.array([f is not None for f in F])
        E = np.stack([f[0] if f is not None else np.zeros((6, 19, 95), np.float32) for f in F]).astype(np.float16)
        C = np.stack([f[1] if f is not None else np.zeros((2, 6, 2, 19), np.float32) for f in F]).astype(np.float16)
        xyz = np.array([c["centre_xyz_m"] for c in cells], np.float32)
        q = json.loads((ROOT / f"RIR/manifests/positive_pairs_v1/schedules/{SPLIT}/{s}.json").read_text())["queries"]
        with ThreadPoolExecutor(24) as ex:
            QF = list(ex.map(feat, [ROOT / x["observed_rir_path"] for x in q]))
        qok = np.array([f is not None for f in QF])
        QE, QC = [], []
        for f, x in zip(QF, q):
            e, c = roll_features(*(f if f is not None else (np.zeros((6, 19, 95), np.float32), np.zeros((2, 6, 2, 19), np.float32))), x["channel_roll"])
            QE.append(e); QC.append(c)
        np.savez(out, energy=E, coherence=C, valid=ok, xyz=xyz, q_energy=np.stack(QE).astype(np.float16), q_coherence=np.stack(QC).astype(np.float16),
                 q_valid=qok, q_xyz=np.array([x["centre_xyz_m"] for x in q], np.float32), q_yaw=np.array([x["world_yaw_deg"] for x in q], np.float32),
                 q_roll=np.array([x["channel_roll"] for x in q]))
        print(f"{s}: cells {len(cells)} ok {ok.sum()} | queries {len(q)} ok {qok.sum()} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
