#!/usr/bin/env python3
"""Cache the pilot val bank INPUT FEATURES (E, C, N; float16) in the colleague encoder's format so fine-tuned
colleague-format encoders can be evaluated on the full val-3 protocol (36 headings, 6 physical bases) without
re-reading RIRs. Order: for each cell, bases 000..050 (same as colleague_bank_dump). Output
outputs/hssd_research/emb_colleague_feats/<split>/<scene>.npz."""
from __future__ import annotations

import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

JU = Path(__file__).resolve().parents[1]
ROOT = JU / "workspace" / "hssd_root"
SNAP = ROOT / "AcousticContrastive/tools/full_dense_val/ccc4a5b23d16a997"
sys.path.insert(0, str(SNAP)); sys.path.insert(1, str(JU / "hssd_research"))
from common import OUT, V1
from colleague_test_bank import bank_feats

split = sys.argv[1]; DEST = OUT / "emb_colleague_feats" / split; DEST.mkdir(parents=True, exist_ok=True)
for e in json.loads((V1 / "bank_index.json").read_text())["scenes"]:
    if e["split"] != split:
        continue
    s = e["scene_id"]; out = DEST / f"{s}.npz"
    if out.exists():
        continue
    t0 = time.time(); pos = json.loads((ROOT / e["schedule_path"]).read_text())["positions"]
    files = [ROOT / f"RIR/FP/{split}/{s}/records/p{p['pose_id']:05d}/base_acoustic_yaw_{b:03d}.npy" for p in pos for b in range(0, 60, 10)]
    with ThreadPoolExecutor(24) as ex:
        F = list(ex.map(bank_feats, files))
    np.savez(out, E=np.stack([f[0] for f in F]).astype(np.float16), C=np.stack([f[1] for f in F]).astype(np.float16), N=np.stack([f[2] for f in F]).astype(np.float16), n_cells=len(pos))
    print("done", s, len(files), f"{time.time() - t0:.0f}s", flush=True)
print("ALLDONE", flush=True)
