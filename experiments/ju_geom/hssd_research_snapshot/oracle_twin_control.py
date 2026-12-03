#!/usr/bin/env python3
"""Negative control for the twin oracle: twin embeddings permuted across queries within each
scene (geometry no longer matches the query). If the +7.6 comes from matched geometry, the
shuffled twin must fall back to about the vision-only level at the val-selected w. CPU."""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(8)
JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
import acoustic_branch.data as data_mod
from gap01_hssd import safe_path, fp_twin_bank
data_mod.safe_path = safe_path
import acoustic_branch.pilot_evaluate as pe
pe.safe_path = safe_path
from acoustic_branch.data import read
from acoustic_branch.features import roll_features
from acoustic_branch.train import AcousticEncoder
from acoustic_branch.evaluation import standardized
from common import OUT, ROOT, V1, load_scene

W = np.round(np.arange(0, 1.0001, 0.05), 2)
cfg = read(V1 / "config.json"); index = read(V1 / "bank_index.json")
st = torch.load(ROOT / cfg["acoustic_checkpoint"], map_location="cpu", weights_only=False)
model = AcousticEncoder(**cfg["acoustic_model"]).eval(); model.load_state_dict(st["model"])
twins = fp_twin_bank(); rng = np.random.default_rng(0)
M = []
for entry in index["scenes"]:
    if entry["split"] != "val":
        continue
    s = entry["scene_id"]; d = load_scene(V1 / "score_cache" / "val" / s)
    cand = np.load(OUT / "emb" / "val" / f"{s}_cand.npy"); queries = d["queries"]; xy = d["xy"]
    tw = [roll_features(np.asarray(e[j]), np.asarray(c[j]), q["channel_roll"]) for q in queries for (e, c, j) in [twins[q["fp_rir_path"]]]]
    twin = pe.encode(model, np.stack([t[0] for t in tw]), np.stack([t[1] for t in tw]), torch.device("cpu"))
    perm = rng.permutation(len(queries))
    for i, q in enumerate(queries):
        gt = d["truth"][i]; ok = np.linalg.norm(xy - gt[:2], axis=1) <= 1.0
        zv = np.asarray(d["scores"][i, 0]); za = standardized(np.einsum("cyd,d->cy", cand, twin[perm[i]]))
        M.append([bool(ok[int(((1 - w) * zv + w * za).argmax()) // 36]) for w in W])
    print(s, flush=True)
M = np.array(M); res = dict(n=int(len(M)), curve={float(w): float(M[:, j].mean()) for j, w in enumerate(W)},
                            at_w010=float(M[:, 2].mean()), at_w015=float(M[:, 3].mean()), best=float(M.mean(0).max()), best_w=float(W[int(M.mean(0).argmax())]))
(OUT / "oracle_twin_control_val.json").write_text(json.dumps(res, indent=2)); print(json.dumps({k: v for k, v in res.items() if k != "curve"}))
