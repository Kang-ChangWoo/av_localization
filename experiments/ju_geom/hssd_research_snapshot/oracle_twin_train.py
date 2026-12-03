#!/usr/bin/env python3
"""Cycle 5: twin oracle and fixed-w level on the 6 pilot TRAIN scenes (in-sample for the encoder),
to widen the scene-level sample from 3 to 9 when estimating the furnished->proxy bound and its
heterogeneity. Twins come from the acoustic training cache pairs (twin_pairs_train.npz, matched
by pose). CPU."""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(8)
JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
from acoustic_branch.evaluation import standardized
from common import OUT, V1, load_scene, scene_dirs

W = np.round(np.arange(0, 1.0001, 0.05), 2)
z = np.load(OUT / "emb" / "twin_pairs_train.npz", allow_pickle=True)
key = {(s, tuple(np.round(x, 3)), round(float(y), 1)): i for i, (s, x, y) in enumerate(zip(z["scene"], z["xyz"], z["yaw"]))}
res = {}
for folder in scene_dirs("train"):
    s = folder.name; d = load_scene(folder); cand = np.load(OUT / "emb" / "train" / f"{s}_cand.npy")
    Mf, Mt, miss = [], [], 0
    for i, q in enumerate(d["queries"]):
        k = (s, tuple(np.round(q["centre_xyz_m"], 3)), round(q["world_yaw_deg"], 1))
        if k not in key:
            miss += 1; continue
        gt = d["truth"][i]; ok = np.linalg.norm(d["xy"] - gt[:2], axis=1) <= 1.0
        zv = np.asarray(d["scores"][i, 0]); za_f = np.asarray(d["scores"][i, 1])
        za_t = standardized(np.einsum("cyd,d->cy", cand, z["ot"][key[k]]))
        Mf.append([bool(ok[int(((1 - w) * zv + w * za_f).argmax()) // 36]) for w in W])
        Mt.append([bool(ok[int(((1 - w) * zv + w * za_t).argmax()) // 36]) for w in W])
    Mf, Mt = np.array(Mf), np.array(Mt)
    res[s] = dict(n=int(len(Mf)), unmatched=miss, furnished_w010=float(Mf[:, 2].mean()), twin_w010=float(Mt[:, 2].mean()),
                  twin_w015=float(Mt[:, 3].mean()), furnished_ac=float(Mf[:, -1].mean()), twin_ac=float(Mt[:, -1].mean()),
                  vision=float(Mf[:, 0].mean()), gain_w010=float(Mt[:, 2].mean() - Mf[:, 2].mean()),
                  oracle_w_furnished=float(Mf.any(1).mean()), oracle_w_twin=float(Mt.any(1).mean()))
    print(s, res[s], flush=True)
(OUT / "oracle_twin_train.json").write_text(json.dumps(res, indent=2))
