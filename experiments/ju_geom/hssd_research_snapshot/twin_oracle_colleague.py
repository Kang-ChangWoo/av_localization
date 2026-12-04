#!/usr/bin/env python3
"""Cycle 10 oracle: furniture-mismatch ceiling for the STRONG (colleague, 116-scene) encoder.

Same protocol as cycle 1 (oracle_twin.py) but with the colleague full-scene encoder: on the 3 pilot
val scenes, each furnished query RIR is replaced by its floorplan-rendered twin at the same pose and
heading. Bank (emb_colleague/val), vision scores and queries stay fixed. Reports acoustic-only and
fused (val-grid w) R@1m for furnished vs twin queries, with a paired CI on the gap, next to the
cycle-1 numbers for the frozen 12-scene encoder (acoustic 28.9 -> 57.9, gap +29.0 [26.1, 32.0]).
CPU only.
"""
from __future__ import annotations

import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(16)
JU = Path(__file__).resolve().parents[1]
ROOT = JU / "workspace" / "hssd_root"
SNAP = ROOT / "AcousticContrastive/tools/full_dense_val/ccc4a5b23d16a997"
sys.path.insert(0, str(SNAP)); sys.path.insert(1, str(JU / "hssd_research")); sys.path.insert(2, str(JU / "code"))
from acoustic_branch.evaluation import standardized
from common import OUT, V1, load_scene, paired_ci
from colleague_encoder_eval import load_model, query_feats, encode

W = np.round(np.arange(0, 1.0001, 0.05), 2)


def main():
    model = load_model(); rows = {"observed": [], "twin": []}; err = {"observed": [], "twin": []}
    for e in json.loads((V1 / "bank_index.json").read_text())["scenes"]:
        if e["split"] != "val":
            continue
        s = e["scene_id"]; d = load_scene(V1 / "score_cache" / "val" / s)
        cand = np.load(OUT / "emb_colleague" / "val" / f"{s}_cand.npy"); obs = np.load(OUT / "emb_colleague" / "val" / f"{s}_obs.npy")
        q = json.loads((ROOT / e["observation_schedule_path"]).read_text())["queries"]; assert len(q) == len(obs) == len(d["truth"])
        with ThreadPoolExecutor(16) as ex:
            tf = list(ex.map(lambda x: query_feats(ROOT / x["fp_rir_path"], x["channel_roll"]), q))
        twin = encode(model, tf)
        for name, O in (("observed", obs), ("twin", twin)):
            for i in range(len(q)):
                dist = np.linalg.norm(d["xy"] - d["truth"][i][:2], axis=1); za = standardized(np.einsum("cyd,d->cy", cand, O[i])); zv = np.asarray(d["scores"][i, 0])
                rows[name].append([dist[int(((1 - w) * zv + w * za).argmax()) // 36] <= 1 for w in W]); err[name].append(dist[int(za.argmax()) // 36])
        print(s, {n: round(float((np.array(err[n]) <= 1).mean()) * 100, 1) for n in err}, flush=True)
    res = {}
    for n in rows:
        M = np.array(rows[n]); E = np.array(err[n]); j = int(np.argmax(M.mean(0)))
        res[n] = dict(acoustic_R1=float((E <= 1).mean()), far5=float((E > 5).mean()), fused_best_w=float(W[j]), fused=float(M[:, j].mean()), fused_w015=float(M[:, 3].mean()), oracle_w=float(M.any(1).mean()), n=int(len(E)))
    a, b = np.array(err["twin"]) <= 1, np.array(err["observed"]) <= 1
    res["gap_acoustic"] = float(a.mean() - b.mean()); res["gap_acoustic_ci"] = paired_ci(a, b)
    Mo, Mt = np.array(rows["observed"]), np.array(rows["twin"]); j = int(np.argmax(Mo.mean(0)))
    res["gap_fused_at_observed_w"] = float(Mt[:, j].mean() - Mo[:, j].mean()); res["gap_fused_ci"] = paired_ci(Mt[:, j], Mo[:, j])
    res["frozen_cycle1"] = dict(observed_acoustic=0.289, twin_acoustic=0.579, gap=0.290, gap_ci=[0.261, 0.320], twin_fused=0.812)
    print(json.dumps(res, indent=1)); (OUT / "twin_oracle_colleague.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
