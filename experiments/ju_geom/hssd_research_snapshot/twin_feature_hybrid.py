#!/usr/bin/env python3
"""Cycle 11 oracle: WHICH input feature carries the furniture mismatch?

Val 3 scenes, colleague encoder, bank fixed. For every query we have the furnished (observed) features
and the floorplan twin's features: energy E[6,F,T], coherence C[2,6,2,F], envelope N[6,...].
Hybrids replace one feature group (or the early/late half of the energy time axis) of the observed
query by the twin's, encode, and measure acoustic R@1m. The group whose replacement recovers most of
the 27-pt gap is where the mismatch lives. Pre-registered rule in the cycle-11 report. CPU only.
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


def hybrids(o, t):
    e, c, n = o; et, ct, nt = t; T = e.shape[-1]; h = T // 2
    e_early = e.copy(); e_early[..., :h] = et[..., :h]; e_late = e.copy(); e_late[..., h:] = et[..., h:]
    return {"observed": (e, c, n), "twin": (et, ct, nt),
            "E_twin": (et, c, n), "C_twin": (e, ct, n), "N_twin": (e, c, nt),
            "EC_twin": (et, ct, n), "EN_twin": (et, c, nt), "CN_twin": (e, ct, nt),
            "E_early_twin": (e_early, c, n), "E_late_twin": (e_late, c, n)}


def main():
    model = load_model(); ok = {}; shapes = None
    for e in json.loads((V1 / "bank_index.json").read_text())["scenes"]:
        if e["split"] != "val":
            continue
        s = e["scene_id"]; d = load_scene(V1 / "score_cache" / "val" / s); cand = np.load(OUT / "emb_colleague" / "val" / f"{s}_cand.npy")
        q = json.loads((ROOT / e["observation_schedule_path"]).read_text())["queries"]
        with ThreadPoolExecutor(16) as ex:
            of = list(ex.map(lambda x: query_feats(ROOT / x["observed_rir_path"], x["channel_roll"]), q))
            tf = list(ex.map(lambda x: query_feats(ROOT / x["fp_rir_path"], x["channel_roll"]), q))
        shapes = shapes or {k: list(v.shape) for k, v in zip(("E", "C", "N"), of[0])}
        H = [hybrids(o, t) for o, t in zip(of, tf)]
        for name in H[0]:
            emb = encode(model, [h[name] for h in H])
            for i in range(len(q)):
                dist = np.linalg.norm(d["xy"] - d["truth"][i][:2], axis=1); za = standardized(np.einsum("cyd,d->cy", cand, emb[i]))
                ok.setdefault(name, []).append(dist[int(za.argmax()) // 36] <= 1)
        print(s, {k: round(float(np.mean(v[-len(q):])) * 100, 1) for k, v in ok.items()}, flush=True)
    res = {"shapes": shapes}; base = np.array(ok["observed"]); gap = np.array(ok["twin"]).mean() - base.mean()
    for name, v in ok.items():
        v = np.array(v); res[name] = dict(acoustic_R1=float(v.mean()), delta_vs_observed=float(v.mean() - base.mean()), ci=paired_ci(v, base), frac_of_gap=float((v.mean() - base.mean()) / gap))
    print(json.dumps(res, indent=1)); (OUT / "twin_feature_hybrid.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
