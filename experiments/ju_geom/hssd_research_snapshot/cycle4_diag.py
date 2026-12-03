#!/usr/bin/env python3
"""Cycle-4 diagnostics (CPU, cached scores only).

A. Evaluation reliability: with 3 test scenes, how large must a true effect be before a
   scene-clustered test can see it? Scene-level bootstrap of the fixed-w R@1m and of a paired
   delta; per-scene spread; the minimum detectable paired delta at 95 % for n_scenes = 3.
B. Encoder intrinsic resolution with the proxy-twin query (no furniture mismatch): where does the
   acoustic-only argmax land? recall at 0.5/1/2/5 m, yaw error at the true cell, near-miss (<2 m)
   vs far confusion (>5 m), and how often the true cell is within the top-k of the acoustic field.
"""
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
from common import OUT, ROOT, V1, load_scene, scene_dirs

rng = np.random.default_rng(0)


def part_a():
    res = {}
    for split in ("val", "test"):
        ok, scn = [], []
        for folder in scene_dirs(split):
            d = load_scene(folder)
            for i in range(len(d["truth"])):
                sc = np.asarray(d["scores"][i]); f = 0.9 * sc[0] + 0.1 * sc[1]
                ok.append(np.linalg.norm(d["xy"][int(f.argmax()) // 36] - d["truth"][i][:2]) <= 1.0); scn.append(folder.name)
        ok, scn = np.array(ok), np.array(scn); scenes = np.unique(scn)
        per = {s: float(ok[scn == s].mean()) for s in scenes}
        # scene-cluster bootstrap of the level
        lv = [np.concatenate([ok[scn == s] for s in rng.choice(scenes, len(scenes))]).mean() for _ in range(5000)]
        # minimum detectable paired delta: simulate a module that flips a fraction p of queries
        # to correct uniformly, but with scene-level heterogeneity sd_s; find p whose 95% cluster CI excludes 0
        def mdd(sd_scene=0.03):
            for p in np.arange(0.005, 0.2, 0.005):
                lows = []
                for _ in range(300):
                    d = np.concatenate([np.full((scn == s).sum(), p + rng.normal(0, sd_scene)) for s in scenes])
                    boots = [np.concatenate([d[scn == s] for s in rng.choice(scenes, len(scenes))]).mean() for _ in range(200)]
                    lows.append(np.quantile(boots, .025))
                if np.mean(np.array(lows) > 0) >= 0.8:
                    return float(p)
            return None
        res[split] = dict(n=int(len(ok)), scenes=len(scenes), per_scene_R1=per, spread=float(max(per.values()) - min(per.values())),
                          cluster_ci=[float(np.quantile(lv, .025)), float(np.quantile(lv, .975))],
                          query_ci_halfwidth=float(1.96 * np.sqrt(ok.mean() * (1 - ok.mean()) / len(ok))),
                          min_detectable_delta_scene_sd3=mdd(0.03), min_detectable_delta_scene_sd1=mdd(0.01))
        print("A", split, res[split], flush=True)
    return res


def part_b():
    cfg = read(V1 / "config.json"); index = read(V1 / "bank_index.json")
    st = torch.load(ROOT / cfg["acoustic_checkpoint"], map_location="cpu", weights_only=False)
    model = AcousticEncoder(**cfg["acoustic_model"]).eval(); model.load_state_dict(st["model"])
    twins = fp_twin_bank(); out = {"furnished": [], "twin": []}
    for entry in index["scenes"]:
        if entry["split"] != "val":
            continue
        s = entry["scene_id"]; d = load_scene(V1 / "score_cache" / "val" / s); cand = np.load(OUT / "emb" / "val" / f"{s}_cand.npy")
        tw = [roll_features(np.asarray(e[j]), np.asarray(c[j]), q["channel_roll"]) for q in d["queries"] for (e, c, j) in [twins[q["fp_rir_path"]]]]
        twin = pe.encode(model, np.stack([t[0] for t in tw]), np.stack([t[1] for t in tw]), torch.device("cpu"))
        for i, q in enumerate(d["queries"]):
            gt = d["truth"][i]; dist = np.linalg.norm(d["xy"] - gt[:2], axis=1); g = int(dist.argmin())
            for name, za in (("furnished", np.asarray(d["scores"][i, 1])), ("twin", standardized(np.einsum("cyd,d->cy", cand, twin[i])))):
                k = int(za.argmax()); c, y = divmod(k, 36); axy = za.max(1)
                out[name].append(dict(err=float(dist[c]), yaw_err=float(abs((y * 10 - gt[2] + 180) % 360 - 180)),
                                      yaw_err_at_gt=float(abs((int(za[g].argmax()) * 10 - gt[2] + 180) % 360 - 180)),
                                      rank_gt=int((axy > axy[g]).sum()) + 1, n=len(axy)))
    res = {}
    for name, R in out.items():
        e = np.array([r["err"] for r in R]); rk = np.array([r["rank_gt"] for r in R]); ye = np.array([r["yaw_err_at_gt"] for r in R])
        res[name] = dict(n=len(e), **{f"R@{t}m": float((e <= t).mean()) for t in (0.5, 1, 2, 5)}, median_err=float(np.median(e)),
                         near_miss_1to2m=float(((e > 1) & (e <= 2)).mean()), far_gt5m=float((e > 5).mean()),
                         gt_in_top={k: float((rk <= k).mean()) for k in (1, 3, 10, 50)}, median_rank=float(np.median(rk)),
                         yaw_within30_at_gt=float((ye <= 30).mean()))
        print("B", name, res[name], flush=True)
    return res


if __name__ == "__main__":
    res = dict(A=part_a(), B=part_b())
    (OUT / "cycle4_diag.json").write_text(json.dumps(res, indent=2))
