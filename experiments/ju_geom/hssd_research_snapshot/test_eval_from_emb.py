#!/usr/bin/env python3
"""One-shot TEST comparison of acoustic encoders from dumped embeddings (no re-encoding).

Each encoder has outputs/hssd_research/emb_<tag>/test/<scene>_{cand,obs}.npy in the pilot layout
((cells,36,128) and (n_queries,128), same cell/query order as the pilot score cache, asserted via the
observation schedule positions). Vision z-scores come from the cached test score maps. The fusion
weight for each encoder is FIXED from its own val selection (passed on the command line), so test is
touched exactly once per encoder. Reports acoustic-only, fused at the given w (and at w=0.10), far
confusion, per-scene numbers, and paired scene-cluster CIs vs the first (reference) encoder.
"""
from __future__ import annotations

import argparse, json, sys

import numpy as np

from hssd_paths import JU
sys.path.insert(0, str(JU / "code"))
from acoustic_branch.evaluation import standardized
from common import OUT, ROOT, V1, load_scene, paired_scene_ci, require_query_order

TEST_EVAL = ROOT / "AcousticContrastive/pilots/scene_subset_v1/corrected_yup_v2/evaluation"


def per_query(tag, w):
    ok_w, ok_10, err, scn = [], [], [], []
    for e in json.loads((TEST_EVAL / "bank_index.json").read_text())["scenes"]:
        s = e["scene_id"]; d = load_scene(V1 / "score_cache" / "test" / s)
        cand = np.load(OUT / (f"emb_{tag}" if tag else "emb") / "test" / f"{s}_cand.npy"); obs = np.load(OUT / (f"emb_{tag}" if tag else "emb") / "test" / f"{s}_obs.npy")
        q = json.loads((ROOT / e["observation_schedule_path"]).read_text())["queries"]
        require_query_order(d["truth"], [x["centre_xyz_m"] for x in q], [x["world_yaw_deg"] for x in q])
        if cand.shape[:2] != (len(d["xy"]), 36) or len(obs) != len(q):
            raise ValueError(f"Embedding shapes do not match the score cache for {tag}/{s}")
        for i in range(len(obs)):
            dist = np.linalg.norm(d["xy"] - d["truth"][i][:2], axis=1)
            za = standardized(np.einsum("cyd,d->cy", cand, obs[i])); zv = np.asarray(d["scores"][i, 0])
            ok_w.append(dist[int(((1 - w) * zv + w * za).argmax()) // 36] <= 1.0); ok_10.append(dist[int((0.9 * zv + 0.1 * za).argmax()) // 36] <= 1.0)
            err.append(dist[int(za.argmax()) // 36]); scn.append(s)
    return np.array(ok_w), np.array(ok_10), np.array(err), np.array(scn)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoders", nargs="+", required=True, help="name=emb_tag:val_w ; first is the reference"); p.add_argument("--tag", default="")
    p.add_argument("--evaluate-test", action="store_true", required=True,
                   help="Run the held-out evaluation after a documented Go and fixed val weights.")
    a = p.parse_args(); res = {}; ref = None
    result = OUT / f"test_eval_from_emb{a.tag}.json"
    if result.exists():
        p.error(f"Test result already exists: {result}")
    encoders = {}
    for spec in a.encoders:
        name, rest = spec.split("=", 1); tag, w = rest.split(":"); w = float(w)
        if not 0 <= w <= 1 or name in encoders:
            p.error("Use unique names and val weights in [0, 1]")
        encoders[name] = tag, w
    for name, (tag, w) in encoders.items():
        okw, ok10, err, scn = per_query(tag, w); ac = err <= 1
        r = dict(w=w, test_fused=float(okw.mean()), test_fused_w010=float(ok10.mean()), test_acoustic=float(ac.mean()), test_far5=float((err > 5).mean()),
                 per_scene_fused={s: float(okw[scn == s].mean()) for s in np.unique(scn)}, per_scene_acoustic={s: float(ac[scn == s].mean()) for s in np.unique(scn)}, n=int(len(err)))
        if ref is None:
            ref = (okw, ac, scn)
        else:
            r["fused_delta_vs_ref"] = float(okw.mean() - ref[0].mean()); r["ci"] = paired_scene_ci(okw, ref[0], scn, ref[2])
            r["acoustic_delta_vs_ref"] = float(ac.mean() - ref[1].mean()); r["ci_acoustic"] = paired_scene_ci(ac, ref[1], scn, ref[2])
        res[name] = r; print(name, json.dumps(r), flush=True)
    with result.open("x") as handle:
        json.dump(res, handle, indent=2)


if __name__ == "__main__":
    main()
