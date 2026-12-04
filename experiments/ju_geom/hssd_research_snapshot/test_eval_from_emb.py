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
from pathlib import Path

import numpy as np

JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
from acoustic_branch.evaluation import standardized
from common import OUT, ROOT, V1, load_scene, paired_ci

TEST_EVAL = ROOT / "AcousticContrastive/pilots/scene_subset_v1/corrected_yup_v2/evaluation"


def per_query(tag, w):
    ok_w, ok_10, err, scn = [], [], [], []
    for e in json.loads((TEST_EVAL / "bank_index.json").read_text())["scenes"]:
        s = e["scene_id"]; d = load_scene(V1 / "score_cache" / "test" / s)
        cand = np.load(OUT / (f"emb_{tag}" if tag else "emb") / "test" / f"{s}_cand.npy"); obs = np.load(OUT / (f"emb_{tag}" if tag else "emb") / "test" / f"{s}_obs.npy")
        q = json.loads((ROOT / e["observation_schedule_path"]).read_text())["queries"]
        assert cand.shape[0] == len(d["xy"]) and len(obs) == len(q) == len(d["truth"]), (tag, s, cand.shape, obs.shape, len(q))
        assert np.allclose([[x["centre_xyz_m"][0], x["centre_xyz_m"][2]] for x in q], np.asarray(d["truth"])[:, :2], atol=1e-4), "query order mismatch"
        for i in range(len(obs)):
            dist = np.linalg.norm(d["xy"] - d["truth"][i][:2], axis=1)
            za = standardized(np.einsum("cyd,d->cy", cand, obs[i])); zv = np.asarray(d["scores"][i, 0])
            ok_w.append(dist[int(((1 - w) * zv + w * za).argmax()) // 36] <= 1.0); ok_10.append(dist[int((0.9 * zv + 0.1 * za).argmax()) // 36] <= 1.0)
            err.append(dist[int(za.argmax()) // 36]); scn.append(s)
    return np.array(ok_w), np.array(ok_10), np.array(err), np.array(scn)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoders", nargs="+", required=True, help="name=emb_tag:val_w ; first is the reference"); p.add_argument("--tag", default="")
    a = p.parse_args(); res = {}; ref = None
    for spec in a.encoders:
        name, rest = spec.split("=", 1); tag, w = rest.split(":"); w = float(w)
        okw, ok10, err, scn = per_query(tag, w); ac = err <= 1
        r = dict(w=w, test_fused=float(okw.mean()), test_fused_w010=float(ok10.mean()), test_acoustic=float(ac.mean()), test_far5=float((err > 5).mean()),
                 per_scene_fused={s: float(okw[scn == s].mean()) for s in np.unique(scn)}, per_scene_acoustic={s: float(ac[scn == s].mean()) for s in np.unique(scn)}, n=int(len(err)))
        if ref is None:
            ref = (okw, ac)
        else:
            r["fused_delta_vs_ref"] = float(okw.mean() - ref[0].mean()); r["ci"] = paired_ci(okw, ref[0])
            r["acoustic_delta_vs_ref"] = float(ac.mean() - ref[1].mean()); r["ci_acoustic"] = paired_ci(ac, ref[1])
        res[name] = r; print(name, json.dumps(r), flush=True)
    (OUT / f"test_eval_from_emb{a.tag}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
