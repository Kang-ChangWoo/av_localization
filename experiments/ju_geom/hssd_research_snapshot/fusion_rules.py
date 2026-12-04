#!/usr/bin/env python3
"""H8: is the fixed LINEAR z-score sum the limitation? Training-free alternative combination rules on
dumped embeddings (val selects each rule's single hyper-parameter; test touched once per rule).

Rules (all per query, over the 0.2 m x 36-yaw bank):
  linear      (1-w) z_v + w z_a                          [reference: the pilot fusion]
  minmax      (1-w) mm(s_v) + w mm(s_a)                  min-max normalised instead of z-scored
  rank        (1-w) r_v + w r_a                          rank-normalised (0..1) scores
  rrf         1/(k+rank_v) + 1/(k+rank_a)                reciprocal-rank fusion, k selected on val
  topk_z      z over the vision top-K cells only, acoustic re-standardised inside that set, then linear w=.10 (K selected)
  product     softmax(z_v/T) * softmax(z_a/T) with per-query cell marginals over yaw (yaw-marginal product), T selected
  gate_margin w = w_lo if vision margin (top1-top2 of cell max) > m else w_hi  — a 1-feature hard gate (m selected, w_lo/hi from val grid)
Pre-registered: Go only if a rule beats linear on test by >= 4.5 pt (3-scene detectability); otherwise Kill.
"""
from __future__ import annotations

import argparse, json, sys

import numpy as np

from hssd_paths import JU
sys.path.insert(0, str(JU / "code"))
from acoustic_branch.evaluation import standardized
from common import OUT, ROOT, V1, load_scene, paired_ci, require_query_order

TEST_EVAL = ROOT / "AcousticContrastive/pilots/scene_subset_v1/corrected_yup_v2/evaluation"
W = np.round(np.arange(0, 1.0001, 0.05), 2)


def load(tag, split):
    emb = OUT / (f"emb_{tag}" if tag else "emb") / split
    idx = json.loads((V1 / "bank_index.json").read_text())["scenes"] if split == "val" else json.loads((TEST_EVAL / "bank_index.json").read_text())["scenes"]
    out = []
    for e in idx:
        if split == "val" and e["split"] != "val":
            continue
        s = e["scene_id"]; d = load_scene(V1 / "score_cache" / split / s); cand = np.load(emb / f"{s}_cand.npy"); obs = np.load(emb / f"{s}_obs.npy")
        queries = json.loads((ROOT / e["observation_schedule_path"]).read_text())["queries"]
        require_query_order(d["truth"], [q["centre_xyz_m"] for q in queries], [q["world_yaw_deg"] for q in queries])
        if cand.shape[:2] != (len(d["xy"]), 36) or len(obs) != len(queries):
            raise ValueError(f"Embedding shapes do not match the score cache for {split}/{s}")
        for i in range(len(obs)):
            dist = np.linalg.norm(d["xy"] - d["truth"][i][:2], axis=1)
            out.append((np.einsum("cyd,d->cy", cand, obs[i]).astype(np.float32), np.asarray(d["scores"][i, 0], np.float32), dist.astype(np.float32)))
    return out


def ok(score, dist):
    return dist[int(np.argmax(score)) // 36] <= 1.0


def mm(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-9)


def ranknorm(x):
    r = np.empty(x.size); r[np.argsort(x.ravel())] = np.arange(x.size); return (r / (x.size - 1)).reshape(x.shape)


def rules():
    R = {}
    R["linear"] = (W, lambda sa, zv, w: (1 - w) * zv + w * standardized(sa))
    R["minmax"] = (W, lambda sa, zv, w: (1 - w) * mm(zv) + w * mm(sa))
    R["rank"] = (W, lambda sa, zv, w: (1 - w) * ranknorm(zv) + w * ranknorm(sa))
    def rrf(sa, zv, k):
        rv = zv.size - ranknorm(zv) * (zv.size - 1); ra = sa.size - ranknorm(sa) * (sa.size - 1); return 1 / (k + rv) + 1 / (k + ra)
    R["rrf"] = (np.array([1, 10, 60, 300, 1000, 3000]), rrf)
    def topk(sa, zv, K):
        cells = np.argsort(zv.max(1))[::-1][: int(K)]; out = np.full(zv.shape, -1e9, np.float32)
        za = standardized(sa[cells]); out[cells] = 0.9 * zv[cells] + 0.1 * za; return out
    R["topk_z"] = (np.array([5, 10, 20, 50, 100, 300]), topk)
    def product(sa, zv, T):
        za = standardized(sa); lv = zv / T - np.logaddexp.reduce(zv.ravel() / T); la = za / T - np.logaddexp.reduce(za.ravel() / T)
        pv = np.logaddexp.reduce(lv, 1); pa = np.logaddexp.reduce(la, 1)     # cell marginals over yaw
        return np.repeat((pv + pa)[:, None], 36, 1) + (lv + la) * 1e-3
    R["product"] = (np.array([0.3, 0.5, 1.0, 2.0]), product)
    return R


def margins(data):
    return np.array([np.sort(zv.max(1))[-1] - np.sort(zv.max(1))[-2] for _, zv, _ in data])


def select_gate(val, linear):
    mv = margins(val)
    hits = np.array([[ok(linear(sa, zv, w), dist) for w in W] for sa, zv, dist in val])
    fallback = int(hits.mean(0).argmax())
    best = None
    for threshold in np.quantile(mv, [.1, .25, .5, .75, .9]):
        confident = mv > threshold
        jl = int(hits[confident].mean(0).argmax()) if confident.any() else fallback
        unsure = ~confident
        jh = int(hits[unsure].mean(0).argmax()) if unsure.any() else fallback
        score = np.where(confident, hits[:, jl], hits[:, jh]).mean()
        if best is None or score > best[0]:
            best = (score, threshold, jl, jh)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="colleague", help="Embedding tag.")
    p.add_argument("--result-suffix", default="", help="Suffix for a separately approved test result.")
    p.add_argument("--evaluate-test", action="store_true", required=True, help="Run only after a documented Go.")
    a = p.parse_args()
    result = OUT / f"fusion_rules_{a.tag or 'frozen'}{a.result_suffix}.json"
    if result.exists():
        p.error(f"Test result already exists: {result}")
    val = load(a.tag, "val")
    configurations = {}
    for name, (grid, rule) in rules().items():
        hits = np.array([[ok(rule(sa, zv, g), dist) for g in grid] for sa, zv, dist in val])
        j = int(np.argmax(hits.mean(0)))
        configurations[name] = (rule, grid[j], hits[:, j].mean())
    linear = configurations["linear"][0]
    v, margin, jl, jh = select_gate(val, linear)

    test = load(a.tag, "test")
    res = {}
    for name, (rule, hyper, score) in configurations.items():
        ok_t = np.array([ok(rule(sa, zv, hyper), dist) for sa, zv, dist in test])
        r = dict(hyper=float(hyper), val=float(score), test=float(ok_t.mean()))
        if name == "linear":
            ref_ok = ok_t
        else:
            r["delta_vs_linear"] = float(ok_t.mean() - ref_ok.mean())
            r["ci"] = paired_ci(ok_t, ref_ok)
        res[name] = r
        print(name, json.dumps(r), flush=True)
    weights = np.where(margins(test) > margin, W[jl], W[jh])
    ok_t = np.array([ok(linear(sa, zv, w), dist) for (sa, zv, dist), w in zip(test, weights, strict=True)])
    r = dict(margin=float(margin), w_confident=float(W[jl]), w_unsure=float(W[jh]), val=float(v),
             test=float(ok_t.mean()), delta_vs_linear=float(ok_t.mean() - ref_ok.mean()), ci=paired_ci(ok_t, ref_ok))
    res["gate_margin"] = r
    print("gate_margin", json.dumps(r), flush=True)
    with result.open("x") as handle:
        json.dump(res, handle, indent=2)


if __name__ == "__main__":
    main()
