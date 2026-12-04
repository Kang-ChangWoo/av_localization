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
from pathlib import Path

import numpy as np

JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
from acoustic_branch.evaluation import standardized
from common import OUT, ROOT, V1, load_scene, paired_ci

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


def gate_margin(data, grid_m, rng=None):
    """hard 1-feature gate: w_lo for confident vision (margin>m) else w_hi; all three chosen on val."""
    def margins(d):
        return np.array([np.sort(zv.max(1))[-1] - np.sort(zv.max(1))[-2] for _, zv, _ in d])
    return margins


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--tag", default="colleague"); a = p.parse_args()
    val, test = load(a.tag, "val"), load(a.tag, "test"); res = {}; ref_ok = None
    for name, (grid, f) in rules().items():
        Mv = np.array([[ok(f(sa, zv, g), dist) for g in grid] for sa, zv, dist in val]); j = int(np.argmax(Mv.mean(0)))
        ok_t = np.array([ok(f(sa, zv, grid[j]), dist) for sa, zv, dist in test])
        r = dict(hyper=float(grid[j]), val=float(Mv[:, j].mean()), test=float(ok_t.mean()))
        if ref_ok is None:
            ref_ok = ok_t
        else:
            r["delta_vs_linear"] = float(ok_t.mean() - ref_ok.mean()); r["ci"] = paired_ci(ok_t, ref_ok)
        res[name] = r; print(name, json.dumps(r), flush=True)
    # hard margin gate
    def marg(d): return np.array([np.sort(zv.max(1))[-1] - np.sort(zv.max(1))[-2] for _, zv, _ in d])
    mv, mt = marg(val), marg(test); Mv = np.array([[ok((1 - w) * zv + w * standardized(sa), dist) for w in W] for sa, zv, dist in val])
    Mt = np.array([[ok((1 - w) * zv + w * standardized(sa), dist) for w in W] for sa, zv, dist in test])
    best = None
    for m in np.quantile(mv, [0.1, 0.25, 0.5, 0.75, 0.9]):
        lo, hi = mv > m, mv <= m
        jl, jh = int(np.argmax(Mv[lo].mean(0))), int(np.argmax(Mv[hi].mean(0))); v = (Mv[lo, jl].sum() + Mv[hi, jh].sum()) / len(mv)
        if best is None or v > best[0]: best = (v, m, jl, jh)
    v, m, jl, jh = best; ok_t = np.where(mt > m, Mt[:, jl], Mt[:, jh])
    r = dict(margin=float(m), w_confident=float(W[jl]), w_unsure=float(W[jh]), val=float(v), test=float(ok_t.mean()), delta_vs_linear=float(ok_t.mean() - ref_ok.mean()), ci=paired_ci(ok_t, ref_ok))
    res["gate_margin"] = r; print("gate_margin", json.dumps(r), flush=True)
    (OUT / f"fusion_rules_{a.tag or 'frozen'}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
