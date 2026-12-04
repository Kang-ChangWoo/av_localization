#!/usr/bin/env python3
"""Can anything GT-free predict which way the fusion weight should move?

Labels (from diagnose_records.pkl): among queries fixed w misses but some w hits,
y = 1 if the query needs MORE acoustic weight, 0 if LESS. Also y2 = "fixed w fails".
Feature sets (fit on val, evaluate on test, numpy logistic regression):
  ctx      the 5 score statistics the gates used (reference)
  furn     furniture evidence: residuals between predicted rays and the floorplan ranges
           at the fixed-fusion argmax pose: mean/max positive residual (wall beyond the
           predicted surface = furniture in view), fraction > 0.5 m, mean predicted depth
  emb      the frozen acoustic query embedding o (128)
  all      everything
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import torch

import stage3_adapt as S3
from common import OUT

W = np.round(np.arange(0, 1.0001, 0.05), 2); j0 = 2   # w = 0.10
dev = S3.dev


def feats(split):
    S3.RAY_SOURCE[split] = "true" if split != "test" else "recovered"
    scenes = S3.load_split(split)
    F = {"ctx": [], "furn": [], "emb": []}
    ref = S3.Fusion(0.1).to(dev)
    for sc in scenes:
        for b in range(0, sc.n, 16):
            idx = torch.arange(b, min(b + 16, sc.n), device=dev)
            zv, za, ctx = ref.scores(sc, idx)
            f = 0.9 * zv + 0.1 * za
            k = f.argmax(1); c, y = k // 36, k % 36
            Wc = sc.W[c, y]                                   # (B,11) floorplan ranges at the chosen pose
            res = Wc - sc.rays[idx]                           # >0: wall beyond predicted surface
            furn = torch.stack([res.clamp_min(0).mean(1), res.clamp_min(0).max(1).values, (res > 0.5).float().mean(1),
                                res.abs().mean(1), sc.rays[idx].mean(1) / 5, sc.beta[idx].std(1)], 1)
            F["ctx"].append(ctx.cpu().numpy()); F["furn"].append(furn.cpu().numpy()); F["emb"].append(sc.obs[idx].cpu().numpy())
    return {k: np.concatenate(v) for k, v in F.items()}


def logreg(Xtr, ytr, Xte, l2=1e-2, steps=4000, lr=0.1):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; A = (Xtr - mu) / sd; B = (Xte - mu) / sd
    w = np.zeros(A.shape[1]); b = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(A @ w + b))); w -= lr * (A.T @ (p - ytr) / len(ytr) + l2 * w); b -= lr * (p - ytr).mean()
    return (B @ w + b > 0).astype(int), 1 / (1 + np.exp(-(B @ w + b)))


def main():
    val, test = pickle.load(open(OUT / "diagnose_records.pkl", "rb"))
    Fv, Ft = feats("val"), feats("test")
    wv = np.array([r["w_ok"] for r in val]); wt = np.array([r["w_ok"] for r in test])
    out = {}
    for name in ("ctx", "furn", "emb", "ctx+furn", "all"):
        pick = lambda F: np.concatenate([F[k] for k in (name.split("+") if name != "all" else ("ctx", "furn", "emb"))], 1)
        Xv, Xt = pick(Fv), pick(Ft)
        # direction among rescuable
        mv = wv.any(1) & ~wv[:, j0]; mt = wt.any(1) & ~wt[:, j0]
        yv = np.array([W[np.nonzero(r)[0]].min() > W[j0] for r in wv[mv]]).astype(int)
        yt = np.array([W[np.nonzero(r)[0]].min() > W[j0] for r in wt[mt]]).astype(int)
        pd, _ = logreg(Xv[mv], yv, Xt[mt])
        # failure of fixed w (all queries)
        fv, ft = (~wv[:, j0]).astype(int), (~wt[:, j0]).astype(int)
        pf, prob = logreg(Xv, fv, Xt)
        order = np.argsort(prob); ranks = np.empty(len(prob)); ranks[order] = np.arange(len(prob))
        n1, n0 = ft.sum(), len(ft) - ft.sum(); auc_ = (ranks[ft == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)
        out[name] = dict(direction_acc=float((pd == yt).mean()), direction_majority=float(max(yt.mean(), 1 - yt.mean())),
                         n_dir=int(len(yt)), fail_acc=float((pf == ft).mean()), fail_majority=float(max(ft.mean(), 1 - ft.mean())),
                         fail_auc=float(auc_), dim=int(Xv.shape[1]))
        print(name, out[name], flush=True)
    (OUT / "diag_gate_features.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
