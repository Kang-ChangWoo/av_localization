#!/usr/bin/env python3
"""Failure analysis of fixed fusion on the cached v1 score maps (no training).

1. per-query oracle weight: R@1m if every query could pick its own w (gate upper bound),
   the distribution of optimal w, and how predictable it is from GT-free context.
2. failure decomposition at w0: coverage failure (truth not among vision/acoustic modes)
   vs selection failure, and acoustic's rank of the truth among the modes.
3. yaw-marginal acoustic evidence: s = (1-w) z_v(c,y) + w m_T(c), m_T = T*logsumexp_y(z_a/T)
   (T->0: max over yaw), z-scored again; w and T on val.
4. candidate-restricted selection: argmax of the fused score over the union of vision
   top-10 and acoustic top-5 NMS modes (each at its own best yaw) instead of the full bank.
Val is used for every choice; test evaluated once per variant.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from common import OUT, load_scene, metrics, nms_modes, paired_ci, scene_dirs

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
W = np.round(np.arange(0, 1.0001, 0.05), 2)
TS = (0.05, 0.1, 0.25, 0.5, 1.0)


def z(x):
    return (x - x.mean()) / x.std().clamp_min(1e-9)


def per_split(split):
    rec = []
    for folder in scene_dirs(split):
        d = load_scene(folder); xy = torch.tensor(d["xy"], device=dev, dtype=torch.float32)
        for i in range(len(d["truth"])):
            sc = torch.tensor(np.asarray(d["scores"][i]), device=dev); zv, za = sc[0], sc[1]
            gt = d["truth"][i]
            dist = torch.linalg.norm(xy - torch.tensor(gt[:2], device=dev), dim=1)
            ok_cell = dist <= 1.0
            r = dict(scene=folder.name)
            # 1. per-w correctness
            r["w_ok"] = [bool(ok_cell[int(((1 - w) * zv + w * za).reshape(-1).argmax()) // 36]) for w in W]
            # 3. yaw-marginal acoustic
            marg = {}
            for T in TS:
                m = T * torch.logsumexp(za / T, 1); m = z(m)
                marg[T] = [bool(ok_cell[int(((1 - w) * zv + w * m[:, None]).reshape(-1).argmax()) // 36]) for w in W]
            r["marg_ok"] = marg
            # 2./4. modes
            vmax, amax = zv.max(1).values.cpu().numpy(), za.max(1).values.cpu().numpy()
            vm = nms_modes(vmax, d["xy"], 10); am = nms_modes(amax, d["xy"], 5)
            dn = dist.cpu().numpy()
            r["cov_v10"] = bool((dn[vm] <= 1).any()); r["cov_union"] = bool((dn[vm] <= 1).any() or (dn[am] <= 1).any())
            r["ac_rank_gt_among_vmodes"] = int((amax[vm] > amax[vm][dn[vm].argmin()]).sum()) + 1 if r["cov_v10"] else -1
            r["vis_rank_gt_among_vmodes"] = int(dn[vm].argmin()) + 1 if r["cov_v10"] else -1
            union = np.unique(np.concatenate([vm, am]))
            f0 = ((1 - 0.1) * zv + 0.1 * za).max(1).values.cpu().numpy()
            r["union_ok"] = [bool(dn[union[((1 - w) * vmax[union] + w * amax[union]).argmax()]] <= 1) for w in W]
            r["union_ok_joint"] = [bool(dn[union[((1 - w) * zv + w * za)[union].max(1).values.cpu().numpy().argmax()]] <= 1) for w in W]
            # context features (GT-free)
            tv = np.sort(vmax)[::-1]; ta = np.sort(amax)[::-1]
            r["ctx"] = [tv[0] - tv[1], tv[0] - tv[9], ta[0] - ta[1], ta[0] - ta[9], float(np.corrcoef(vmax, amax)[0, 1])]
            rec.append(r)
    return rec


def main():
    import pickle
    cache = OUT / "diagnose_records.pkl"
    if cache.exists():
        val, test = pickle.load(open(cache, "rb"))
    else:
        val, test = per_split("val"), per_split("test")
        pickle.dump((val, test), open(cache, "wb"))
    res = {}
    def R(rec, key, j=None):
        a = np.array([r[key] if j is None else r[key][j] for r in rec]); return float(a.mean())
    wok_v = np.array([r["w_ok"] for r in val]); wok_t = np.array([r["w_ok"] for r in test])
    j0 = int(np.argmax(wok_v.mean(0)))
    res["fixed_w"] = dict(w=float(W[j0]), val=float(wok_v[:, j0].mean()), test=float(wok_t[:, j0].mean()))
    res["oracle_per_query_w"] = dict(val=float(wok_v.any(1).mean()), test=float(wok_t.any(1).mean()),
                                     test_oracle_minus_fixed=float(wok_t.any(1).mean() - wok_t[:, j0].mean()))
    # optimal-w distribution on test (first w that is correct, among queries that fixed w misses but some w hits)
    rescued = wok_t.any(1) & ~wok_t[:, j0]
    opt = [W[np.nonzero(row)[0]].tolist() for row in wok_t[rescued]]
    res["rescuable_by_other_w"] = dict(n=int(rescued.sum()), frac_of_test=float(rescued.mean()),
                                       needs_w_below_fixed=float(np.mean([min(o) < W[j0] for o in opt])),
                                       needs_w_above_fixed=float(np.mean([min(o) > W[j0] for o in opt])),
                                       median_interval_width=float(np.median([max(o) - min(o) for o in opt])))
    # predictability: logistic regression of "needs lower w" vs "needs higher w" from ctx (val fit, test eval)
    def logreg_fit(X, y, steps=3000, lr=0.1):
        mu, sd = X.mean(0), X.std(0) + 1e-9; Xn = (X - mu) / sd
        w = np.zeros(X.shape[1]); b = 0.0
        for _ in range(steps):
            p = 1 / (1 + np.exp(-(Xn @ w + b)))
            w -= lr * (Xn.T @ (p - y) / len(y) + 1e-3 * w); b -= lr * (p - y).mean()
        return lambda Z: ((( (Z - mu) / sd) @ w + b) > 0).astype(int)
    def lab(rec, wok):
        y, X = [], []
        for r, row in zip(rec, wok):
            if row.any() and not row[j0]:
                o = W[np.nonzero(row)[0]]; y.append(int(o.min() > W[j0])); X.append(r["ctx"])
        return np.array(X), np.array(y)
    Xv, yv = lab(val, wok_v); Xt, yt = lab(test, wok_t)
    if len(set(yv)) > 1 and len(yt) > 0:
        pred = logreg_fit(Xv, yv)
        res["direction_predictability"] = dict(n_val=int(len(yv)), n_test=int(len(yt)), test_acc=float((pred(Xt) == yt).mean()),
                                               majority=float(max(yt.mean(), 1 - yt.mean())))
    # 2. failure decomposition at fixed w on test
    fail = ~wok_t[:, j0]
    cov = np.array([r["cov_v10"] for r in test]); covu = np.array([r["cov_union"] for r in test])
    acr = np.array([r["ac_rank_gt_among_vmodes"] for r in test]); vr = np.array([r["vis_rank_gt_among_vmodes"] for r in test])
    res["failures_at_fixed_w"] = dict(n_fail=int(fail.sum()), truth_not_in_vision_top10=int((fail & ~cov).sum()),
                                      of_those_in_acoustic_top5=int((fail & ~cov & covu).sum()),
                                      truth_in_top10_but_missed=int((fail & cov).sum()),
                                      acoustic_ranks_truth_first_among_modes=int((fail & cov & (acr == 1)).sum()),
                                      acoustic_rank_median_when_missed=float(np.median(acr[fail & cov])),
                                      vision_rank_median_when_missed=float(np.median(vr[fail & cov])))
    # 3. yaw-marginal acoustic
    best = None
    for T in TS:
        mv = np.array([r["marg_ok"][T] for r in val])
        j = int(np.argmax(mv.mean(0)))
        if best is None or mv[:, j].mean() > best[0]:
            best = (float(mv[:, j].mean()), T, j)
    mt = np.array([r["marg_ok"][best[1]] for r in test])[:, best[2]]
    res["yaw_marginal_acoustic"] = dict(T=best[1], w=float(W[best[2]]), val=best[0], test=float(mt.mean()),
                                        delta_vs_fixed=float(mt.mean() - wok_t[:, j0].mean()), ci=paired_ci(mt, wok_t[:, j0]))
    # 4. union candidate restriction
    for key in ("union_ok", "union_ok_joint"):
        uv = np.array([r[key] for r in val]); j = int(np.argmax(uv.mean(0)))
        ut = np.array([r[key] for r in test])[:, j]
        res[key] = dict(w=float(W[j]), val=float(uv[:, j].mean()), test=float(ut.mean()),
                        delta_vs_fixed=float(ut.mean() - wok_t[:, j0].mean()), ci=paired_ci(ut, wok_t[:, j0]))
    res["coverage_test"] = dict(vision_top10=float(cov.mean()), union_v10_a5=float(covu.mean()))
    (OUT / "diagnose.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
