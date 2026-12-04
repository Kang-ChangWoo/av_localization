#!/usr/bin/env python3
"""Stage 2: adaptive fusion of frozen vision and frozen audio scores.

Three forms, every one exactly fixed fusion (w0) before training:
  residual   score(p) = f0(p) + g(phi(p))                      (zero-init output)
  candgate   score(p) = (1-a(p)) z_v(p) + a(p) z_a(p),  a(p) = sigmoid(logit(w0) + g(phi(p)))
  querygate  score(p) = (1-a_q) z_v(p) + a_q z_a(p),    a_q  = sigmoid(logit(w0) + g(ctx_q))
             evaluated on the full (cell, yaw) grid, not only the shortlist
Trained on the train scenes with a listwise soft-target cross-entropy over the
shortlist (target ~ exp(-d^2/2(0.5 m)^2 - dyaw^2/2(30 deg)^2), queries without a
candidate within 1 m carry no gradient). Epoch chosen on val scene-macro R@1m
(ties: R@1m/30deg, then val loss). Test is evaluated once per (variant, seed).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from common import OUT, metrics, paired_ci

COLS = {"F0": range(0, 8), "F1": range(8, 12), "F2": range(12, 17), "F3": range(17, 23),
        "F4": range(23, 25), "ctx": range(25, 30), "F5": range(30, 34)}
F0_COL = 2   # raw fixed-fusion score, never normalised
ZV_COL, ZA_COL = 0, 1


def load(tag):
    z = np.load(OUT / f"{tag}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def select_cols(groups):
    return [c for g in groups for c in COLS[g]]


class Head(torch.nn.Module):
    def __init__(self, d, h=32):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Linear(h, h),
                                       torch.nn.ReLU(), torch.nn.Linear(h, 1))
        torch.nn.init.zeros_(self.net[-1].weight); torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def targets(D):
    t = -(np.where(np.isfinite(D["dist"]), D["dist"], 1e3) ** 2) / (2 * 0.5 ** 2) - (D["yaw_err"] ** 2) / (2 * 30.0 ** 2)
    t = np.where(D["mask"], t, -np.inf)
    t = t - t.max(1, keepdims=True); q = np.exp(t); q /= q.sum(1, keepdims=True)
    usable = (np.where(D["mask"], D["dist"], np.inf) <= 1.0).any(1)
    return q.astype(np.float32), usable


def logit(w):
    return float(np.log(w / (1 - w)))


def fuse(model, X, f0, zv, za, form, w0):
    if model is None:
        return f0
    if form == "residual":
        return f0 + model(X)
    g = model(X)
    if form == "querygate":
        g = g[:, :1]                                  # context features are identical across the shortlist
    a = torch.sigmoid(logit(w0) + g)
    return (1 - a) * zv + a * za


def predict(model, X, f0, mask, dev, zv=None, za=None, form="residual", w0=0.1):
    with torch.no_grad():
        s = fuse(model, X, f0, zv, za, form, w0)
        s = torch.where(mask, s, torch.full_like(s, -1e9))
        return s.argmax(1).cpu().numpy()


def evaluate(D, k):
    e = D["dist"][np.arange(len(k)), k]; ye = D["yaw_err"][np.arange(len(k)), k]
    m = metrics(e, ye)
    per = {s: float((e[D["scene"] == s] <= 1).mean()) for s in np.unique(D["scene"])}
    m["scene_macro_R@1m"] = float(np.mean(list(per.values()))); m["per_scene_R@1m"] = per
    return m, e, ye


def fullgrid_querygate(model, X, w0, D):
    """Exact full-grid evaluation of a query-level weight on the v1 score caches."""
    from common import load_scene, scene_dirs
    with torch.no_grad():
        a = torch.sigmoid(logit(w0) + model(X)[:, 0]).cpu().numpy()
    E, Y = [], []
    i = 0
    for folder in scene_dirs("test"):
        d = load_scene(folder)
        for q in range(len(d["truth"])):
            assert D["scene"][i] == folder.name and D["qidx"][i] == q
            sc = np.asarray(d["scores"][q]); f = (1 - a[i]) * sc[0] + a[i] * sc[1]
            k = int(f.argmax()); c, y = divmod(k, 36)
            gt = d["truth"][q]
            E.append(float(np.linalg.norm(d["xy"][c] - gt[:2]))); Y.append(float(abs((y * 10 - gt[2] + 180) % 360 - 180)))
            i += 1
    return metrics(np.array(E), np.array(Y))


def run(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sfx = f"_w{args.w0:.2f}_M{args.M}"
    tail = ("_shufgeom" if args.shuffle_geometry else "") + ("_shufac" if args.shuffle_acoustic else "")
    tr, va, te = (load(f"stage2_{s}{sfx}{tail}") for s in ("train", "val", "test"))
    cols = select_cols(args.groups)
    mu = tr["feats"][tr["mask"]][:, cols].mean(0); sd = tr["feats"][tr["mask"]][:, cols].std(0) + 1e-6
    T = lambda D: (torch.tensor((D["feats"][..., cols] - mu) / sd, device=dev),
                   torch.tensor(D["feats"][..., F0_COL], device=dev), torch.tensor(D["mask"], device=dev),
                   torch.tensor(D["feats"][..., ZV_COL], device=dev), torch.tensor(D["feats"][..., ZA_COL], device=dev))
    Xtr, Ftr, Mtr, Vtr, Atr = T(tr); Xva, Fva, Mva, Vva, Ava = T(va); Xte, Fte, Mte, Vte, Ate = T(te)
    form, w0 = args.form, args.w0
    P = lambda m, X, F, M, V, A: predict(m, X, F, M, dev, V, A, form, w0)
    qtr, use = targets(tr); qva, _ = targets(va)
    qtr = torch.tensor(qtr, device=dev); qva_t = torch.tensor(qva, device=dev)
    idx = np.nonzero(use)[0]
    fixed_val, _, _ = evaluate(va, P(None, Xva, Fva, Mva, Vva, Ava))
    fixed_test, e_fix, _ = evaluate(te, P(None, Xte, Fte, Mte, Vte, Ate))
    results = []
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        model = Head(len(cols), args.hidden).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        best = (fixed_val["scene_macro_R@1m"], fixed_val["R@1m30deg"], 0.0); best_state, best_ep = None, 0
        hist = []
        for ep in range(1, args.epochs + 1):
            model.train(); perm = np.random.permutation(idx)
            for b in range(0, len(perm), args.batch):
                j = torch.tensor(perm[b:b + args.batch], device=dev)
                s = fuse(model, Xtr[j], Ftr[j], Vtr[j], Atr[j], form, w0); s = torch.where(Mtr[j], s, torch.full_like(s, -1e9))
                loss = -(qtr[j] * torch.log_softmax(s, 1)).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                s = fuse(model, Xva, Fva, Vva, Ava, form, w0); s = torch.where(Mva, s, torch.full_like(s, -1e9))
                vloss = float(-(qva_t * torch.log_softmax(s, 1)).sum(1).mean())
            m, _, _ = evaluate(va, P(model, Xva, Fva, Mva, Vva, Ava))
            hist.append(dict(epoch=ep, val_macro=m["scene_macro_R@1m"], val_joint=m["R@1m30deg"], val_loss=vloss))
            key = (m["scene_macro_R@1m"], m["R@1m30deg"], -vloss)
            if key > best:
                best, best_ep = key, ep; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict(best_state); k = P(model, Xte, Fte, Mte, Vte, Ate)
        else:
            k = P(None, Xte, Fte, Mte, Vte, Ate)   # init (== fixed) selected on val
        mt, e, ye = evaluate(te, k)
        extra = {}
        if form in ("querygate", "candgate") and best_state is not None:
            with torch.no_grad():
                g = model(Xte)
                a = torch.sigmoid(logit(w0) + (g[:, :1] if form == "querygate" else g))
                a = torch.where(Mte, a.expand_as(Mte), torch.full_like(Fte, float("nan")))
            extra["test_weight_mean"] = float(torch.nanmean(a)); extra["test_weight_p10_p90"] = [
                float(torch.nanquantile(a[Mte], .1)), float(torch.nanquantile(a[Mte], .9))]
        if form == "querygate" and best_state is not None:
            extra["test_fullgrid"] = fullgrid_querygate(model, Xte, w0, te)
        results.append(dict(seed=seed, best_epoch=best_ep, **extra, val_macro=best[0], test=mt,
                            delta_vs_fixed=float((e <= 1).mean() - (e_fix <= 1).mean()),
                            ci_vs_fixed=paired_ci(e <= 1, e_fix <= 1), history=hist))
        print(args.name, "seed", seed, "best_ep", best_ep, "val", round(100 * best[0], 1),
              "test R@1m", round(100 * mt["R@1m"], 1), "fixed", round(100 * fixed_test["R@1m"], 1), flush=True)
    summary = dict(name=args.name, form=args.form, groups=args.groups, shuffle_geometry=args.shuffle_geometry,
                   shuffle_acoustic=args.shuffle_acoustic, w0=args.w0, M=args.M,
                   params=sum(p.numel() for p in Head(len(cols), args.hidden).parameters()),
                   fixed=dict(val=fixed_val, test=fixed_test),
                   test_R1_mean=float(np.mean([r["test"]["R@1m"] for r in results])),
                   test_R1_std=float(np.std([r["test"]["R@1m"] for r in results])),
                   val_macro_mean=float(np.mean([r["val_macro"] for r in results])), runs=results)
    (OUT / "stage2_runs").mkdir(exist_ok=True)
    (OUT / "stage2_runs" / f"{args.name}.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True); p.add_argument("--groups", nargs="+", required=True)
    p.add_argument("--w0", type=float, required=True); p.add_argument("--M", type=int, default=20)
    p.add_argument("--shuffle-geometry", action="store_true")
    p.add_argument("--shuffle-acoustic", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=40); p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--form", choices=["residual", "candgate", "querygate"], default="candgate")
    p.add_argument("--evaluate-test", action="store_true", required=True, help="Historical protocol, run only after a documented Go.")
    run(p.parse_args())
