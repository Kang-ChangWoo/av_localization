#!/usr/bin/env python3
"""Cycle 2: strongest simple baseline for furniture invariance on the frozen acoustic embedding.

(a) Diagnosis of the furnished->twin shift in the frozen space: cosine(o_f, o_t), the share of
    the shift explained by its top principal directions (a common shift is what a linear map
    can remove), and how query-specific the rest is.
(b) Linear map P (128x128, init I) trained on TRAIN (furnished, twin) pairs with an in-scene
    InfoNCE (furnished query must be nearest its own twin among the scene's twins), selected on
    VAL in-scene retrieval; then the real criterion: VAL fused R@1m on the candidate bank with
    P applied to the query only (bank frozen) and to both query and bank. Test is run once at
    the end with the val-selected configuration. CPU.
Go/Pivot/Kill (written in the cycle file before this ran): val fused gain vs fixed-w 73.6:
    >= +3 Go, +1..+3 Pivot, < +1 Kill.
"""
from __future__ import annotations

import argparse, json

import numpy as np
import torch
import torch.nn.functional as Fn

torch.set_num_threads(8)
from common import OUT, V1, load_scene, scene_dirs, paired_ci, SPLITS

W = np.round(np.arange(0, 1.0001, 0.05), 2)


def load_pairs(split):
    z = np.load(OUT / "emb" / f"twin_pairs_{split}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def in_scene_r1(of, ot, scene, xyz, P=None, both=False):
    hits = tot = 0
    for s in np.unique(scene):
        m = scene == s; q = of[m]; t = ot[m]
        if P is not None:
            q = q @ P; t = t @ P if both else t
        q = q / np.linalg.norm(q, axis=1, keepdims=True); t = t / np.linalg.norm(t, axis=1, keepdims=True)
        j = (q @ t.T).argmax(1); d = np.linalg.norm(xyz[m][j][:, [0, 2]] - xyz[m][:, [0, 2]], axis=1)
        hits += int((d < 1).sum()); tot += int(m.sum())
    return hits / tot


def bank_eval(split, P=None, both=False, w_list=W):
    """Fused R@1m on the candidate bank for every w (queries x w), acoustic-only too."""
    rows = []
    for folder in scene_dirs(split):
        d = load_scene(folder); s = folder.name
        cand = np.load(OUT / "emb" / split / f"{s}_cand.npy"); obs = np.load(OUT / "emb" / split / f"{s}_obs.npy")
        C = cand.reshape(-1, 128)
        if P is not None:
            obs = obs @ P
            if both:
                C = C @ P
        C = C / np.linalg.norm(C, axis=1, keepdims=True); obs = obs / np.linalg.norm(obs, axis=1, keepdims=True)
        for i in range(len(obs)):
            gt = d["truth"][i]; ok = np.linalg.norm(d["xy"] - gt[:2], axis=1) <= 1.0
            a = (C @ obs[i]).reshape(-1, 36); za = (a - a.mean()) / max(a.std(), 1e-9); zv = np.asarray(d["scores"][i, 0])
            rows.append([bool(ok[int(((1 - w) * zv + w * za).argmax()) // 36]) for w in w_list])
    return np.array(rows)


def train_P(tr, va, dim=128, epochs=60, lr=1e-3, tau=0.07, both=False, seed=0):
    torch.manual_seed(seed)
    P = torch.nn.Parameter(torch.eye(dim)); opt = torch.optim.Adam([P], lr=lr)
    of, ot, sc = torch.tensor(tr["of"]), torch.tensor(tr["ot"]), tr["scene"]
    best = (in_scene_r1(va["of"], va["ot"], va["scene"], va["xyz"]), P.detach().clone().numpy(), 0)
    hist = []
    for ep in range(1, epochs + 1):
        tot = 0.0
        for s in np.unique(sc):
            m = torch.tensor(sc == s); q = Fn.normalize(of[m] @ P, dim=1); t = Fn.normalize((ot[m] @ P) if both else ot[m], dim=1)
            logits = q @ t.T / tau; loss = Fn.cross_entropy(logits, torch.arange(len(q)))
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        r1 = in_scene_r1(va["of"], va["ot"], va["scene"], va["xyz"], P.detach().numpy(), both)
        hist.append(dict(epoch=ep, loss=tot / len(np.unique(sc)), val_r1=r1))
        if r1 > best[0]:
            best = (r1, P.detach().clone().numpy(), ep)
    return best, hist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate the frozen validation choice after a documented Go.")
    args = parser.parse_args()
    tr, va = load_pairs("train"), load_pairs("val")
    res = {}
    # (a) shift diagnosis
    for name, D in (("train", tr), ("val", va)):
        of, ot = D["of"], D["ot"]; cos = (of * ot).sum(1) / np.linalg.norm(of, axis=1) / np.linalg.norm(ot, axis=1)
        delta = ot - of; mu = delta.mean(0)
        common = 1 - ((delta - mu) ** 2).sum() / (delta ** 2).sum()
        U, S, Vt = np.linalg.svd(delta - mu, full_matrices=False); ev = S ** 2 / (S ** 2).sum()
        res[f"shift_{name}"] = dict(n=int(len(of)), cos_median=float(np.median(cos)), cos_p10=float(np.quantile(cos, .1)),
                                    shift_norm_median=float(np.median(np.linalg.norm(delta, axis=1))),
                                    var_explained_by_mean_shift=float(common), top8_pc_share_of_residual=float(ev[:8].sum()),
                                    identity_in_scene_r1=in_scene_r1(of, ot, D["scene"], D["xyz"]))
        print(name, res[f"shift_{name}"], flush=True)
    # mean-shift baseline: o_f + mu  (zero-parameter correction learned on train)
    mu = (tr["ot"] - tr["of"]).mean(0)
    res["mean_shift_val_r1"] = in_scene_r1(va["of"] + mu, va["ot"], va["scene"], va["xyz"])
    # (b) linear invariance projection, query-only and query+bank
    base_val = bank_eval("val"); jb = int(np.argmax(base_val.mean(0)))
    res["val_fused_identity"] = dict(best_w=float(W[jb]), r1=float(base_val[:, jb].mean()), acoustic_only=float(base_val[:, -1].mean()))
    print("val fused identity", res["val_fused_identity"], flush=True)
    for both in (False, True):
        (r1, P, ep), hist = train_P(tr, va, both=both)
        M = bank_eval("val", P, both); j = int(np.argmax(M.mean(0)))
        tag = "query+bank" if both else "query_only"
        res[f"P_{tag}"] = dict(val_in_scene_r1=r1, best_epoch=ep, history=hist[:5] + hist[-3:],
                               val_fused=dict(best_w=float(W[j]), r1=float(M[:, j].mean()), at_w010=float(M[:, 2].mean()),
                                              acoustic_only=float(M[:, -1].mean()),
                                              gain_vs_identity=float(M[:, j].mean() - base_val[:, jb].mean()),
                                              ci=paired_ci(M[:, j], base_val[:, jb])))
        np.save(OUT / "emb" / f"invariance_P_{tag}.npy", P)
        print(tag, json.dumps(res[f"P_{tag}"]["val_fused"]), "in-scene r1", round(r1, 4), "ep", ep, flush=True)
    if args.evaluate_test:
        # test once with the val-selected variant and w
        pick = max(("query_only", "query+bank"), key=lambda t: res[f"P_{t}"]["val_fused"]["r1"])
        P = np.load(OUT / "emb" / f"invariance_P_{pick}.npy"); wj = int(np.argmax(np.abs(W - res[f"P_{pick}"]["val_fused"]["best_w"]) < 1e-9))
        Mt = bank_eval("test", P, pick == "query+bank"); Bt = bank_eval("test")
        res["test_once"] = dict(variant=pick, w=float(W[wj]), r1=float(Mt[:, wj].mean()), identity_at_w010=float(Bt[:, 2].mean()),
                                gain_vs_fixed_w010=float(Mt[:, wj].mean() - Bt[:, 2].mean()), ci=paired_ci(Mt[:, wj], Bt[:, 2]),
                                acoustic_only=float(Mt[:, -1].mean()), identity_acoustic_only=float(Bt[:, -1].mean()))
        print("TEST", json.dumps(res["test_once"]), flush=True)
    result = OUT / ("invariance_projection.json" if args.evaluate_test else "invariance_projection_val.json")
    result.write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
