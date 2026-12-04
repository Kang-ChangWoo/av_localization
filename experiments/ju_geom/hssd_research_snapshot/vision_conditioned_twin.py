#!/usr/bin/env python3
"""Cycle 3: can visible geometry undo the furniture shift in the frozen acoustic embedding?

f(o_f, rays, beta) -> o_t_hat, trained on the TRAIN twin pairs (12 scenes) with in-scene InfoNCE
against the twins plus a cosine regression to the own twin. Rays for the pair queries come from
the frozen UnLoc output (train/val vision caches hold them for the pilot scenes only), so pairs
without rays are dropped. Controls: rays zeroed (capacity), rays shuffled within scene (info).
Selection on VAL fused R@1m on the candidate bank (adapter applied to the query, bank frozen);
TEST once with the val-selected variant/w. CPU.
"""
from __future__ import annotations

import argparse, json, sys

import numpy as np
import torch
import torch.nn.functional as Fn

torch.set_num_threads(8)
from hssd_paths import JU
sys.path.insert(0, str(JU / "code"))
from acoustic_branch.pilot_evaluate import angular_rays
from common import OUT, V1, SPLITS, load_scene, scene_dirs, paired_ci
from invariance_projection import load_pairs, bank_eval, W


def rays_for(split):
    """pose-keyed rays from the frozen vision outputs of the pilot scenes (train 6 / val 3)."""
    table = {}
    rec = np.load(OUT / f"recovered_rays_{split}.npz") if split == "test" else None   # no frozen test depth on this machine
    for s in SPLITS[split]:
        d = load_scene(V1 / "score_cache" / split / s)
        if rec is None:
            with np.load(V1 / "vision" / split / f"{s}.npz") as v:
                pairs = [angular_rays(l, c) for l, c in zip(v["location"], v["scale"])]
            RB = [(np.minimum(r, 10.0), (1.0 / scl) / (1.0 / scl).mean()) for r, scl in pairs]
        else:
            b = np.clip(rec[f"{s}__beta"], 1e-6, None)
            RB = [(r, bb / bb.mean()) for r, bb in zip(rec[f"{s}__rays"], b)]
        for q, (r, b) in zip(d["queries"], RB):
            table[(s, tuple(np.round(q["centre_xyz_m"], 3)), round(q["world_yaw_deg"], 1))] = (r.astype(np.float32), b.astype(np.float32))
    return table


def attach(D, table):
    keep, R, B = [], [], []
    for i, (s, xyz, yaw) in enumerate(zip(D["scene"], D["xyz"], D["yaw"])):
        k = (s, tuple(np.round(xyz, 3)), round(float(yaw), 1))
        if k in table:
            keep.append(i); R.append(table[k][0]); B.append(table[k][1])
    keep = np.array(keep)
    return {kk: (v[keep] if isinstance(v, np.ndarray) else v) for kk, v in D.items()} | dict(rays=np.array(R, np.float32), beta=np.array(B, np.float32))


class Adapter(torch.nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(128 + 22, h), torch.nn.ReLU(), torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Linear(h, 128))
        torch.nn.init.zeros_(self.net[-1].weight); torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, o, g):
        return Fn.normalize(o + self.net(torch.cat([o, g], 1)), dim=1)


def geo(D, mode, rng=None):
    g = np.concatenate([D["rays"] / 5.0, D["beta"]], 1).astype(np.float32)
    if mode == "zeros":
        return np.zeros_like(g)
    if mode == "shuf":
        out = g.copy()
        for s in np.unique(D["scene"]):
            m = np.nonzero(D["scene"] == s)[0]; out[m] = g[rng.permutation(m)]
        return out
    return g


def query_adapted(model, split, mode, table, rng):
    """adapted query embeddings per scene, aligned with the score cache order."""
    out = {}
    for folder in scene_dirs(split):
        s = folder.name; d = load_scene(folder); obs = np.load(OUT / "emb" / split / f"{s}_obs.npy")
        R = np.array([table[(s, tuple(np.round(q["centre_xyz_m"], 3)), round(q["world_yaw_deg"], 1))][0] for q in d["queries"]], np.float32)
        B = np.array([table[(s, tuple(np.round(q["centre_xyz_m"], 3)), round(q["world_yaw_deg"], 1))][1] for q in d["queries"]], np.float32)
        D = dict(rays=R, beta=B, scene=np.array([s] * len(R)))
        g = geo(D, mode, rng)
        with torch.no_grad():
            out[s] = model(torch.tensor(obs), torch.tensor(g)).numpy()
    return out


def bank_eval_adapted(split, emb):
    rows = []
    for folder in scene_dirs(split):
        d = load_scene(folder); s = folder.name
        C = np.load(OUT / "emb" / split / f"{s}_cand.npy").reshape(-1, 128); C = C / np.linalg.norm(C, axis=1, keepdims=True)
        for i in range(len(emb[s])):
            gt = d["truth"][i]; ok = np.linalg.norm(d["xy"] - gt[:2], axis=1) <= 1.0
            a = (C @ emb[s][i]).reshape(-1, 36); za = (a - a.mean()) / max(a.std(), 1e-9); zv = np.asarray(d["scores"][i, 0])
            rows.append([bool(ok[int(((1 - w) * zv + w * za).argmax()) // 36]) for w in W])
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate the frozen validation choice after a documented Go.")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    tabs = {s: rays_for(s) for s in ("train", "val")}
    tr = attach(load_pairs("train"), tabs["train"]); va = attach(load_pairs("val"), tabs["val"])
    print("pairs with rays: train", len(tr["of"]), "val", len(va["of"]), flush=True)
    base_val = bank_eval("val"); jb = int(np.argmax(base_val.mean(0))); base_r1 = float(base_val[:, jb].mean())
    res = dict(n_train=int(len(tr["of"])), n_val=int(len(va["of"])), val_fixed=base_r1)
    best_overall = None
    for mode in ("rays", "zeros", "shuf"):
        runs = []
        for seed in ((0, 1, 2) if mode == "rays" else (0, 1)):
            torch.manual_seed(seed); r_ = np.random.default_rng(seed)
            model = Adapter(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
            of, ot = torch.tensor(tr["of"]), Fn.normalize(torch.tensor(tr["ot"]), dim=1); g = torch.tensor(geo(tr, mode, r_)); sc = tr["scene"]
            best = (base_r1, None, 0); hist = []
            for ep in range(1, 13):
                model.train(); tot = 0.0
                for s in np.unique(sc):
                    m = torch.tensor(sc == s); q = model(of[m], g[m]); t = ot[m]
                    loss = Fn.cross_entropy(q @ t.T / 0.07, torch.arange(len(q))) + (1 - (q * t).sum(1)).mean()
                    opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach())
                if ep % 2:
                    continue                                   # val bank evaluation every 2 epochs (CPU cost)
                model.eval(); M = bank_eval_adapted("val", query_adapted(model, "val", mode, tabs["val"], r_)); j = int(np.argmax(M.mean(0)))
                r1 = float(M[:, j].mean()); hist.append(dict(epoch=ep, loss=tot / len(np.unique(sc)), val_fused=r1, w=float(W[j])))
                if r1 > best[0]:
                    best = (r1, {k: v.clone() for k, v in model.state_dict().items()}, ep, float(W[j]), M)
                print(mode, seed, ep, round(tot / len(np.unique(sc)), 4), "val fused", round(100 * r1, 2), "w", W[j], flush=True)
            runs.append(dict(seed=seed, best_epoch=best[2], val_fused=best[0], w=best[3] if best[1] else None,
                             gain=best[0] - base_r1, ci=paired_ci(best[4][:, int(np.argmax(np.abs(W - best[3]) < 1e-9))], base_val[:, jb]) if best[1] else [0, 0],
                             history=hist))
            if mode == "rays" and best[1] is not None and (best_overall is None or best[0] > best_overall[0]):
                best_overall = (best[0], best[1], best[3], seed)
        res[mode] = dict(runs=runs, val_gain_mean=float(np.mean([r["gain"] for r in runs])))
        print("==", mode, "val gain mean", round(100 * res[mode]["val_gain_mean"], 2), flush=True)
    if args.evaluate_test and best_overall is not None:
        model = Adapter(); model.load_state_dict(best_overall[1]); model.eval()
        Mt = bank_eval_adapted("test", query_adapted(model, "test", "rays", rays_for("test"), rng)); Bt = bank_eval("test")
        wj = int(np.argmax(np.abs(W - best_overall[2]) < 1e-9))
        res["test_once"] = dict(seed=best_overall[3], w=best_overall[2], r1=float(Mt[:, wj].mean()), fixed_w010=float(Bt[:, 2].mean()),
                                gain=float(Mt[:, wj].mean() - Bt[:, 2].mean()), ci=paired_ci(Mt[:, wj], Bt[:, 2]),
                                acoustic_only=float(Mt[:, -1].mean()), identity_acoustic_only=float(Bt[:, -1].mean()))
        print("TEST", json.dumps(res["test_once"]), flush=True)
    result = OUT / ("vision_conditioned_twin.json" if args.evaluate_test else "vision_conditioned_twin_val.json")
    result.write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
