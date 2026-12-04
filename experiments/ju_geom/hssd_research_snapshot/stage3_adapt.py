#!/usr/bin/env python3
"""Adaptive fusion with modality-friendly adapters on frozen encoders (HSSD, pilot v1 data).

Frozen inputs per query
  vision : 11 predicted rays r_k and their confidence beta_k (recovered from the frozen
           UnLoc score map, recover_rays.py), floorplan windows W_k(c, y) from the DESDF
  audio  : frozen encoder embedding of the furnished query o (128) and of every
           floorplan-proxy candidate e(c, y) (128)
Scores (both standardised per query over the whole (cell, yaw) bank, as in v1)
  z_v = z( -sum_k g_k(ctx) beta_k |W_k - r_k| )          g == 1  without the vision adapter
  z_a = z( cos(P_q o, P_c e) ),  P = I + U V^T (rank 16)  P == I without the audio adapter
  s   = (1 - a) z_v + a z_a,     a = w0 (fixed), a(ctx) (query gate) or a(p) (candidate gate)
Every learned part has a zero-initialised output, so before training each variant is
exactly fixed fusion at w0 on the same recovered inputs.

Objectives
  fusion   : listwise CE of s/T over the full bank, soft target exp(-d^2/2(.5m)^2 - dyaw^2/2(30deg)^2)
  unimodal : the same CE on z_v/T (vision adapter) or z_a/T (audio adapter) alone; the
             adapter is then frozen and fused at its own val-selected fixed w
T is a learned global temperature (it never changes an argmax). Selection: val
scene-macro R@1m (ties R@1m/30deg). Test once per (variant, seed).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as Fn

from common import OUT, load_scene, metrics, paired_ci, scene_dirs
from recover_rays import scene_windows

import os
EMB = OUT / os.environ.get("HSSD_EMB_DIR", "emb")      # H7: point at a fine-tuned encoder's embeddings
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
W_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)


# ----------------------------------------------------------------- data
class Scene:
    def __init__(self, split, folder, rays_npz):
        d = load_scene(folder); s = folder.name
        self.name, self.split = s, split
        self.xy = d["xy"].astype(np.float32); self.truth = d["truth"].astype(np.float32)
        self.W = torch.tensor(scene_windows(s, d["xy"]), dtype=torch.float32, device=dev)          # (C,36,11)
        self.cand = torch.tensor(np.load(EMB / split / f"{s}_cand.npy"), device=dev)               # (C,36,128)
        self.obs = torch.tensor(np.load(EMB / split / f"{s}_obs.npy"), device=dev)                 # (n,128)
        self.rays = torch.tensor(rays_npz[f"{s}__rays"], dtype=torch.float32, device=dev)          # (n,11)
        b = np.clip(rays_npz[f"{s}__beta"], 1e-6, None)
        self.beta = torch.tensor(b / b.mean(1, keepdims=True), dtype=torch.float32, device=dev)   # relative, mean 1
        self.n = len(self.truth)
        self.zv_cache = d["scores"]                                                                # memmap (n,2,C,36)
        xy = torch.tensor(self.xy, device=dev); gt = torch.tensor(self.truth, device=dev)
        self.dist = torch.cdist(gt[:, :2], xy)                                                     # (n,C)
        yaw = torch.arange(36, device=dev) * 10.0
        self.dyaw = ((yaw[None] - gt[:, 2:3] + 180) % 360 - 180).abs()                             # (n,36)

    def positives(self, idx):
        """Poses within 1 m and 30 deg of truth: the set top-1 recall counts as correct."""
        return ((self.dist[idx] <= 1.0)[:, :, None] & (self.dyaw[idx] <= 30)[:, None, :]).reshape(len(idx), -1)

    def target(self, idx):
        t = -(self.dist[idx] ** 2)[:, :, None] / (2 * .5 ** 2) - (self.dyaw[idx] ** 2)[:, None, :] / (2 * 30. ** 2)
        return torch.softmax(t.reshape(len(idx), -1), 1)


RAY_SOURCE = {"train": "recovered", "val": "recovered", "test": "recovered"}
EXACT_VISION = True
LOSS, TAU = "posset", 0.25


def load_split(split):
    rays = np.load(OUT / f"{'true' if RAY_SOURCE[split] == 'true' else 'recovered'}_rays_{split}.npz")
    return [Scene(split, f, rays) for f in scene_dirs(split)]


def zscore(x):                                   # (B, N)
    return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-9)


# ----------------------------------------------------------------- model
class LowRank(torch.nn.Module):
    def __init__(self, d=128, r=16):
        super().__init__()
        self.U = torch.nn.Parameter(torch.zeros(d, r)); self.V = torch.nn.Parameter(torch.randn(d, r) * 0.05)

    def forward(self, x):
        return x + (x @ self.V) @ self.U.T


def mlp(i, o, h=32):
    m = torch.nn.Sequential(torch.nn.Linear(i, h), torch.nn.ReLU(), torch.nn.Linear(h, o))
    torch.nn.init.zeros_(m[-1].weight); torch.nn.init.zeros_(m[-1].bias)
    return m


CTX = 6


def context(zv, za, rays, beta):
    """Query context from the *frozen* scores: margins, sharpness, depth and confidence."""
    def margin(z):
        top = z.topk(64, 1).values
        return top[:, 0] - top[:, -1]
    return torch.stack([margin(zv), margin(za), zv.max(1).values, za.max(1).values,
                        rays.mean(1) / 5.0, beta.std(1)], 1)


class Fusion(torch.nn.Module):
    def __init__(self, w0, audio=False, vision=False, gate="fixed"):
        super().__init__()
        self.w0, self.gate = w0, gate
        self.pq = LowRank() if audio else None
        self.pc = LowRank() if audio else None
        self.vis = mlp(11 * 2 + CTX, 11) if vision else None
        self.qgate = mlp(CTX, 1) if gate == "query" else None
        self.cgate = mlp(3 + CTX, 1, 16) if gate == "cand" else None
        self.logT = torch.nn.Parameter(torch.zeros(()))

    def scores(self, sc, idx):
        """Return z_v, z_a (B, C*36) and the context, adapters applied where present."""
        r, b = sc.rays[idx], sc.beta[idx]
        res = (sc.W[None] - r[:, None, None, :]).abs()                         # (B,C,36,11)
        v0 = -(res * b[:, None, None, :]).sum(-1).reshape(len(idx), -1)
        o = Fn.normalize(sc.obs[idx], dim=-1); e = Fn.normalize(sc.cand, dim=-1)
        a0 = torch.einsum("cyd,bd->bcy", e, o).reshape(len(idx), -1)
        zv0, za0 = zscore(v0), zscore(a0)
        if self.vis is None and EXACT_VISION:
            # no vision adapter: use the frozen cached vision score exactly (no ray-recovery error)
            zv0 = torch.tensor(np.asarray(sc.zv_cache[idx.cpu().numpy(), 0]), dtype=torch.float32,
                               device=dev).reshape(len(idx), -1)
        ctx = context(zv0, za0, r, b)
        zv, za = zv0, za0
        if self.vis is not None:
            g = 1 + self.vis(torch.cat([r / 5.0, b, ctx], 1))                   # per-ray weight, 1 at init
            zv = zscore(-(res * (b * g.clamp_min(0.0))[:, None, None, :]).sum(-1).reshape(len(idx), -1))
        if self.pq is not None:
            oq = Fn.normalize(self.pq(sc.obs[idx]), dim=-1); ec = Fn.normalize(self.pc(sc.cand), dim=-1)
            za = zscore(torch.einsum("cyd,bd->bcy", ec, oq).reshape(len(idx), -1))
        return zv, za, ctx

    def weight(self, zv, za, ctx):
        lw = float(np.log(self.w0 / (1 - self.w0)))
        if self.gate == "query":
            return torch.sigmoid(lw + self.qgate(ctx))                          # (B,1)
        if self.gate == "cand":
            f = torch.cat([zv[..., None], za[..., None], (zv - za).abs()[..., None],
                           ctx[:, None, :].expand(-1, zv.shape[1], -1)], -1)
            return torch.sigmoid(lw + self.cgate(f).squeeze(-1))
        return torch.full_like(zv[:, :1], self.w0)

    def forward(self, sc, idx, mode="fusion"):
        zv, za, ctx = self.scores(sc, idx)
        if mode == "vision":
            return zv
        if mode == "audio":
            return za
        a = self.weight(zv, za, ctx)
        return (1 - a) * zv + a * za


# ----------------------------------------------------------------- eval
@torch.no_grad()
def predict(model, scenes, mode="fusion", w=None):
    out = {}
    for sc in scenes:
        ks = []
        for b in range(0, sc.n, 8):
            idx = torch.arange(b, min(b + 8, sc.n), device=dev)
            if w is None:
                s = model(sc, idx, mode)
            else:
                zv, za, _ = model.scores(sc, idx); s = (1 - w) * zv + w * za
            ks.append(s.argmax(1))
        out[sc.name] = torch.cat(ks).cpu().numpy()
    return out


def evaluate(scenes, picks):
    E, Y, per = [], [], {}
    for sc in scenes:
        k = picks[sc.name]; c, y = k // 36, k % 36
        e = np.linalg.norm(sc.xy[c] - sc.truth[:, :2], axis=1); ye = np.abs((y * 10 - sc.truth[:, 2] + 180) % 360 - 180)
        E.append(e); Y.append(ye); per[sc.name] = float((e <= 1).mean())
    m = metrics(np.concatenate(E), np.concatenate(Y)); m["scene_macro_R@1m"] = float(np.mean(list(per.values())))
    m["per_scene_R@1m"] = per
    return m, np.concatenate(E)


def best_fixed_w(model, scenes):
    best = None
    for w in W_GRID:
        m, _ = evaluate(scenes, predict(model, scenes, w=float(w)))
        key = (m["scene_macro_R@1m"], m["R@1m30deg"], -abs(w - .5))
        if best is None or key > best[0]:
            best = (key, float(w))
    return best[1]


# ----------------------------------------------------------------- train
def seeded_model(seed, model_type, *args, **kwargs):
    torch.manual_seed(seed)
    return model_type(*args, **kwargs)


def train(model, tr, va, mode, epochs, lr, wd, seed, select_w=False):
    torch.manual_seed(seed); np.random.seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    init_params = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    def val_key():
        if select_w:                      # unimodal adapters are judged inside fusion at their own w
            w = best_fixed_w(model, va); m, _ = evaluate(va, predict(model, va, w=w))
        else:
            m, _ = evaluate(va, predict(model, va, mode="fusion")); w = None
        return (m["scene_macro_R@1m"], m["R@1m30deg"]), w
    best_key, best_w = val_key(); best_state, best_ep = {k: v.clone() for k, v in model.state_dict().items()}, 0
    hist = []
    batches = [(i, b) for i, sc in enumerate(tr) for b in range(0, sc.n, 8)]
    for ep in range(1, epochs + 1):
        model.train(); np.random.shuffle(batches); tot = 0.0
        for i, b in batches:
            sc = tr[i]; idx = torch.arange(b, min(b + 8, sc.n), device=dev)
            if LOSS == "posset":
                # -log P(top pose lands in the correct set): a top-1 surrogate with a fixed
                # temperature, so the weight cannot buy likelihood by flattening the map
                pos = sc.positives(idx); keep = pos.any(1)
                if not keep.any():
                    continue
                s = model(sc, idx, mode)[keep] / TAU; pos = pos[keep]
                loss = (torch.logsumexp(s, 1) - torch.logsumexp(s.masked_fill(~pos, -1e9), 1)).mean()
            else:
                s = model(sc, idx, mode) / model.logT.exp()
                loss = -(sc.target(idx) * torch.log_softmax(s, 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach())
        model.eval(); key, w = val_key()
        # learning diagnostic: how far every trainable adapter moved from its initialisation
        moved = float(sum(((p - p0) ** 2).sum() for p, p0 in zip(params, init_params)).sqrt())
        hist.append(dict(epoch=ep, loss=tot / len(batches), val=key[0], val_joint=key[1], w=w, param_drift=moved))
        print(f"  ep {ep} loss {tot/len(batches):.4f} val {100*key[0]:.1f} joint {100*key[1]:.1f} w {w} drift {moved:.4f}", flush=True)
        if key > best_key:
            best_key, best_w, best_ep = key, w, ep; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return dict(best_epoch=best_ep, val=best_key[0], val_joint=best_key[1], w=best_w, history=hist)


VARIANTS = {
    # name: (audio, vision, gate, objective)
    "fixed": (False, False, "fixed", None),
    "qgate": (False, False, "query", "fusion"),
    "cgate": (False, False, "cand", "fusion"),
    "audioA_fusion": (True, False, "fixed", "fusion"),
    "visionA_fusion": (False, True, "fixed", "fusion"),
    "bothA_fusion": (True, True, "fixed", "fusion"),
    "bothA_cgate": (True, True, "cand", "fusion"),
    "bothA_qgate": (True, True, "query", "fusion"),
    "audioA_unimodal": (True, False, "fixed", "audio"),
    "visionA_unimodal": (False, True, "fixed", "vision"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=15); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2); p.add_argument("--tag", default="")
    p.add_argument("--loss", choices=["posset", "softce"], default="posset")
    p.add_argument("--tau", type=float, default=0.25)
    p.add_argument("--trainval-rays", choices=["true", "recovered"], default="recovered",
                   help="test always uses recovered rays (the frozen test depth is not on this machine)")
    p.add_argument("--evaluate-test", action="store_true", required=True, help="Historical protocol, run only after a documented Go.")
    a = p.parse_args()
    RAY_SOURCE["train"] = RAY_SOURCE["val"] = a.trainval_rays
    global LOSS, TAU
    LOSS, TAU = a.loss, a.tau
    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    ref = Fusion(0.5)
    w0 = best_fixed_w(ref, va)                       # val-selected fixed weight on the same inputs
    res = {"w0": w0, "ray_source": dict(RAY_SOURCE)}
    one, e_one = evaluate(te, predict(ref, te, w=0.5))
    fix, e_fix = evaluate(te, predict(ref, te, w=w0))
    res["equal_1to1"] = dict(test=one); res["fixed_val_w"] = dict(w=w0, test=fix)
    # the vision adapter must use recovered test rays, so it gets its own same-input baseline
    refv = Fusion(0.5, vision=True).to(dev)
    w0v = best_fixed_w(refv, va)
    fixv, e_fixv = evaluate(te, predict(refv, te, w=w0v))
    res["fixed_val_w_recovered_vision"] = dict(w=w0v, test=fixv)
    print("recovered-vision fixed baseline: w", w0v, "test", round(100 * fixv["R@1m"], 1), flush=True)
    print("w0", w0, "test 1:1", round(100 * one["R@1m"], 1), "fixed", round(100 * fix["R@1m"], 1), flush=True)
    out_dir = OUT / "stage3_runs"; out_dir.mkdir(exist_ok=True)
    for name in a.variants:
        audio, vision, gate, obj = VARIANTS[name]
        if obj is None:
            continue
        runs = []
        for seed in a.seeds:
            print(name, "seed", seed, flush=True)
            model = seeded_model(seed, Fusion, w0, audio, vision, gate).to(dev)
            info = train(model, tr, va, obj, a.epochs, a.lr, a.wd, seed, select_w=(obj != "fusion"))
            m, e = evaluate(te, predict(model, te, w=info["w"]) if obj != "fusion" else predict(model, te))
            base = e_fixv if vision else e_fix
            info.update(test=m, baseline="fixed_val_w_recovered_vision" if vision else "fixed_val_w",
                        delta_vs_fixed=float((e <= 1).mean() - (base <= 1).mean()),
                        ci_vs_fixed=paired_ci(e <= 1, base <= 1),
                        delta_vs_1to1=float((e <= 1).mean() - (e_one <= 1).mean()))
            if gate != "fixed":
                with torch.no_grad():
                    ws = []
                    for sc in te:
                        for b in range(0, sc.n, 8):
                            idx = torch.arange(b, min(b + 8, sc.n), device=dev)
                            zv, za, ctx = model.scores(sc, idx); ws.append(model.weight(zv, za, ctx).flatten().cpu())
                    ws = torch.cat(ws)
                    info["test_weight"] = dict(mean=float(ws.mean()), p10=float(ws.quantile(.1)) if len(ws) < 2**24 else None,
                                               p90=float(ws.quantile(.9)) if len(ws) < 2**24 else None)
            runs.append(info)
            print(name, seed, "val", round(100 * info["val"], 1), "test R@1m", round(100 * m["R@1m"], 1),
                  "Δfixed", round(100 * info["delta_vs_fixed"], 1), flush=True)
        res[name] = dict(config=dict(audio=audio, vision=vision, gate=gate, objective=obj, loss=LOSS, tau=TAU), runs=runs,
                         test_R1_mean=float(np.mean([r["test"]["R@1m"] for r in runs])),
                         test_R1_std=float(np.std([r["test"]["R@1m"] for r in runs])))
        (out_dir / f"stage3{a.tag}.json").write_text(json.dumps(res, indent=2, default=float))
    print("done")


if __name__ == "__main__":
    main()
