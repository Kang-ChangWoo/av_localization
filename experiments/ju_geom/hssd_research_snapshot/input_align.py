#!/usr/bin/env python3
"""Cycle 12: input-level furniture alignment in front of the FROZEN colleague encoder.

Pairs (observed, floorplan twin) features from twin_pairs_feat/{train,val}. Methods, each mapping the
observed query's (E, N) toward the twin's; bank and encoder untouched:
  shift_E / shift_N / shift_EN / shift_E_early : global per-bin mean shift (twin - observed) from train pairs
  map_EN       : small residual conv (E) + MLP (N), L1 to twin features, trained on train pairs
  map_EN_emb   : same + cosine loss between mapped-query embedding and twin embedding through the frozen encoder
  map_EN_shuf  : negative control, pairs shuffled within scene
Each is also applied to the TWIN queries (over-correction control; should drop). Val 3 scenes, CPU.
Pre-registered rule in cycle-12 report: Go if >= +4.5 pt acoustic R@1m and 3/3 scenes positive.
"""
from __future__ import annotations

import argparse, json, sys, time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(16); torch.manual_seed(0)
from hssd_paths import JU
ROOT = JU / "workspace" / "hssd_root"
SNAP = ROOT / "AcousticContrastive/tools/full_dense_val/ccc4a5b23d16a997"
sys.path[:0] = [str(SNAP), str(JU / "code")]
from acoustic_branch.evaluation import standardized
from common import OUT, V1, load_scene, paired_ci, query_pose_indices, require_scenes
from colleague_encoder_eval import load_model

FEAT = OUT / "twin_pairs_feat"


def load_split(split, scenes=None):
    out = {}
    for f in sorted((FEAT / split).glob("*.npz")):
        if scenes and f.stem not in scenes:
            continue
        require_scenes("val" if split == "val" else "train", [f.stem])
        with np.load(f) as d:
            out[f.stem] = {k: d[k] for k in d.files}
    if not out:
        raise ValueError(f"No feature cache for {split}")
    return out


class Mapper(nn.Module):
    """residual maps: E[6,19,95] via 2 small convs over (freq,time); N[6,252] via 1-hidden MLP per mic."""
    def __init__(self, hidden=16):
        super().__init__()
        self.ce = nn.Sequential(nn.Conv2d(6, hidden, 3, padding=1), nn.GELU(), nn.Conv2d(hidden, 6, 3, padding=1))
        self.mn = nn.Sequential(nn.Linear(252, 128), nn.GELU(), nn.Linear(128, 252))
        for m in (self.ce[-1], self.mn[-1]):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)      # start at identity (residual = 0); GELU hidden keeps gradients alive
    def forward(self, E, N):
        return E + self.ce(E), N + self.mn(N)


def t(x): return torch.tensor(np.asarray(x), dtype=torch.float32)


@torch.no_grad()
def encode(model, E, C, N, bs=512):
    return np.concatenate([model(t(E[k:k + bs]), t(C[k:k + bs]), t(N[k:k + bs])).numpy() for k in range(0, len(E), bs)])


def val_eval(model, val, fn, which="o"):
    """fn maps (E, N) -> (E', N'); which: apply to observed 'o' or twin 't' queries. returns per-query ok, scene ids."""
    ok, scn = [], []
    for s, d in val.items():
        sc = load_scene(V1 / "score_cache" / "val" / s); cand = np.load(OUT / "emb_colleague" / "val" / f"{s}_cand.npy")
        E, N = fn(d[f"E_{which}"], d[f"N_{which}"]); emb = encode(model, E, d[f"C_{which}"], N)
        indices = query_pose_indices(sc["truth"], d["xyz"], d["yaw"])
        for query, i in zip(emb, indices, strict=True):
            dist = np.linalg.norm(sc["xy"] - sc["truth"][i][:2], axis=1)
            za = standardized(np.einsum("cyd,d->cy", cand, query))
            ok.append(dist[int(za.argmax()) // 36] <= 1); scn.append(s)
    return np.array(ok), np.array(scn)


def report(name, ok, scn, base, extra=None):
    r = dict(acoustic_R1=float(ok.mean()), delta=float(ok.mean() - base.mean()), ci=paired_ci(ok, base),
             per_scene_delta={s: float(ok[scn == s].mean() - base[scn == s].mean()) for s in np.unique(scn)})
    if extra: r.update(extra)
    print(name, json.dumps(r), flush=True); return r


def train_map(model, tr, epochs, emb_loss, shuffle, lr=1e-3):
    Eo = np.concatenate([d["E_o"] for d in tr.values()]); No = np.concatenate([d["N_o"] for d in tr.values()]); Co = np.concatenate([d["C_o"] for d in tr.values()])
    Et = np.concatenate([d["E_t"] for d in tr.values()]); Nt = np.concatenate([d["N_t"] for d in tr.values()]); Ct = np.concatenate([d["C_t"] for d in tr.values()])
    if shuffle:   # within-scene shuffle of the twin side
        rng = np.random.default_rng(0); idx = []; k = 0
        for d in tr.values():
            n = len(d["E_o"]); idx.append(k + rng.permutation(n)); k += n
        idx = np.concatenate(idx); Et, Nt, Ct = Et[idx], Nt[idx], Ct[idx]
    Eo, No, Et, Nt = map(t, (Eo, No, Et, Nt)); Co, Ct = t(Co), t(Ct)
    tw_emb = torch.tensor(encode(model, Et.numpy(), Ct.numpy(), Nt.numpy())) if emb_loss else None
    g = Mapper(); opt = torch.optim.Adam(g.parameters(), lr=lr); p0 = torch.cat([p.detach().flatten() for p in g.parameters()]).clone()
    l1_before = float((Eo - Et).abs().mean() + (No - Nt).abs().mean()); hist = []
    for ep in range(epochs):
        perm = torch.randperm(len(Eo)); tot = 0.0
        for k in range(0, len(Eo), 128):
            b = perm[k:k + 128]; E2, N2 = g(Eo[b], No[b]); loss = (E2 - Et[b]).abs().mean() + (N2 - Nt[b]).abs().mean()
            if emb_loss:
                z = model(E2, Co[b], N2); loss = loss + 1.0 * (1 - nn.functional.cosine_similarity(z, tw_emb[b]).mean())
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(b)
        hist.append(tot / len(Eo))
    with torch.no_grad():
        E2, N2 = g(Eo, No); l1_after = float((E2 - Et).abs().mean() + (N2 - Nt).abs().mean())
        drift = float((torch.cat([p.flatten() for p in g.parameters()]) - p0).norm())
    g.eval()
    def fn(E, N):
        with torch.no_grad():
            E2, N2 = g(t(E), t(N)); return E2.numpy(), N2.numpy()
    return fn, dict(loss_first=hist[0], loss_last=hist[-1], l1_before=l1_before, l1_after=l1_after, param_drift=drift, n_pairs=int(len(Eo)), params=sum(p.numel() for p in g.parameters()))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--train-split", choices=("train", "train_all"), default="train"); p.add_argument("--epochs", type=int, default=30); p.add_argument("--tag", default="")
    a = p.parse_args(); model = load_model()
    for q in model.parameters(): q.requires_grad_(False)
    tr, val = load_split(a.train_split), load_split("val"); print("train scenes", len(tr), "pairs", sum(len(d["E_o"]) for d in tr.values()), "val scenes", len(val), flush=True)
    res = {}; ident = lambda E, N: (E, N)
    base, scn = val_eval(model, val, ident); res["observed"] = report("observed", base, scn, base)
    twin, _ = val_eval(model, val, ident, "t"); res["twin"] = report("twin", twin, scn, base)
    dE = np.mean(np.concatenate([d["E_t"] - d["E_o"] for d in tr.values()]), 0); dN = np.mean(np.concatenate([d["N_t"] - d["N_o"] for d in tr.values()]), 0)
    dE_early = dE.copy(); dE_early[..., dE.shape[-1] // 2:] = 0
    shifts = {"shift_E": (dE, 0), "shift_N": (0, dN), "shift_EN": (dE, dN), "shift_E_early": (dE_early, 0)}
    for name, (sE, sN) in shifts.items():
        fn = lambda E, N, sE=sE, sN=sN: (E + sE, N + sN)
        ok, _ = val_eval(model, val, fn); okt, _ = val_eval(model, val, fn, "t")
        res[name] = report(name, ok, scn, base, dict(applied_to_twin_delta=float(okt.mean() - twin.mean()), shift_abs_mean=float(np.abs(sE).mean() if np.ndim(sE) else 0) + float(np.abs(sN).mean() if np.ndim(sN) else 0)))
    for name, emb_loss, shuffle in (("map_EN", False, False), ("map_EN_emb", True, False), ("map_EN_shuf", False, True)):
        t0 = time.time(); fn, info = train_map(model, tr, a.epochs, emb_loss, shuffle); info["seconds"] = time.time() - t0
        ok, _ = val_eval(model, val, fn); okt, _ = val_eval(model, val, fn, "t")
        res[name] = report(name, ok, scn, base, dict(applied_to_twin_delta=float(okt.mean() - twin.mean()), **info))
    (OUT / f"input_align{a.tag}.json").write_text(json.dumps(res, indent=2)); print("DONE", flush=True)


if __name__ == "__main__":
    main()
