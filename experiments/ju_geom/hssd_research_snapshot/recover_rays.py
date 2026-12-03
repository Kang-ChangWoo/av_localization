#!/usr/bin/env python3
"""Recover the frozen vision branch's 11 predicted rays from its cached score map.

v1 scores vision as v(c,y) = -sum_k |D_k(c,y) - r_k| / (40 s_k) and stores
z(v) = (v - mean) / std over the bank in float64. Hence
    z(c,y) = b - sum_k beta_k |D_k(c,y) - r_k|,   beta_k > 0,
exactly. r_k (metres) is identifiable from the kink positions; beta_k only up to
the unknown std, so the relative ray confidence 1/beta_k is returned normalised
to mean 1. This uses only the frozen vision output and the floorplan DESDF: no
ground truth. It lets the test split carry predicted visual geometry although
the frozen UnLoc test depth is not on this machine.

Validated on val, where the predicted rays are known (vision/*.npz).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
from acoustic_branch.pilot_evaluate import angular_rays, bank_windows  # noqa: E402
from common import OUT, ROOT, V1, load_scene, scene_dirs                 # noqa: E402



def _sweep(zt, Wt, r, grid_for_k, sweeps, dev):
    ones = torch.ones(len(zt), 1, device=dev, dtype=zt.dtype)
    K = Wt.shape[1]
    for _ in range(sweeps):
        for k in range(K):
            Phi = -(Wt - r[None]).abs()
            base = torch.cat([ones, Phi[:, :k], Phi[:, k + 1:]], 1)
            Q, _ = torch.linalg.qr(base)
            zr = zt - Q @ (Q.T @ zt)
            grid = grid_for_k(k, r)
            cand = -(Wt[:, k:k + 1] - grid[None]).abs()
            cr = cand - Q @ (Q.T @ cand)
            beta = (cr * zr[:, None]).sum(0) / (cr * cr).sum(0).clamp_min(1e-12)
            sse = ((zr[:, None] - cr * beta[None]) ** 2).sum(0)
            sse = torch.where(beta > 0, sse, torch.full_like(sse, float("inf")))
            r[k] = grid[int(sse.argmin())]
    return r


def fit_query(z, W, dev, n_sub=40000, seed=0):
    """z: (N,) standardized score, W: (N, 11) DESDF windows. Returns r (11,), beta (11,), rmse.

    Coarse 2 cm grid over [0, 10] m on a random subsample, then two fine passes on
    +-4 cm at 1 mm. The model is exact (verified to 1e-15 with the true rays), so
    the residual rmse is the convergence check.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    pick = torch.randperm(len(z), generator=g)[:n_sub].numpy()
    zt = torch.as_tensor(z[pick], device=dev, dtype=torch.float64)
    Wt = torch.as_tensor(W[pick], device=dev, dtype=torch.float64)
    coarse = torch.arange(0.0, 10.0001, 0.02, dtype=torch.float64, device=dev)
    r = Wt.median(0).values.clone()
    r = _sweep(zt, Wt, r, lambda k, r: coarse, 4, dev)
    fine = torch.arange(-0.04, 0.04001, 0.001, dtype=torch.float64, device=dev)
    r = _sweep(zt, Wt, r, lambda k, r: (r[k] + fine).clamp(0, 10), 2, dev)
    X = torch.cat([torch.ones(len(zt), 1, device=dev, dtype=torch.float64), -(Wt - r[None]).abs()], 1)
    coef = torch.linalg.lstsq(X, zt[:, None]).solution[:, 0]
    rmse = float(((X @ coef - zt) ** 2).mean().sqrt())
    beta = coef[1:].cpu().numpy()
    return r.cpu().numpy(), beta, rmse


def scene_windows(scene, xy):
    payload = np.load(ROOT / "UnLoc/structural_targets" / scene / "desdf.npy", allow_pickle=True).item()
    return bank_windows(payload, np.asarray(xy, np.float64)).astype(np.float64)   # (cells, 36, 11)


def recover_split(split, dev, limit=None):
    out = {}
    for folder in scene_dirs(split):
        d = load_scene(folder); scene = folder.name
        W = scene_windows(scene, d["xy"]).reshape(-1, 11)
        R, B, E = [], [], []
        n = len(d["truth"]) if limit is None else min(limit, len(d["truth"]))
        for i in range(n):
            z = np.asarray(d["scores"][i, 0]).reshape(-1)
            r, b, e = fit_query(z, W, dev, seed=i)
            R.append(r); B.append(b); E.append(e)
        out[scene] = dict(rays=np.array(R), beta=np.array(B), rmse=np.array(E))
        print(split, scene, n, "median fit rmse", float(np.median(E)), flush=True)
    return out


def validate(rec):
    """Compare recovered rays with the true predicted rays on val."""
    rows = {}
    for scene, r in rec.items():
        with np.load(V1 / "vision" / "val" / f"{scene}.npz") as v:
            loc, sc = v["location"], v["scale"]
        true = np.array([angular_rays(loc[i], sc[i])[0] for i in range(len(r["rays"]))])
        true = np.minimum(true, 10.0)      # DESDF windows saturate at the 10 m cap
        err = np.abs(r["rays"] - true)
        rows[scene] = dict(n=len(err), median_abs_err_m=float(np.median(err)), p95_abs_err_m=float(np.quantile(err, .95)),
                           frac_within_5cm=float((err <= .05).mean()))
    return rows


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="val"); p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec = recover_split(a.split, dev, a.limit)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"recovered_rays_{a.split}.npz",
                        **{f"{s}__{k}": v for s, d in rec.items() for k, v in d.items()})
    if a.split == "val":
        rep = validate(rec); print(json.dumps(rep, indent=1))
        (OUT / "recovered_rays_val_check.json").write_text(json.dumps(rep, indent=2))
