#!/usr/bin/env python3
"""Stage 2 inputs: a candidate shortlist per query with GT-free candidate features.

Shortlist: cells ranked by the fixed fusion f0 = (1-w0) z_v + w0 z_a (each cell at
its own best yaw under f0), greedy NMS at 1 m, top M; plus the vision NMS top-10
and acoustic NMS top-5 cells. The first entry is always the fixed-fusion argmax,
so a zero correction reproduces fixed fusion exactly.

Feature groups (per candidate p = (cell c, yaw y*)):
  F0 scores        z_v, z_a, f0 and their gaps to the shortlist best, shortlist ranks
  F1 orientation   yaw-marginal acoustic max_y z_a(c,y); acoustic at the vision yaw;
                   wrapped gap between acoustic-best and vision-best yaw at c
  F2 vis-geometry  per-ray signed residual between candidate floorplan range and the
                   predicted ray (recovered from the frozen vision score), weighted by
                   the recovered ray confidence: total, occlusion-consistent part
                   (wall beyond predicted surface), contradiction part (predicted
                   surface beyond the wall), and agreeing-ray count
  F3 cand-geometry candidate floorplan ranges in 36 directions relative to y*: in-FoV
                   and out-of-FoV mean range, min range, openness, anisotropy, the
                   out/in ratio (geometry the camera cannot see)
  F4 acoustic-local local sharpness of the yaw-marginal acoustic field
  ctx              query context: vision and acoustic margins, mean predicted depth,
                   mean recovered confidence, shortlist size
  F5 reflection    physics prior (Hypotheses A/B): first-order wall delays 2d/c from the
                   local minima of the candidate floorplan range profile (perpendicular
                   wall feet), rendered as a soft delay template and compared (cosine) with
                   the query's omni early envelope: all walls, in-FoV walls, out-of-FoV walls,
                   and out-of-FoV walls against the *complementary* envelope, i.e. the
                   envelope with the arrivals explained by visible walls (interior local
                   minima of the predicted rays) softly suppressed
Ground truth only produces the labels (dist_m, yaw_err_deg), never a feature.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import OUT, load_scene, scene_dirs
from recover_rays import scene_windows

GROUPS = {"F0": 8, "F1": 4, "F2": 5, "F3": 6, "F4": 2, "ctx": 5, "F5": 4}
NB = 124; BIN_MS = 0.5; START_MS = 2.0; MS_PER_M = 2 / 343.0 * 1000.0
BINS = np.arange(NB)


def nms_cells(score_c, xy, radius, k, exclude=()):
    order = np.argsort(-score_c, kind="stable"); keep = list(exclude)
    out = []
    for c in order:
        if all(np.linalg.norm(xy[c] - xy[j]) > radius for j in keep):
            keep.append(int(c)); out.append(int(c))
            if len(out) == k:
                break
    return out


def wrap_bins(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 18) % 36 - 18)


def local_minima(profile, circular):
    p = np.asarray(profile, float)
    if circular:
        l, r = np.roll(p, 1), np.roll(p, -1); idx = np.nonzero((p <= l) & (p < r))[0]
    else:
        idx = np.nonzero((p[1:-1] <= p[:-2]) & (p[1:-1] < p[2:]))[0] + 1   # interior only
    return idx


def template(dists, sigma_bins=1.0):
    t = np.zeros(NB)
    for d in dists:
        if 0.2 < d < 9.5:
            b = (d * MS_PER_M - START_MS) / BIN_MS
            t += np.exp(-0.5 * ((BINS - b) / sigma_bins) ** 2) / d
    return t


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0


def reflection_features(env, rel, rays):
    """rel: (S, 36) candidate ranges, index 0 = heading; rays: (11,) predicted, -50..+50 deg."""
    vis_d = rays[local_minima(rays, circular=False)]
    explained = template(vis_d, sigma_bins=1.5)
    supp = np.clip(explained / max(explained.max(), 1e-12), 0, 1) if explained.any() else np.zeros(NB)
    comp = env * (1 - supp)
    fov = np.zeros(36, bool); fov[np.r_[np.arange(0, 6), np.arange(31, 36)]] = True
    F = []
    for R in rel:
        m = local_minima(R, circular=True)
        P_all = template(R[m]); P_in = template(R[m[fov[m]]]); P_out = template(R[m[~fov[m]]])
        F.append([cosine(env, P_all), cosine(env, P_in), cosine(env, P_out), cosine(comp, P_out)])
    return np.array(F)


def build_query(zv, za, xy, W, rays, beta, w0, M, env=None):
    f0 = (1 - w0) * zv + w0 * za
    yb = f0.argmax(1); f0c = f0[np.arange(len(xy)), yb]
    vxy, axy = zv.max(1), za.max(1)
    first = int(f0c.argmax())
    cells = [first] + nms_cells(f0c, xy, 1.0, M - 1, exclude=[first])
    for c in nms_cells(vxy, xy, 1.5, 10) + nms_cells(axy, xy, 1.5, 5):
        if c not in cells:
            cells.append(c)
    cells = np.array(cells); y = yb[cells]
    S = len(cells)
    v, a, f = zv[cells, y], za[cells, y], f0c[cells]
    rank = lambda x: np.argsort(np.argsort(-x)) / max(S - 1, 1)
    F0 = np.stack([v, a, f, v - v.max(), a - a.max(), f - f.max(), rank(v), rank(a)], 1)
    yv, ya = zv[cells].argmax(1), za[cells].argmax(1)
    F1 = np.stack([axy[cells], za[cells, yv], wrap_bins(ya, yv) / 18.0, vxy[cells]], 1)
    # F2: signed ray residuals at the candidate pose; beta>0 is the recovered weight
    Wc = W[cells, y]                                 # (S, 11) floorplan range per ray
    res = Wc - rays[None]                            # >0 wall beyond predicted surface
    wb = beta / max(beta.mean(), 1e-9)
    occl = (np.clip(res, 0, None) * wb).mean(1)
    contra = (np.clip(-res, 0, None) * wb).mean(1)
    F2 = np.stack([(np.abs(res) * wb).mean(1), occl, contra, (np.clip(-res, 0, None) * wb).max(1),
                   (np.abs(res) < 0.25).mean(1)], 1)
    # F3: candidate floorplan ranges relative to y* (W[c, y, 5] is the range at bearing y)
    R = W[cells][:, :, 5]                            # (S, 36) absolute bearings
    rel = np.stack([np.roll(R[i], -int(y[i])) for i in range(S)])   # index 0 = heading
    fov = np.r_[np.arange(0, 6), np.arange(31, 36)]  # +-50 deg, the 11-ray fan
    out = np.setdiff1d(np.arange(36), fov)
    rin, rout = rel[:, fov].mean(1), rel[:, out].mean(1)
    F3 = np.stack([rin, rout, rel.min(1), (rel > 5).mean(1), rel.std(1) / np.maximum(rel.mean(1), 1e-6),
                   rout / np.maximum(rin, 1e-6)], 1)
    # F4: local acoustic sharpness on the yaw-marginal field
    d = np.linalg.norm(xy[cells][:, None] - xy[None], axis=2)
    loc_mean = np.array([axy[d[i] <= 1.5].mean() for i in range(S)])
    F4 = np.stack([axy[cells] - loc_mean, np.array([axy[d[i] <= 0.5].max() for i in range(S)]) - axy[cells]], 1)
    srt_v, srt_a = np.sort(vxy)[::-1], np.sort(axy)[::-1]
    ctx = np.array([srt_v[0] - srt_v[min(10, len(srt_v) - 1)], srt_a[0] - srt_a[min(10, len(srt_a) - 1)],
                    rays.mean(), np.log(max(beta.mean(), 1e-9)), S / 40.0])
    F5 = reflection_features(env, rel, rays) if env is not None else np.zeros((S, 4))
    feats = np.concatenate([F0, F1, F2, F3, F4, np.repeat(ctx[None], S, 0), F5], 1)
    return cells, y, feats


def run(split, w0, M, shuffle_geometry, shuffle_acoustic=False, seed=0):
    rays_npz = np.load(OUT / f"recovered_rays_{split}.npz")
    env_npz = np.load(OUT / f"envelopes_{split}_observed.npz")
    rng = np.random.default_rng(seed)
    out = dict(feats=[], dist=[], yaw_err=[], cell=[], yaw=[], scene=[], qidx=[])
    for folder in scene_dirs(split):
        d = load_scene(folder); s = folder.name
        W = scene_windows(s, d["xy"])
        R, B = rays_npz[f"{s}__rays"], rays_npz[f"{s}__beta"]
        perm = rng.permutation(len(R)) if shuffle_geometry else np.arange(len(R))
        E = env_npz[f"{s}__env"]
        aperm = rng.permutation(len(E)) if shuffle_acoustic else np.arange(len(E))
        for i in range(len(d["truth"])):
            sc = np.asarray(d["scores"][i])
            cells, y, F = build_query(sc[0], sc[1], d["xy"], W, R[perm[i]], np.clip(B[perm[i]], 1e-6, None), w0, M, env=E[aperm[i]])
            gt = d["truth"][i]
            dist = np.linalg.norm(d["xy"][cells] - gt[:2], axis=1)
            ye = np.abs((y * 10 - gt[2] + 180) % 360 - 180)
            for k, v in (("feats", F.astype(np.float32)), ("dist", dist), ("yaw_err", ye), ("cell", cells), ("yaw", y)):
                out[k].append(v)
            out["scene"].append(s); out["qidx"].append(i)
        print(split, s, len(d["truth"]), flush=True)
    S = max(len(x) for x in out["dist"]); n = len(out["dist"]); D = out["feats"][0].shape[1]
    pack = lambda key, fill, shape: np.stack([np.concatenate([x, np.full((S - len(x),) + shape, fill)]) for x in out[key]])
    arr = dict(feats=pack("feats", 0.0, (D,)).astype(np.float32), dist=pack("dist", np.inf, ()),
               yaw_err=pack("yaw_err", 180.0, ()), cell=pack("cell", -1, ()), yaw=pack("yaw", -1, ()),
               mask=np.stack([np.r_[np.ones(len(x), bool), np.zeros(S - len(x), bool)] for x in out["dist"]]),
               scene=np.array(out["scene"]), qidx=np.array(out["qidx"]))
    tag = f"stage2_{split}_w{w0:.2f}_M{M}" + ("_shufgeom" if shuffle_geometry else "") + ("_shufac" if shuffle_acoustic else "")
    np.savez_compressed(OUT / f"{tag}.npz", **arr)
    cov = float(np.mean([(x <= 1).any() for x in out["dist"]]))
    print(tag, "queries", n, "max shortlist", S, "coverage@1m", round(cov, 4), flush=True)
    return tag


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True); p.add_argument("--w0", type=float, required=True)
    p.add_argument("--M", type=int, default=20); p.add_argument("--shuffle-geometry", action="store_true")
    p.add_argument("--shuffle-acoustic", action="store_true", help="permute query envelopes within a scene (F5 control)")
    a = p.parse_args()
    run(a.split, a.w0, a.M, a.shuffle_geometry, a.shuffle_acoustic)
