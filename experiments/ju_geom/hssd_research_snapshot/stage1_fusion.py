#!/usr/bin/env python3
"""HSSD Stage 1: fusion-rule controls and bottleneck diagnostics on the v1 caches.

Only the rule changes; the frozen z-scored vision and acoustic maps are shared.
  vision / acoustic / equal (w=.5) / topk_rerank (v1 baselines)
  fixed_w      (1-w) z_v + w z_a, w on a 0.05 grid chosen on val
  mixture      (1-a) softmax(z_v/Tv) + a softmax(z_a/Ta), (a,Tv,Ta) chosen on val
Selection metric: val scene-macro R@1m (the v1 primary rule), ties -> w nearest .5.
Diagnostics (ground truth used, never for selection): coverage of vision NMS modes,
union with acoustic modes, and whether acoustic carries yaw at the true cell.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from common import (OUT, errors, load_scene, metrics, nms_modes, paired_ci, scene_dirs)

W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
A_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
T_GRID = (0.1, 0.25, 0.5, 1.0)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def per_query(split):
    """Yield (scene, i, z (2,N) tensor, ncells) for every query of a split."""
    for folder in scene_dirs(split):
        d = load_scene(folder)
        for i in range(len(d["truth"])):
            z = torch.tensor(np.asarray(d["scores"][i]), device=dev).reshape(2, -1)
            yield d, i, z


def run_split(split, keys=None):
    """Chosen (cell, yaw) per query for every config, plus diagnostics."""
    if split == "test" and keys is None:
        raise ValueError("Test requires configurations fixed on validation")
    rec = {}
    def put(key, scene, cell, yaw):
        rec.setdefault(key, {}).setdefault(scene, []).append((cell, yaw))
    diag = []
    meta = {}
    for d, i, z in per_query(split):
        s = d["scene"]; meta.setdefault(s, d)
        n36 = 36
        def pick(flat):
            k = int(flat.argmax()); return k // n36, k % n36
        v, a = z[0], z[1]
        put("vision", s, *pick(v)); put("acoustic", s, *pick(a))
        weights = [w for w in W_GRID if keys is None or f"fixed_w{w:.2f}" in keys]
        W = torch.tensor(weights, dtype=torch.float64, device=dev)[:, None]
        fused = (1 - W) * v[None] + W * a[None]
        ks = fused.argmax(1).cpu().numpy()
        for w, k in zip(weights, ks):
            put(f"fixed_w{w:.2f}", s, int(k) // n36, int(k) % n36)
        lv = {T: torch.log_softmax(v / T, 0) for T in T_GRID}
        la = {T: torch.log_softmax(a / T, 0) for T in T_GRID}
        for al in A_GRID:
            for tv in T_GRID:
                for ta in T_GRID:
                    key = f"mix_a{al}_tv{tv}_ta{ta}"
                    if keys is not None and key not in keys:
                        continue
                    p = torch.logaddexp(lv[tv] + np.log(1 - al), la[ta] + np.log(al))
                    put(key, s, *pick(p))
        # top-K rerank as in v1 (vision top-50 XY, acoustic picks XY, vision yaw)
        vz = v.reshape(-1, 36); az = a.reshape(-1, 36)
        top = torch.argsort(-vz.max(1).values, stable=True)[:50]
        c = int(top[int(az[top].max(1).values.argmax())]); put("topk_rerank", s, c, int(vz[c].argmax()))
        # diagnostics
        xy = d["xy"]; gt = d["truth"][i]
        dist = np.linalg.norm(xy - gt[:2], axis=1); g = int(dist.argmin())
        vmax = vz.max(1).values.cpu().numpy(); amax = az.max(1).values.cpu().numpy()
        vm = nms_modes(vmax, xy, 10); am = nms_modes(amax, xy, 3)
        gt_bin = int(round(gt[2] / 10)) % 36
        yerr = lambda b: abs((b - gt_bin + 18) % 36 - 18) * 10
        diag.append(dict(scene=s, gt_cell_quant_m=float(dist[g]),
            cov={K: bool((dist[vm[:K]] <= 1).any()) for K in (1, 3, 5, 10)},
            union=bool((dist[vm] <= 1).any() or (dist[am] <= 1).any()),
            ac_rank_gt_cell=int((amax > amax[g]).sum()) + 1, vis_rank_gt_cell=int((vmax > vmax[g]).sum()) + 1,
            ncells=len(xy),
            vis_yaw_err_at_gt=yerr(int(vz[g].argmax())), ac_yaw_err_at_gt=yerr(int(az[g].argmax()))))
    return rec, diag, meta


def evaluate(rec_key, meta):
    E, Y, per = [], [], {}
    for s, picks in rec_key.items():
        d = meta[s]; cell = np.array([p[0] for p in picks]); yaw = np.array([p[1] for p in picks])
        e, ye = errors(d["xy"], d["truth"], cell, yaw)
        E.append(e); Y.append(ye); per[s] = metrics(e, ye)
    e, ye = np.concatenate(E), np.concatenate(Y)
    m = metrics(e, ye); m["scene_macro_R@1m"] = float(np.mean([p["R@1m"] for p in per.values()]))
    return m, per, e, ye


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-test", action="store_true", required=True, help="Run only after a documented Go.")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    result = OUT / f"stage1_fusion{args.tag}.json"
    report = result.with_suffix(".md")
    if result.exists() or report.exists():
        parser.error(f"Stage 1 output already exists: {result} or {report}")
    OUT.mkdir(parents=True, exist_ok=True)
    rv, dv, mv = run_split("val")
    val = {k: evaluate(r, mv)[0] for k, r in rv.items()}
    fw = [k for k in val if k.startswith("fixed_w")]
    best_w = max(fw, key=lambda k: (val[k]["scene_macro_R@1m"], val[k]["R@1m30deg"], -abs(float(k[7:]) - .5)))
    mixes = [k for k in val if k.startswith("mix_")]
    best_mix = max(mixes, key=lambda k: (val[k]["scene_macro_R@1m"], val[k]["R@1m30deg"]))
    print("val selection:", best_w, val[best_w]["scene_macro_R@1m"], best_mix, val[best_mix]["scene_macro_R@1m"], flush=True)
    chosen = {"vision": "vision", "acoustic": "acoustic", "equal_1to1": "fixed_w0.50",
              "topk_rerank": "topk_rerank", "fixed_w(val)": best_w, "mixture(val)": best_mix}
    rt, dt, mt = run_split("test", set(chosen.values()))
    test = {}
    E = {}
    for name, key in chosen.items():
        m, per, e, ye = evaluate(rt[key], mt); test[name] = dict(key=key, val=val[key], test=m, per_scene=per); E[name] = (e, ye)
    base = E["equal_1to1"][0] <= 1
    for name in test:
        ok = E[name][0] <= 1
        test[name]["delta_vs_equal_R@1m"] = float(ok.mean() - base.mean())
        test[name]["ci_vs_equal"] = paired_ci(ok, base)
    curve = {k: dict(val=val[k]["scene_macro_R@1m"]) for k in fw}
    def summarise(diag):
        return dict(n=len(diag),
            coverage={f"top{K}": float(np.mean([d["cov"][K] for d in diag])) for K in (1, 3, 5, 10)},
            union_vis10_ac3=float(np.mean([d["union"] for d in diag])),
            median_ac_rank_gt_cell=float(np.median([d["ac_rank_gt_cell"] for d in diag])),
            median_vis_rank_gt_cell=float(np.median([d["vis_rank_gt_cell"] for d in diag])),
            median_cells=float(np.median([d["ncells"] for d in diag])),
            yaw_err_at_gt_cell_median={"vision": float(np.median([d["vis_yaw_err_at_gt"] for d in diag])),
                                       "acoustic": float(np.median([d["ac_yaw_err_at_gt"] for d in diag]))},
            yaw_within30_at_gt_cell={"vision": float(np.mean([d["vis_yaw_err_at_gt"] <= 30 for d in diag])),
                                     "acoustic": float(np.mean([d["ac_yaw_err_at_gt"] <= 30 for d in diag]))})
    res = dict(test=test, fixed_w_curve=curve, diagnostics=dict(val=summarise(dv), test=summarise(dt)),
               selection=dict(fixed_w=best_w, mixture=best_mix, metric="val scene-macro R@1m"))
    result.write_text(json.dumps(res, indent=2))
    L = ["# HSSD Stage 1: fusion-rule controls (pilot v1 caches)\n",
         "Test = 3 scenes, 1472 queries. Scalars chosen on the 3 val scenes (1704 queries) by scene-macro R@1m. "
         "CI: paired query bootstrap vs the 1:1 rule.\n",
         "| rule | config | val macro R@1m | test R@0.5m | R@1m | R@2m | R@1m/30° | median m | Δ vs 1:1 [95% CI] |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in test.items():
        t = r["test"]
        L.append(f"| {name} | {r['key']} | {100*r['val']['scene_macro_R@1m']:.1f} | {100*t['R@0.5m']:.1f} | {100*t['R@1m']:.1f} | "
                 f"{100*t['R@2m']:.1f} | {100*t['R@1m30deg']:.1f} | {t['median_m']:.2f} | "
                 f"{100*r['delta_vs_equal_R@1m']:+.1f} [{100*r['ci_vs_equal'][0]:+.1f}, {100*r['ci_vs_equal'][1]:+.1f}] |")
    L += ["\n## Fixed-weight curve (acoustic weight w)\n", "| w | val macro R@1m |", "|---|---|"]
    L += [f"| {k[7:]} | {100*v['val']:.1f} |" for k, v in curve.items()]
    L += ["\n## Diagnostics\n", "```", json.dumps(res["diagnostics"], indent=1), "```"]
    report.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
