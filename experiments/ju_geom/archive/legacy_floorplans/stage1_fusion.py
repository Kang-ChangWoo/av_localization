#!/usr/bin/env python3
"""Stage 1: how much is there to gain by changing only the fusion rule?

Every rule here consumes the same per-cell fields the headline rule was built
from (visual log-posterior `logv`, standardised acoustic score `za`, per cell
distance to truth), so the comparison changes nothing but the rule.

Rules
  vision        argmax logv
  acoustic      argmax za over the whole grid
  headline      the paper's three-scalar mode rule, scalars from VAL_<ds>_fixed_indomain*.json
  loglin(T)     argmax logv + za / T over the whole grid (calibrated log-score product)
  mixture(a,T)  argmax (1-a) softmax(logv) + a softmax(za / T) (calibrated probability mixture)
Oracles (diagnostic only, use ground truth)
  K-mode oracle   truth within 1 m of any of the K visual modes
  union oracle    ... or of the 3 acoustic modes

T and a are chosen on the validation rooms by recall@1 m, then the test rooms
are evaluated once.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import (AN, COND, REPO, TAGS, cluster_ci, headline_json, load_fields,
                    load_queries, orn_err_deg, paired_ci, read_csv, recalls)

T_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
A_GRID = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def softmax(x):
    x = np.asarray(x, np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def rule_errors(F, rule, **kw):
    err, yaw = [], []
    for lv, za, d, y in zip(F["logv"], F["za"], F["dist"], F["yaw"]):
        lv = lv.astype(np.float64); za = za.astype(np.float64)
        if rule == "vision":
            k = int(lv.argmax())
        elif rule == "acoustic":
            k = int(za.argmax())
        elif rule == "loglin":
            k = int((lv + za / kw["T"]).argmax())
        elif rule == "mixture":
            p = (1 - kw["a"]) * softmax(lv) + kw["a"] * softmax(za / kw["T"])
            k = int(p.argmax())
        else:
            raise ValueError(rule)
        err.append(float(d[k])); yaw.append(float(y[k]))
    return np.array(err), np.array(yaw)


def headline_errors(ds, bb, tag):
    from room_cv_eval import group
    from track1_core.likelihood.mode_fusion import ModeFusionConfig, choose, evidence_columns
    sel = headline_json(ds, bb)
    w, s, tv, ta = sel["scalars"]
    cfg = ModeFusionConfig(vis_evidence=sel["structure"][0], ac_evidence=sel["structure"][1],
                           rule="continuous", weight=w, sigmoid_scale=s, tau_v=tv, tau_a=ta,
                           ac_transform="standard")
    Q = load_queries(tag)
    M = group(read_csv(AN / f"modes_{COND}_{tag}.csv"))
    vc, ac = evidence_columns(cfg)
    e, ye = [], []
    for q in Q["query_id"]:
        m = M[str(q)]
        k = choose(m[vc], m[ac], cfg)[0]
        e.append(float(m["dist_gt_m"][k])); ye.append(float(m["yaw_err_deg"][k]))
    return np.array(e), np.array(ye), sel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["replica", "mp3d"])
    p.add_argument("--backbones", nargs="+", default=["f3loc", "unloc", "disco", "srl"])
    p.add_argument("--out", default=str(REPO / "feasible" / "results" / "JU_stage1_fusion"))
    a = p.parse_args()
    res = {}
    lines = ["# JU Stage 1: fusion-rule controls on the headline tables\n",
             "Same per-cell fields as the headline; only the rule changes. Scalars chosen on "
             "validation rooms by R@1m, test evaluated once. CI: paired query bootstrap "
             "(room-clustered when >= 5 test rooms) of the difference to the headline rule.\n",
             "| dataset | backbone | rule | val R@1m | test R@0.5m | R@1m | R@2m | R@1m/30° | median | Δ vs headline [CI] | room-CI |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in a.datasets:
        for bb in a.backbones:
            vt, tt = TAGS[(ds, bb)]
            Fv, Ft = load_fields(vt), load_fields(tt)
            Qt = load_queries(tt)
            assert list(map(str, Qt["query_id"])) == list(map(str, Ft["query_id"])), "fields/queries misaligned"
            gt_yaw = np.asarray(Qt["gt_yaw"], float)
            # gt_yaw in the table is a grid yaw (radians); fields yaw is metric yaw from bin_to_yaw
            he, hy, sel = headline_errors(ds, bb, tt)
            assert abs((he < 1).mean() - sel["ours"]) < 1e-9, f"headline not reproduced for {ds}/{bb}"
            out = {"headline": dict(val=sel["val"], test=recalls(he, hy), scalars=sel["scalars"])}
            # vision from the float64 table column: the fields are float16 and flip
            # near-tied argmaxes (counted in fp16_vision_flips)
            ve = np.asarray(Qt["e_vis"], float)
            assert abs((ve < 1).mean() - sel["vision"]) < 1e-9, f"vision not reproduced for {ds}/{bb}"
            ve16, _ = rule_errors(Ft, "vision")
            out["vision"] = dict(val=None, test=recalls(ve, np.asarray(Qt["orn_vis"], float)),
                                 fp16_vision_flips=int(((ve16 < 1) != (ve < 1)).sum()))
            ae, ay = rule_errors(Ft, "acoustic")
            out["acoustic"] = dict(val=None, test=recalls(ae, orn_err_deg(ay, gt_yaw)))
            # loglin: select T on val
            best = max(((float((rule_errors(Fv, "loglin", T=T)[0] < 1).mean()), T) for T in T_GRID))
            le, ly = rule_errors(Ft, "loglin", T=best[1])
            out["loglin"] = dict(val=best[0], T=best[1], test=recalls(le, orn_err_deg(ly, gt_yaw)))
            bm = max(((float((rule_errors(Fv, "mixture", a=al, T=T)[0] < 1).mean()), al, T)
                      for al in A_GRID for T in T_GRID))
            me, my = rule_errors(Ft, "mixture", a=bm[1], T=bm[2])
            out["mixture"] = dict(val=bm[0], a=bm[1], T=bm[2], test=recalls(me, orn_err_deg(my, gt_yaw)))
            scenes = np.asarray(Qt["scene"]).astype(str)
            for name, e in (("vision", ve), ("acoustic", ae), ("loglin", le), ("mixture", me)):
                out[name]["delta_vs_headline"] = float((e < 1).mean() - (he < 1).mean())
                out[name]["ci"] = paired_ci(e < 1, he < 1)
                out[name]["room_ci"] = cluster_ci(e < 1, he < 1, scenes)
            # oracles and coverage
            cov = {f"gt_in_top{K}_modes": float(np.mean(np.asarray(Qt[f"gt_in_top{K}_modes"]).astype(str) == "True"))
                   for K in (1, 2, 3, 5, 10)}
            Mt = read_csv(AN / f"modes_{COND}_{tt}.csv")
            qid = np.asarray(Mt["query_id"]).astype(str); dist = np.asarray(Mt["dist_gt_m"], float)
            src = np.asarray(Mt["source"]).astype(str)
            union = {}
            for q, dd, s in zip(qid, dist, src):
                union.setdefault(q, False)
                union[q] |= bool(dd < 1.0)
            cov["union_vis10_ac3"] = float(np.mean(list(union.values())))
            out["coverage"] = cov
            # error categories against vision
            vo, ho = ve < 1, he < 1
            out["categories_headline"] = dict(vision_ok_fusion_bad=int((vo & ~ho).sum()),
                                              vision_bad_fusion_ok=int((~vo & ho).sum()),
                                              both_bad=int((~vo & ~ho).sum()), both_ok=int((vo & ho).sum()))
            res[f"{ds}/{bb}"] = out
            for name in ("vision", "acoustic", "headline", "loglin", "mixture"):
                r = out[name]; t = r["test"]
                extra = (f"T={r['T']}" if name == "loglin" else
                         f"a={r['a']},T={r['T']}" if name == "mixture" else "")
                dv = "—" if name == "headline" else f"{100*r['delta_vs_headline']:+.1f} [{100*r['ci'][0]:+.1f}, {100*r['ci'][1]:+.1f}]"
                rc = "—" if name == "headline" or r.get("room_ci") is None else f"[{100*r['room_ci'][0]:+.1f}, {100*r['room_ci'][1]:+.1f}]"
                vv = "—" if r.get("val") is None else f"{100*r['val']:.1f}"
                lines.append(f"| {ds} | {bb} | {name} {extra} | {vv} | {100*t['R@0.5m']:.1f} | {100*t['R@1m']:.1f} | "
                             f"{100*t['R@2m']:.1f} | {100*t.get('R@1m30deg', float('nan')):.1f} | {t['median_m']:.2f} | {dv} | {rc} |")
            print(ds, bb, {k: round(100 * out[k]["test"]["R@1m"], 1) for k in ("vision", "acoustic", "headline", "loglin", "mixture")},
                  "cov10", round(100 * cov["gt_in_top10_modes"], 1), "union", round(100 * cov["union_vis10_ac3"], 1), flush=True)
    lines.append("\n## Coverage (test): fraction of queries with truth within 1 m of a hypothesis\n")
    lines.append("| dataset/backbone | top1 | top3 | top5 | top10 modes | +3 acoustic modes |\n|---|---|---|---|---|---|")
    for k, o in res.items():
        c = o["coverage"]
        lines.append(f"| {k} | {100*c['gt_in_top1_modes']:.1f} | {100*c['gt_in_top3_modes']:.1f} | {100*c['gt_in_top5_modes']:.1f} | "
                     f"{100*c['gt_in_top10_modes']:.1f} | {100*c['union_vis10_ac3']:.1f} |")
    lines.append("\n## Headline outcome against vision (test, 1 m)\n")
    lines.append("| dataset/backbone | vision ok → fused bad | vision bad → fused ok | both bad | both ok |\n|---|---|---|---|---|")
    for k, o in res.items():
        c = o["categories_headline"]
        lines.append(f"| {k} | {c['vision_ok_fusion_bad']} | {c['vision_bad_fusion_ok']} | {c['both_bad']} | {c['both_ok']} |")
    from track1_core.provenance import stamp
    open(a.out + ".md", "w").write("\n".join(lines) + "\n")
    open(a.out + ".json", "w").write(json.dumps(dict(results=res, provenance=stamp()), indent=2, default=str))
    print("wrote", a.out + ".md")


if __name__ == "__main__":
    main()
