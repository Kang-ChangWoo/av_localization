#!/usr/bin/env python3
"""Collect stage1/3/4 JSONs into one ablation table (markdown + json)."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from common import OUT

rows = []
s1 = json.loads((OUT / "stage1_fusion.json").read_text())
for name in ("vision", "acoustic", "equal_1to1", "topk_rerank", "fixed_w(val)", "mixture(val)"):
    t = s1["test"][name]["test"]
    rows.append(dict(stage="1 fixed rules", variant=name, learned="-", cond="-", obj="-", seeds=0,
                     R1=100 * t["R@1m"], R1sd=0.0, R05=100 * t["R@0.5m"], R2=100 * t["R@2m"], J=100 * t["R@1m30deg"], med=t["median_m"],
                     base="equal_1to1", d=100 * s1["test"][name]["delta_vs_equal_R@1m"], ci=[100 * x for x in s1["test"][name]["ci_vs_equal"]],
                     vis=None))
for stage, pat in (("3 adapters/gates", "stage3_runs/stage3_*.json"), ("4 bidirectional", "stage4_runs/stage4_*.json")):
    for f in sorted(glob.glob(str(OUT / pat))):
        if "smoke" in f:
            continue
        J = json.loads(Path(f).read_text())
        for k, v in J.items():
            if not isinstance(v, dict) or "runs" not in v:
                continue
            runs = v["runs"]; cfg = v.get("config", {})
            R1 = [100 * r["test"]["R@1m"] for r in runs]
            d = [100 * r["delta_vs_fixed"] for r in runs]
            ci = np.mean([r["ci_vs_fixed"] for r in runs], 0) * 100
            base = runs[0].get("baseline", "fixed_val_w")
            if cfg.get("a2v") or cfg.get("vision"):
                base = "fixed_val_w_recovered_vision"
            vis = np.mean([100 * r["vision_only_test"]["R@1m"] for r in runs]) if "vision_only_test" in runs[0] else None
            # learning verification: did the parameters move, was a trained epoch selected, train-set recall
            eps = [r["best_epoch"] for r in runs]
            drift = [r["history"][-1].get("param_drift") for r in runs if r.get("history")]
            drift = [d for d in drift if d is not None]
            trn = [100 * r["train"]["R@1m"] for r in runs if "train" in r]
            loss0 = [r["history"][0]["loss"] for r in runs if r.get("history")]; loss1 = [r["history"][-1]["loss"] for r in runs if r.get("history")]
            verify = (f"ep {min(eps)}-{max(eps)}; loss {np.mean(loss0):.3f}->{np.mean(loss1):.3f}" if loss0 else f"ep {min(eps)}-{max(eps)}")
            verify += (f"; drift {np.mean(drift):.2f}" if drift else "; drift n/a") + (f"; train {np.mean(trn):.1f}" if trn else "")
            parts = [x for x in ("audio" if cfg.get("audio") or cfg.get("v2a") or cfg.get("vrc") else "",
                                 "vision" if cfg.get("vision") or cfg.get("a2v") else "",
                                 cfg.get("gate", "") if cfg.get("gate", "fixed") != "fixed" else "") if x]
            tag = Path(f).stem.split("_", 1)[1]
            label = k + (f" [{tag}]" if tag in ("recrays",) else "")
            if cfg.get("a2v") or cfg.get("vision"):
                base = "fixed_val_w_recovered_vision"
            rows.append(dict(stage=stage, variant=label, learned=",".join(parts) or "-",
                             cond=str({kk: cfg[kk] for kk in ("v2a", "a2v", "vrc", "shuf") if cfg.get(kk)}) if any(cfg.get(kk) for kk in ("v2a", "a2v", "vrc", "shuf")) else "-",
                             obj=cfg.get("objective", cfg.get("obj", "fusion")), seeds=len(runs),
                             R1=float(np.mean(R1)), R1sd=float(np.std(R1)), R05=float(np.mean([100 * r["test"]["R@0.5m"] for r in runs])),
                             R2=float(np.mean([100 * r["test"]["R@2m"] for r in runs])), J=float(np.mean([100 * r["test"]["R@1m30deg"] for r in runs])),
                             med=float(np.mean([r["test"]["median_m"] for r in runs])), base=base, d=float(np.mean(d)), ci=ci.tolist(), vis=vis,
                             val=float(np.mean([100 * r["val"] for r in runs])), params=v.get("params"), verify=verify))
L = ["# HSSD ablation table (test: 3 scenes, 1472 queries; mean over seeds)\n",
     "Baselines: `fixed_val_w` = fixed acoustic weight chosen on val (w=0.10, 63.1); `fixed_val_w_recovered_vision` = same with the",
     "vision score recomputed from recovered rays (61.8), used for every variant that touches the vision rays. Δ and the 95% CI are",
     "paired per query against that baseline (CI averaged over seeds). `vis-only` = vision branch alone after the adapter.\n",
     "| stage | variant | learned | conditioning / control | objective | seeds | val macro R@1m | test R@0.5m | R@1m ± sd | R@2m | R@1m/30° | median m | Δ vs base [CI] | vis-only R@1m | learning check |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    vis_str = "" if r["vis"] is None else f"{r['vis']:.1f}"
    L.append(f"| {r['stage']} | {r['variant']} | {r['learned']} | {r['cond']} | {r['obj']} | {r['seeds']} | {r.get('val', float('nan')):.1f} | {r['R05']:.1f} | "
             f"{r['R1']:.1f} ± {r['R1sd']:.1f} | {r['R2']:.1f} | {r['J']:.1f} | {r['med']:.2f} | {r['d']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] "
             f"({'rec' if 'recovered' in r['base'] else 'fix'}) | {vis_str} | {r.get('verify', '-')} |")
(OUT / "ABLATION_TABLE.md").write_text("\n".join(L) + "\n")
(OUT / "ABLATION_TABLE.json").write_text(json.dumps(rows, indent=1, default=float))
print("\n".join(L))
