#!/usr/bin/env python3
"""Cycle-1 oracle: how much could a perfectly furniture-invariant acoustic representation buy?

On the val scenes every furnished query has a proxy twin: the same pose/heading rendered on
the wall-only floorplan mesh (the geometry the candidate bank is rendered from). Replacing the
furnished query RIR by its twin removes the furniture mismatch entirely while keeping encoder,
bank, vision and queries fixed. Fusing those twin scores with the frozen vision score bounds
what any acoustic-side fix (adapter, retraining, new encoder) could reach at this bank.
Reports, for furnished and twin queries: acoustic-only, fused at every fixed w, the val-selected
w, the per-query oracle w, and the fraction of fixed-w failures that the twin repairs. CPU only.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(8)
JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
import acoustic_branch.data as data_mod                    # noqa: E402
from gap01_hssd import safe_path, fp_twin_bank             # noqa: E402
data_mod.safe_path = safe_path
import acoustic_branch.pilot_evaluate as pe                 # noqa: E402
pe.safe_path = safe_path
from acoustic_branch.data import read                       # noqa: E402
from acoustic_branch.features import roll_features          # noqa: E402
from acoustic_branch.train import AcousticEncoder           # noqa: E402
from acoustic_branch.evaluation import standardized         # noqa: E402
from common import OUT, ROOT, V1, load_scene, paired_ci     # noqa: E402

W = np.round(np.arange(0, 1.0001, 0.05), 2)


def main():
    dev = torch.device("cpu")
    cfg = read(V1 / "config.json"); index = read(V1 / "bank_index.json")
    st = torch.load(ROOT / cfg["acoustic_checkpoint"], map_location="cpu", weights_only=False)
    model = AcousticEncoder(**cfg["acoustic_model"]).eval(); model.load_state_dict(st["model"])
    twins = fp_twin_bank()
    rec = {"furnished": [], "twin": []}; scenes = []
    for entry in index["scenes"]:
        if entry["split"] != "val":
            continue
        s = entry["scene_id"]; d = load_scene(V1 / "score_cache" / "val" / s)
        cand = np.load(OUT / "emb" / "val" / f"{s}_cand.npy")                    # (C,36,128) frozen
        queries = d["queries"]; xy = d["xy"]
        tw = [roll_features(np.asarray(e[j]), np.asarray(c[j]), q["channel_roll"]) for q in queries
              for (e, c, j) in [twins[q["fp_rir_path"]]]]
        twin = pe.encode(model, np.stack([t[0] for t in tw]), np.stack([t[1] for t in tw]), dev)
        for i, q in enumerate(queries):
            gt = d["truth"][i]; dist = np.linalg.norm(xy - gt[:2], axis=1); ok = dist <= 1.0
            zv = np.asarray(d["scores"][i, 0]); za_f = np.asarray(d["scores"][i, 1])
            za_t = standardized(np.einsum("cyd,d->cy", cand, twin[i]))
            for name, za in (("furnished", za_f), ("twin", za_t)):
                rec[name].append(dict(scene=s, w_ok=[bool(ok[int(((1 - w) * zv + w * za).argmax()) // 36]) for w in W],
                                      ac_rank_gt=int((za.max(1) > za.max(1)[int(dist.argmin())]).sum()) + 1))
        scenes.append(s); print(s, len(queries), flush=True)
    res = {}
    for name in ("furnished", "twin"):
        M = np.array([r["w_ok"] for r in rec[name]])
        jbest = int(np.argmax(M.mean(0)))
        per_scene = {s: float(M[[r["scene"] == s for r in rec[name]]][:, jbest].mean()) for s in scenes}
        res[name] = dict(acoustic_only=float(M[:, -1].mean()), vision_only=float(M[:, 0].mean()),
                         curve={float(w): float(M[:, j].mean()) for j, w in enumerate(W)},
                         best_w=float(W[jbest]), best_fixed=float(M[:, jbest].mean()), per_scene_at_best=per_scene,
                         at_w010=float(M[:, 2].mean()), oracle_per_query_w=float(M.any(1).mean()),
                         median_ac_rank_gt=float(np.median([r["ac_rank_gt"] for r in rec[name]])))
    Mf = np.array([r["w_ok"] for r in rec["furnished"]]); Mt = np.array([r["w_ok"] for r in rec["twin"]])
    jf, jt = int(np.argmax(Mf.mean(0))), int(np.argmax(Mt.mean(0)))
    res["bound"] = dict(n=int(len(Mf)),
                        gain_best_fixed=float(Mt[:, jt].mean() - Mf[:, jf].mean()), ci=paired_ci(Mt[:, jt], Mf[:, jf]),
                        gain_at_w010=float(Mt[:, 2].mean() - Mf[:, 2].mean()),
                        gain_oracle_w=float(Mt.any(1).mean() - Mf.any(1).mean()),
                        furnished_fail_repaired_by_twin=float((Mt[:, jt] & ~Mf[:, jf]).sum() / max((~Mf[:, jf]).sum(), 1)),
                        twin_breaks_furnished_success=int((~Mt[:, jt] & Mf[:, jf]).sum()))
    (OUT / "oracle_twin_val.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "furnished" and k != "twin"}, indent=1))
    print({k: (round(100 * res[k]["best_fixed"], 1), res[k]["best_w"], round(100 * res[k]["oracle_per_query_w"], 1)) for k in ("furnished", "twin")})


if __name__ == "__main__":
    main()
