#!/usr/bin/env python3
"""Evaluate colleague-format encoders (original or fine-tuned checkpoints) on
 (1) the pilot val-3 full protocol (36 headings from 6 physical bases x 6 rolls; cached features emb_colleague_feats/val) and
 (2) the 19-scene lite protocol (base-000 record x 6 rolls; lite_val/<scene>.npz + <scene>_env.npz).
Reports acoustic R@1m (val-3 pooled + per scene; lite macro/pooled), fused val-3 at the w grid, and paired/scene-cluster CIs
vs the first (reference) checkpoint. --ckpts name=path ... ('colleague' = the original weights). CPU."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(24)
JU = Path(__file__).resolve().parents[1]
ROOT = JU / "workspace" / "hssd_root"
SNAP = ROOT / "AcousticContrastive/tools/full_dense_val/ccc4a5b23d16a997"
sys.path.insert(0, str(SNAP)); sys.path.insert(1, str(JU / "hssd_research")); sys.path.insert(2, str(JU / "code"))
from acoustic_branch.features import roll_features
from acoustic_branch.evaluation import standardized
from common import OUT, V1, load_scene, paired_ci
from colleague_encoder_eval import load_model, assemble
from featmask import mask_np
MASK = {"v": "none"}

W = np.round(np.arange(0, 1.0001, 0.05), 2); TWIN = []


def get_model(path, key="model"):
    m = load_model()
    if path != "colleague":
        st = torch.load(path, map_location="cpu", weights_only=False)
        m.load_state_dict(st[key] if st.get(key) is not None else st["model"]); MASK["v"] = st.get("mask", "none")
    else:
        MASK["v"] = "none"
    return m.eval()


def get_pair(spec):
    """'query_ckpt' -> (m, m); 'query_ckpt:bank' -> query tower from ckpt, bank tower from the ckpt's saved bank state
    (or the colleague weights when the ckpt has none, i.e. query-only fine-tuning)."""
    if spec.endswith(":bank"):
        q = get_model(spec[:-5]); b = get_model(spec[:-5], key="bank") if torch.load(spec[:-5], map_location="cpu", weights_only=False).get("bank") is not None else get_model("colleague"); return q, b
    m = get_model(spec); return m, m


@torch.no_grad()
def enc(m, E, C, N, bs=1024):
    E, C, N = mask_np(E, C, N, MASK["v"])
    return np.concatenate([m(torch.tensor(E[k:k + bs]).float(), torch.tensor(C[k:k + bs]).float(), torch.tensor(N[k:k + bs]).float()).numpy() for k in range(0, len(E), bs)])


def rolled(E, C, N, r):
    """channel roll r on BATCHED arrays: mic axis is 1 for E (n,6,F,T) and N (n,6,252), pair axis 2 for C (n,2,6,2,F).
    (roll_features rolls axis 0/1 and is for single samples; applying it to a batch rolled the batch axis — found by the
    cycle-14 consistency check.)"""
    return np.roll(E.astype(np.float32), r, axis=1), np.roll(C.astype(np.float32), r, axis=2), np.roll(N.astype(np.float32), r, axis=1)


def val3(m):
    ok_w, err, scn = [], [], []
    for e in json.loads((V1 / "bank_index.json").read_text())["scenes"]:
        if e["split"] != "val":
            continue
        s = e["scene_id"]; d = load_scene(V1 / "score_cache" / "val" / s); f = np.load(OUT / "emb_colleague_feats" / "val" / f"{s}.npz")
        E, C, N = f["E"], f["C"], f["N"]; n_cells = int(f["n_cells"])
        R = [enc(m, *rolled(E, C, N, r)) for r in range(6)]; cand = assemble([(0, np.stack(R, 1))], n_cells)
        q = np.load(OUT / "twin_pairs_feat" / "val" / f"{s}.npz"); obs = enc(m, q["E_o"], q["C_o"], q["N_o"]); twin = enc(m, q["E_t"], q["C_t"], q["N_t"]); assert len(obs) == len(d["truth"])
        for i in range(len(obs)):
            dist = np.linalg.norm(d["xy"] - d["truth"][i][:2], axis=1); za = standardized(np.einsum("cyd,d->cy", cand, obs[i])); zv = np.asarray(d["scores"][i, 0])
            ok_w.append([dist[int(((1 - w) * zv + w * za).argmax()) // 36] <= 1 for w in W]); err.append(dist[int(za.argmax()) // 36]); scn.append(s)
            TWIN.append(dist[int(standardized(np.einsum("cyd,d->cy", cand, twin[i])).argmax()) // 36])
    return np.array(ok_w), np.array(err), np.array(scn)


def lite19(m):
    rows = {}
    for f in sorted((OUT / "lite_val").glob("*.npz")):
        if f.stem.endswith(("_env", "_vgt", "_vpred")):
            continue
        s = f.stem; d = np.load(f); n = np.load(OUT / "lite_val" / f"{s}_env.npz")
        v = d["valid"] & n["valid"]; E, C, N, xyz = d["energy"][v], d["coherence"][v], n["envelope"][v], d["xyz"][v][:, [0, 2]]
        bank = np.stack([enc(m, *rolled(E, C, N, r)) for r in range(6)], 1)          # (cells, 6 headings, D)
        qv = d["q_valid"] & n["q_valid"]; q = enc(m, d["q_energy"][qv], d["q_coherence"][qv], n["q_envelope"][qv]); qx = d["q_xyz"][qv][:, [0, 2]]
        sc = np.einsum("chd,qd->qch", bank, q).reshape(len(q), -1); best = sc.argmax(1) // 6
        rows[s] = np.linalg.norm(xyz[best] - qx, axis=1) <= 1.0
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--ckpts", nargs="+", required=True); p.add_argument("--tag", default=""); p.add_argument("--no-lite", action="store_true")
    a = p.parse_args(); res = {}; ref = None
    for spec in a.ckpts:
        name, path = spec.split("=", 1); m = get_model(path)
        TWIN.clear(); Mv, Ev, scn = val3(m); j = int(np.argmax(Mv.mean(0))); ac = Ev <= 1; tw = np.array(TWIN) <= 1
        r = dict(mask=MASK["v"], val3_twin_acoustic=float(tw.mean()), val3_twin_gap=float(tw.mean() - ac.mean()), val3_acoustic=float(ac.mean()), val3_far5=float((Ev > 5).mean()), val3_fused_best_w=float(W[j]), val3_fused=float(Mv[:, j].mean()), val3_fused_w015=float(Mv[:, 3].mean()),
                 val3_per_scene_acoustic={s: float(ac[scn == s].mean()) for s in np.unique(scn)})
        lite = None if a.no_lite else lite19(m)
        if lite is not None:
            r["lite19_macro"] = float(np.mean([v.mean() for v in lite.values()])); r["lite19_pooled"] = float(np.concatenate(list(lite.values())).mean())
        if ref is None:
            ref = (ac, lite)
        else:
            r["val3_acoustic_delta_vs_ref"] = float(ac.mean() - ref[0].mean()); r["val3_ci"] = paired_ci(ac, ref[0])
            if lite is not None:
                deltas = np.array([lite[s].mean() - ref[1][s].mean() for s in lite]); rng = np.random.default_rng(0)
                boot = deltas[rng.integers(0, len(deltas), (10000, len(deltas)))].mean(1)
                r["lite19_delta_macro_vs_ref"] = float(deltas.mean()); r["lite19_scene_ci"] = [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]; r["lite19_scenes_improved"] = int((deltas > 0).sum())
        res[name] = r; print(name, json.dumps(r), flush=True)
    (OUT / f"eval_colleague_ckpt{a.tag}.json").write_text(json.dumps(res, indent=2)); print("DONE", flush=True)


if __name__ == "__main__":
    main()
