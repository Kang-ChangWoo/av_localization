#!/usr/bin/env python3
"""Cycle 14: FUSED localisation on the 19-scene lite val protocol.

Acoustic: colleague-format encoder (original or fine-tuned ckpt) on the lite bank (base-000 record x 6 rolls = yaws
0,60,...,300 deg) and the rolled Observed queries. Vision: GT-ray proxy scores (<scene>_vgt.npz; moderately optimistic,
+8 pt vision-only vs predicted rays on the pilot scenes) at the same 6 yaw bins. Fusion = z-scored linear sum over
(cells x 6), w on a grid; the reported w is the macro-best over the 19 scenes (this is val). Scene-cluster bootstrap CI
of the fused macro delta vs the first (reference) ckpt.
--check: consistency of the 6-heading lite path against the pilot full protocol on the 3 pilot scenes
(full 36-heading embeddings restricted to the 6 bins + predicted vision at those bins  vs  lite rolls + predicted vision)."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(24)
from hssd_paths import JU
ROOT = JU / "workspace" / "hssd_root"
SNAP = ROOT / "AcousticContrastive/tools/full_dense_val/ccc4a5b23d16a997"
sys.path[:0] = [str(SNAP), str(JU / "code")]
from common import OUT, V1, load_scene, save_npz_atomic, scene_ids
from eval_colleague_ckpt import get_model, get_pair, enc, rolled

LITE = OUT / "lite_val"; W = np.round(np.arange(0, 1.0001, 0.05), 2); YAWBINS = np.array([0, 6, 12, 18, 24, 30])   # roll r -> yaw 60r -> bin 6r


def z(x):
    x = x.reshape(len(x), -1).astype(np.float32); return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def scene_lite_matrices(m, s, vision="vgt", mb=None, vision_dir=LITE, bank_dir=None, twin_features=None, *, bank_features=None):
    mb = mb or m
    if bank_dir is not None:
        if bank_features is not None:
            raise ValueError("Supply either a bank directory or an explicit bank feature file")
        bank_features = bank_dir / s / "bank_features.npz"
    with (np.load(LITE / f"{s}.npz") as d, np.load(LITE / f"{s}_env.npz") as n,
          np.load(vision_dir / f"{s}_{vision}.npz") as v):
        bv = d["valid"] & n["valid"]; qv = d["q_valid"] & n["q_valid"] & v["valid"]
        if not bv.any() or not qv.any():
            raise ValueError(f"No usable cells or queries in {s}")
        if bank_features is None:
            E, C, N = d["energy"][bv], d["coherence"][bv], n["envelope"][bv]
        else:
            with np.load(bank_features) as furnished:
                np.testing.assert_array_equal(furnished["xyz"], d["xyz"])
                np.testing.assert_array_equal(furnished["valid"], bv)
                E, C, N = (furnished[key][bv] for key in ("energy", "coherence", "envelope"))
        q = enc(m, d["q_energy"][qv], d["q_coherence"][qv], n["q_envelope"][qv])
        Vs = v["scores"][qv][:, bv][:, :, YAWBINS]
        xy = d["xyz"][bv][:, [0, 2]]
        qx = d["q_xyz"][qv][:, [0, 2]]
    bank = np.stack([enc(mb, *rolled(E, C, N, r)) for r in range(6)], 1)
    A = np.einsum("chd,qd->qch", bank, q)                                                   # (q,cells,6)
    T = None
    if twin_features is not None:
        twin = enc(m, *(values[qv] for values in twin_features))
        T = np.einsum("chd,qd->qch", bank, twin)
    return A, Vs, xy, qx, T


def scene_lite(m, s, vision="vgt", mb=None, vision_dir=LITE, bank_dir=None):
    return scene_lite_matrices(m, s, vision, mb, vision_dir, bank_dir)[:4]


def ok_grid(A, Vs, xy, qx):
    za, zv = z(A), z(Vs); out = []
    for w in W:
        best = ((1 - w) * zv + w * za).argmax(1) // 6; out.append(np.linalg.norm(xy[best] - qx, axis=1) <= 1.0)
    return np.array(out).T                                                                  # (q, |W|)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--ckpts", nargs="+", default=["colleague=colleague"]); p.add_argument("--tag", default="")
    p.add_argument("--vision", choices=("vgt", "vpred"), default="vgt")
    p.add_argument("--bank-dir", type=Path, help="Use <bank-dir>/<val-scene>/bank_features.npz with the original lite query and vision data.")
    p.add_argument("--check", action="store_true"); a = p.parse_args()
    if a.check:
        if a.bank_dir is not None:
            p.error("--check uses the original floorplan bank")
        m = get_model("colleague")
        for e in json.loads((V1 / "bank_index.json").read_text())["scenes"]:
            if e["split"] != "val":
                continue
            s = e["scene_id"]; d = load_scene(V1 / "score_cache" / "val" / s); cand = np.load(OUT / "emb_colleague" / "val" / f"{s}_cand.npy"); obs = np.load(OUT / "emb_colleague" / "val" / f"{s}_obs.npy")
            xy = np.asarray(d["xy"]); qx = np.asarray(d["truth"])[:, :2]
            A_full = np.einsum("cyd,qd->qcy", cand[:, YAWBINS], obs); V_full = np.stack([np.asarray(d["scores"][i, 0])[:, YAWBINS] for i in range(len(obs))])
            M_full = ok_grid(A_full, V_full, xy, qx)
            A, Vs, xy2, qx2 = scene_lite(m, s, vision="vpred")
            np.testing.assert_allclose(qx2, qx, rtol=0, atol=1e-4); M_lite = ok_grid(A, Vs, xy2, qx2)
            j = int(np.argmax(M_full.mean(0)))
            print(s, f"full36->6bins: acoustic {M_full[:, -1].mean()*100:.1f} vision {M_full[:, 0].mean()*100:.1f} fused(w={W[j]}) {M_full[:, j].mean()*100:.1f} | lite rolls: acoustic {M_lite[:, -1].mean()*100:.1f} vision {M_lite[:, 0].mean()*100:.1f} fused(same w) {M_lite[:, j].mean()*100:.1f}", flush=True)
        return
    res = {}; ref = None; (OUT / "lite_fused_perscene").mkdir(exist_ok=True)
    vision_dir = LITE / "vision_pred" if a.vision == "vpred" else LITE
    if a.bank_dir is not None:
        val = scene_ids("val")
        scenes = sorted(scene for scene in val if (a.bank_dir / scene / "bank_features.npz").is_file())
        if not scenes:
            p.error(f"No validation bank_features.npz files found under {a.bank_dir}")
        if not all((vision_dir / f"{scene}_{a.vision}.npz").is_file() for scene in scenes):
            p.error("Vision scores are missing for one or more furnished banks")
    else:
        scenes = sorted(scene_ids("val"))
        missing = [scene for scene in scenes if not all(path.is_file() for path in (
            vision_dir / f"{scene}_{a.vision}.npz", LITE / f"{scene}_env.npz", LITE / f"{scene}.npz"
        ))]
        if len(scenes) != 19 or missing:
            p.error(f"Expected all 19 validation scenes for {a.vision}. Missing: {missing}")
    for spec in a.ckpts:
        name, path = spec.split("=", 1); m, mb = get_pair(path); per = {}
        for s in scenes:
            per[s] = ok_grid(*scene_lite(m, s, vision=a.vision, mb=mb, vision_dir=vision_dir, bank_dir=a.bank_dir))
        macro = np.mean([v.mean(0) for v in per.values()], 0); j = int(np.argmax(macro))
        r = dict(n_scenes=len(per), acoustic_macro=float(macro[-1]), vision_macro=float(macro[0]), fused_best_w=float(W[j]), fused_macro=float(macro[j]), fused_w015=float(macro[3]),
                 per_scene_fused={s: float(v[:, j].mean()) for s, v in per.items()})
        if ref is None:
            ref = (per, j)
        else:
            jj = ref[1]; deltas = np.array([per[s][:, jj].mean() - ref[0][s][:, jj].mean() for s in per]); rng = np.random.default_rng(0)
            boot = deltas[rng.integers(0, len(deltas), (10000, len(deltas)))].mean(1)
            r["fused_delta_at_ref_w"] = float(deltas.mean()); r["fused_scene_ci"] = [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]; r["scenes_improved"] = int((deltas > 0).sum())
            da = np.array([per[s][:, -1].mean() - ref[0][s][:, -1].mean() for s in per]); boot = da[rng.integers(0, len(da), (10000, len(da)))].mean(1)
            r["acoustic_delta"] = float(da.mean()); r["acoustic_scene_ci"] = [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]
        res[name] = r; print(name, json.dumps(r), flush=True)
        save_npz_atomic(OUT / "lite_fused_perscene" / f"{name}{a.tag}.npz", **{s: v for s, v in per.items()})      # (q,|W|) ok-grids per scene for offline pairwise CIs
    (OUT / f"lite_fused_eval{a.tag}.json").write_text(json.dumps(res, indent=2)); print("DONE", flush=True)


if __name__ == "__main__":
    main()
