#!/usr/bin/env python3
"""HSSD GAP-01: same pose, furnished query vs floorplan-proxy (FP) twin query.

One variable changes: the query RIR is the furnished Observed recording or its FP
twin rendered at the identical pose and heading (same channel roll). Encoder,
candidate grid, scenes and queries are identical. Val scenes only (they carry FP
twins in the acoustic training cache); test is not touched.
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
import acoustic_branch.data as data_mod  # noqa: E402


def safe_path(root, relative):            # same relaxation as repro/launch.py
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe dataset-relative path")
    return (Path(os.path.abspath(root)) / relative).resolve()


data_mod.safe_path = safe_path
from acoustic_branch.data import read                          # noqa: E402
from acoustic_branch.features import roll_features             # noqa: E402
import acoustic_branch.pilot_evaluate as pe                    # noqa: E402
pe.safe_path = safe_path
from acoustic_branch.train import AcousticEncoder              # noqa: E402
from common import OUT, ROOT, V1, errors, metrics, paired_ci   # noqa: E402

CACHE = ROOT / "AcousticContrastive/features/5b52966f431ea529/subsets/86a06c33b721b762/corrected_yup_v2/bcd073f12d046223/val"


def fp_twin_bank():
    idx = read(CACHE / "index.json"); lut = {}
    for sh in idx["shards"]:
        folder = ROOT / Path(sh["path"]).parent
        rec = read(folder / "receipt.json")
        if "/FP/" not in sh["path"]:
            continue
        e = np.load(folder / "energy.npy", mmap_mode="r"); c = np.load(folder / "coherence.npy", mmap_mode="r")
        for j, p in enumerate(rec["paths"]):
            lut[p] = (e, c, j)
    return lut


def main():
    dev = torch.device("cuda")
    cfg = read(V1 / "config.json"); index = read(V1 / "bank_index.json"); ready = read(V1 / "ready.json")
    state = torch.load(ROOT / cfg["acoustic_checkpoint"], map_location="cpu", weights_only=False)
    model = AcousticEncoder(**cfg["acoustic_model"]).to(dev).eval(); model.load_state_dict(state["model"])
    twins = fp_twin_bank()
    res, E = {}, {"observed": [], "fp_twin": []}
    for entry in index["scenes"]:
        if entry["split"] != "val":
            continue
        scene = entry["scene_id"]
        cand, observed, queries = pe.embeddings(ROOT, entry, ready, model, dev, 256)
        tw = []
        for q in queries:
            e, c, j = twins[q["fp_rir_path"]]
            tw.append(roll_features(np.asarray(e[j]), np.asarray(c[j]), q["channel_roll"]))
        twin = pe.encode(model, np.stack([t[0] for t in tw]), np.stack([t[1] for t in tw]), dev)
        xy = np.asarray(entry["candidate_xz"]); truth = np.array([[q["centre_xyz_m"][0], q["centre_xyz_m"][2], q["world_yaw_deg"]] for q in queries])
        C = torch.tensor(cand, device=dev)
        out = {}
        for name, Q in (("observed", observed), ("fp_twin", twin)):
            s = torch.einsum("cyd,nd->ncy", C, torch.tensor(Q, device=dev))
            k = s.reshape(len(Q), -1).argmax(1).cpu().numpy()
            e_, ye = errors(xy, truth, k // 36, k % 36)
            out[name] = metrics(e_, ye); E[name].append((e_, ye))
        sim = (observed * twin).sum(1) / np.linalg.norm(observed, axis=1) / np.linalg.norm(twin, axis=1)
        out["cos_observed_vs_twin_median"] = float(np.median(sim))
        res[scene] = out
        print(scene, {k: round(100 * v["R@1m"], 1) for k, v in out.items() if isinstance(v, dict)}, flush=True)
    allm = {k: metrics(np.concatenate([x[0] for x in v]), np.concatenate([x[1] for x in v])) for k, v in E.items()}
    eo = np.concatenate([x[0] for x in E["observed"]]); et = np.concatenate([x[0] for x in E["fp_twin"]])
    allm["gap_R@1m"] = float((et <= 1).mean() - (eo <= 1).mean()); allm["gap_ci"] = paired_ci(et <= 1, eo <= 1)
    res["all"] = allm
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gap01_hssd.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(allm, indent=1))


if __name__ == "__main__":
    main()
