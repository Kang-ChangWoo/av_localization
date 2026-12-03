#!/usr/bin/env python3
"""Frozen embeddings of (furnished query, proxy twin) pairs for train (12 scenes) and val (3).

Reads the acoustic training cache (energy/coherence per RIR), rolls channels into the
candidate frame exactly as training does, runs the frozen encoder on CPU and saves
o_f, o_t (n,128) with scene ids and poses. Also the in-scene twin-retrieval recall@1m
of the identity map, the simplest acoustic-only invariance measure. No GPU, no test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(8)
JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
import acoustic_branch.data as data_mod                  # noqa: E402
from gap01_hssd import safe_path                          # noqa: E402
data_mod.safe_path = safe_path
from acoustic_branch.data import read, load_manifest      # noqa: E402
from acoustic_branch.features import roll_features        # noqa: E402
from acoustic_branch.train import AcousticEncoder         # noqa: E402
from common import OUT, ROOT, V1                          # noqa: E402

ACFG = ROOT / "AcousticContrastive/pilots/scene_subset_v1/corrected_yup_v2/config.json"
CACHE = ROOT / "AcousticContrastive/features/5b52966f431ea529/subsets/86a06c33b721b762/corrected_yup_v2/bcd073f12d046223"


def shard_lut(split):
    lut = {}
    for sh in read(CACHE / split / "index.json")["shards"]:
        folder = ROOT / Path(sh["path"]).parent; rec = read(folder / "receipt.json")
        e = np.load(folder / "energy.npy", mmap_mode="r"); c = np.load(folder / "coherence.npy", mmap_mode="r")
        for j, p in enumerate(rec["paths"]):
            lut[p] = (e, c, j)
    return lut


def main():
    cfg = read(V1 / "config.json"); acfg = read(ACFG)
    st = torch.load(ROOT / cfg["acoustic_checkpoint"], map_location="cpu", weights_only=False)
    model = AcousticEncoder(**cfg["acoustic_model"]).eval(); model.load_state_dict(st["model"])
    out = {}
    for split in ("train", "val"):
        records, _ = load_manifest(ROOT, split, acfg)
        lut = shard_lut(split)
        of, ot, scene, xyz, yaw = [], [], [], [], []
        for b in range(0, len(records), 256):
            batch = records[b:b + 256]
            F = [roll_features(*[np.asarray(a, np.float32) for a in lut[q["observed"]["path"]][:2]][0:0] or
                 (np.asarray(lut[q["observed"]["path"]][0][lut[q["observed"]["path"]][2]], np.float32),
                  np.asarray(lut[q["observed"]["path"]][1][lut[q["observed"]["path"]][2]], np.float32)), q["observed"]["roll"]) for q in batch]
            T = [roll_features(np.asarray(lut[q["candidates"][0]["path"]][0][lut[q["candidates"][0]["path"]][2]], np.float32),
                               np.asarray(lut[q["candidates"][0]["path"]][1][lut[q["candidates"][0]["path"]][2]], np.float32),
                               q["candidates"][0]["roll"]) for q in batch]
            with torch.inference_mode():
                of.append(model(torch.tensor(np.stack([f[0] for f in F])), torch.tensor(np.stack([f[1] for f in F]))).numpy())
                ot.append(model(torch.tensor(np.stack([t[0] for t in T])), torch.tensor(np.stack([t[1] for t in T]))).numpy())
            scene += [q["scene_id"] for q in batch]; xyz += [q["observed"]["xyz"] for q in batch]; yaw += [q["observed"]["yaw"] for q in batch]
            print(split, b + len(batch), "/", len(records), flush=True)
        of, ot = np.concatenate(of), np.concatenate(ot); scene = np.array(scene); xyz = np.array(xyz); yaw = np.array(yaw)
        # identity in-scene twin retrieval: furnished query vs the twins of every pose in its scene
        hits, tot = 0, 0
        for s in np.unique(scene):
            m = scene == s; sim = of[m] @ ot[m].T; j = sim.argmax(1)
            d = np.linalg.norm(xyz[m][j][:, [0, 2]] - xyz[m][:, [0, 2]], axis=1); hits += int((d < 1).sum()); tot += int(m.sum())
        print(split, "identity in-scene twin retrieval R@1m", round(hits / tot, 4), "n", tot, "scenes", len(np.unique(scene)), flush=True)
        out[split] = dict(of=of, ot=ot, scene=scene, xyz=xyz, yaw=yaw, identity_r1=hits / tot)
        np.savez_compressed(OUT / "emb" / f"twin_pairs_{split}.npz", of=of, ot=ot, scene=scene, xyz=xyz, yaw=yaw)
    (OUT / "twin_pairs_summary.json").write_text(json.dumps({k: dict(n=int(len(v["of"])), identity_r1=v["identity_r1"]) for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
