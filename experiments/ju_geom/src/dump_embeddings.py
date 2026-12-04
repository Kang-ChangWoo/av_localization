#!/usr/bin/env python3
"""Frozen acoustic embeddings for every v1 scene (encoder never trained here).

train/val: re-encoded exactly as reliability_fusion.cache does (pilot_evaluate.embeddings).
test: the frozen files the original test cache was built from, copied by reference.
Check: cosine scores reproduce the cached acoustic z-score up to standardisation.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from hssd_paths import JU
sys.path.insert(0, str(JU / "code"))
import acoustic_branch.data as data_mod   # noqa: E402
from gap01_hssd import safe_path           # noqa: E402
data_mod.safe_path = safe_path
import acoustic_branch.pilot_evaluate as pe   # noqa: E402
pe.safe_path = safe_path
from acoustic_branch.data import read          # noqa: E402
from acoustic_branch.evaluation import standardized   # noqa: E402
from acoustic_branch.train import AcousticEncoder     # noqa: E402
from common import OUT, ROOT, V1, load_scene           # noqa: E402

EMB = OUT / "emb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-test", action="store_true", help="Prepare the held-out artifacts for a documented Go.")
    args = parser.parse_args()
    dev = torch.device("cuda")
    cfg = read(V1 / "config.json"); index = read(V1 / "bank_index.json"); ready = read(V1 / "ready.json")
    state = torch.load(ROOT / cfg["acoustic_checkpoint"], map_location="cpu", weights_only=False)
    model = AcousticEncoder(**cfg["acoustic_model"]).to(dev).eval(); model.load_state_dict(state["model"])
    jobs = [(e["split"], e["scene_id"], e) for e in index["scenes"] if e["split"] in ("train", "val")]
    if args.include_test:
        jobs += [("test", s, None) for s in index["selection"]["test"]]
    for split, scene, entry in jobs:
        (EMB / split).mkdir(parents=True, exist_ok=True)
        cp, op = EMB / split / f"{scene}_cand.npy", EMB / split / f"{scene}_obs.npy"
        if entry is None:
            src = ROOT / "AcousticContrastive/pilots/scene_subset_v1/corrected_yup_v2/evaluation"
            pre = cfg["acoustic_sha256"][:12]
            cand = np.load(src / f"{scene}_candidate_embeddings_{pre}.npy"); obs = np.load(src / f"{scene}_observed_embeddings_{pre}.npy")
        elif cp.exists() and op.exists():
            cand, obs = np.load(cp), np.load(op)
        else:
            cand, obs, _ = pe.embeddings(ROOT, entry, ready, model, dev, 256)
        np.save(cp, cand.astype(np.float32)); np.save(op, obs.astype(np.float32))
        d = load_scene(V1 / "score_cache" / split / scene)
        worst = 0.0
        for i in range(0, len(obs), max(1, len(obs) // 20)):
            a = standardized(np.einsum("cyd,d->cy", cand, obs[i]))
            worst = max(worst, float(np.abs(a - np.asarray(d["scores"][i, 1])).max()))
        print(split, scene, cand.shape, obs.shape, "max |z_a - cache| on sample", worst, flush=True)


if __name__ == "__main__":
    main()
