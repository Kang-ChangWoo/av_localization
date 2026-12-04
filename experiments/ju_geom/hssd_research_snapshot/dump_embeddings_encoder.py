#!/usr/bin/env python3
"""Candidate/query embeddings of a fine-tuned encoder for the pilot val+test scenes, in the
same layout as outputs/hssd_research/emb/<split>/<scene>_{cand,obs}.npy, under emb_<tag>/.
Lets stage3_adapt.py (fusion gates) run unchanged on top of the new encoder via HSSD_EMB_DIR."""
from __future__ import annotations

import argparse, sys

import numpy as np
import torch

torch.set_num_threads(16)
from hssd_paths import JU
sys.path.insert(0, str(JU / "code"))
import acoustic_branch.data as data_mod
from gap01_hssd import safe_path
data_mod.safe_path = safe_path
import acoustic_branch.pilot_evaluate as pe
pe.safe_path = safe_path
from acoustic_branch.data import read
from acoustic_branch.train import AcousticEncoder
from common import OUT, ROOT, V1

TEST_EVAL = ROOT / "AcousticContrastive/pilots/scene_subset_v1/corrected_yup_v2/evaluation"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", required=True); p.add_argument("--tag", required=True)
    p.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val"])
    a = p.parse_args()
    cfg = read(V1 / "config.json"); m = AcousticEncoder(**cfg["acoustic_model"]).eval()
    m.load_state_dict(torch.load(a.encoder, map_location="cpu", weights_only=False)["model"])
    index = read(V1 / "bank_index.json")
    for split in a.splits:
        out = OUT / f"emb_{a.tag}" / split; out.mkdir(parents=True, exist_ok=True)
        if split == "test":
            ready = read(TEST_EVAL / "ready.json"); entries = read(TEST_EVAL / "bank_index.json")["scenes"]
        else:
            ready = read(V1 / "ready.json"); entries = [e for e in index["scenes"] if e["split"] == split]
        for e in entries:
            s = e["scene_id"]
            if (out / f"{s}_obs.npy").exists():
                continue
            cand, obs, _ = pe.embeddings(ROOT, e, ready, m, torch.device("cpu"), 256)
            np.save(out / f"{s}_cand.npy", cand.astype(np.float32)); np.save(out / f"{s}_obs.npy", obs.astype(np.float32))
            print(split, s, cand.shape, obs.shape, flush=True)


if __name__ == "__main__":
    main()
