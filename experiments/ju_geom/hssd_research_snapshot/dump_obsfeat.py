#!/usr/bin/env python3
"""Cache the frozen acoustic *input features* (energy, coherence) of every query RIR,
channel-rolled into the candidate frame exactly as pilot_evaluate.embeddings does,
so a conditioned pass through the frozen encoder trunk can run on train/val/test.
Check: the frozen trunk on these features reproduces the cached query embeddings.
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
from acoustic_branch.data import read                 # noqa: E402
from acoustic_branch.features import roll_features    # noqa: E402
from acoustic_branch.train import AcousticEncoder     # noqa: E402
from common import OUT, ROOT, V1, SPLITS              # noqa: E402

EMB = OUT / "emb"
TEST_EVAL = ROOT / "AcousticContrastive/pilots/scene_subset_v1/corrected_yup_v2/evaluation"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-test", action="store_true", help="Prepare the held-out artifacts for a documented Go.")
    args = parser.parse_args()
    dev = torch.device("cuda")
    cfg = read(V1 / "config.json"); index = read(V1 / "bank_index.json")
    state = torch.load(ROOT / cfg["acoustic_checkpoint"], map_location="cpu", weights_only=False)
    model = AcousticEncoder(**cfg["acoustic_model"]).to(dev).eval(); model.load_state_dict(state["model"])
    ready = dict.fromkeys(("train", "val"), read(V1 / "ready.json"))
    sched = {e["scene_id"]: e["observation_schedule_path"] for e in index["scenes"]}
    if args.include_test:
        ready["test"] = read(TEST_EVAL / "ready.json")
        for e in read(TEST_EVAL / "bank_index.json")["scenes"]:
            sched[e["scene_id"]] = e["observation_schedule_path"]
    for split in ready:
        for scene in SPLITS[split]:
            oe, oc, rec = pe.feature_arrays(ROOT, ready[split], scene, "Observed")
            queries = read(ROOT / sched[scene])["queries"]
            lut = {p: i for i, p in enumerate(rec["paths"])}
            E, C = [], []
            for q in queries:
                i = lut[q["observed_rir_path"]]
                en, co = roll_features(np.asarray(oe[i], np.float32), np.asarray(oc[i], np.float32), q["channel_roll"])
                E.append(en); C.append(co)
            E, C = np.stack(E), np.stack(C)
            np.savez_compressed(EMB / split / f"{scene}_obsfeat.npz", energy=E.astype(np.float16), coherence=C.astype(np.float16))
            with torch.inference_mode():
                emb = model(torch.tensor(E, device=dev), torch.tensor(C, device=dev)).cpu().numpy()
            ref = np.load(EMB / split / f"{scene}_obs.npy")
            print(split, scene, E.shape, C.shape, "max|emb-cached|", float(np.abs(emb - ref).max()), flush=True)


if __name__ == "__main__":
    main()
