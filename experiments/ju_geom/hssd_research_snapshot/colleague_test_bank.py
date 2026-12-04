#!/usr/bin/env python3
"""Test bank + query embeddings for the colleague's full-scene 'all' encoder (3 pilot test scenes),
so its fused test number can be computed once. Reads the test FP bank RIRs (6 bases per cell) and
Observed query RIRs from the shared dataset, extracts energy/coherence/envelope with the snapshot
code, encodes on CPU, and writes outputs/hssd_research/emb_colleague/test/<scene>_{cand,obs}.npy
in the (cells,36,128)/(n,128) layout used by test_eval_encoder-style scoring. Resumable per scene."""
from __future__ import annotations

import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(16)
from hssd_paths import JU
ROOT = JU / "workspace" / "hssd_root"
SNAP = ROOT / "AcousticContrastive/tools/full_dense_val/ccc4a5b23d16a997"
sys.path.insert(0, str(SNAP))
from acoustic_branch.features import extract, roll_features
from acoustic_branch.envelope_cache import extract as env_extract
from acoustic_branch.contracts import recipe
from common import OUT, V1, load_scene
from colleague_encoder_eval import load_model, query_feats, encode, assemble

TEST_EVAL = ROOT / "AcousticContrastive/pilots/scene_subset_v1/corrected_yup_v2/evaluation"


def bank_feats(path):
    raw = np.load(path); e, c = extract(raw); n = env_extract(raw)
    return e.astype(np.float32), c.astype(np.float32), n.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--tag", help="Separate embedding tag for a candidate checkpoint.")
    parser.add_argument("--evaluate-test", action="store_true", required=True,
                        help="Prepare held-out embeddings only after a documented Go.")
    args = parser.parse_args()
    if bool(args.ckpt) != bool(args.tag):
        parser.error("Specify --ckpt and --tag together for a candidate checkpoint.")
    if args.tag == "colleague":
        parser.error("Use a new tag for the candidate checkpoint.")
    if args.ckpt is None:
        model = load_model()
    else:
        from eval_colleague_ckpt import get_model
        model = get_model(str(args.ckpt))
    destination = OUT / f"emb_{args.tag or 'colleague'}" / "test"
    destination.mkdir(parents=True, exist_ok=True)
    entries = json.loads((TEST_EVAL / "bank_index.json").read_text())["scenes"]
    for e in entries:
        s = e["scene_id"]; t0 = time.time()
        if (destination / f"{s}_obs.npy").exists():
            continue
        sched = json.loads((ROOT / e["schedule_path"]).read_text()); pos = sched["positions"]
        d = load_scene(V1 / "score_cache" / "test" / s)
        assert np.allclose(d["xy"], [[p["centre_xyz_m"][0], p["centre_xyz_m"][2]] for p in pos], atol=1e-6)
        files = [ROOT / f"RIR/FP/test/{s}/records/p{p['pose_id']:05d}/base_acoustic_yaw_{b:03d}.npy" for p in pos for b in range(0, 60, 10)]
        shards = []
        for first in range(0, len(files), 256):
            with ThreadPoolExecutor(24) as ex:
                feats = list(ex.map(bank_feats, files[first:first + 256]))
            rolled = []
            for r in range(6):
                rf = [(np.roll(f[0], r, 0), np.roll(f[1], r, 1), np.roll(f[2], r, 0)) for f in feats]
                rolled.append(encode(model, rf))
            shards.append((first, np.stack(rolled, 1)))                      # (n, 6 rolls, 128)
            if (first // 256) % 10 == 0:
                print(s, first, "/", len(files), f"{time.time() - t0:.0f}s", flush=True)
        cand = assemble(shards, len(pos))
        q = json.loads((ROOT / e["observation_schedule_path"]).read_text())["queries"]
        with ThreadPoolExecutor(16) as ex:
            qf = list(ex.map(lambda x: query_feats(ROOT / x["observed_rir_path"], x["channel_roll"]), q))
        obs = encode(model, qf)
        np.save(destination / f"{s}_cand.npy", cand); np.save(destination / f"{s}_obs.npy", obs)
        print("done", s, cand.shape, obs.shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
