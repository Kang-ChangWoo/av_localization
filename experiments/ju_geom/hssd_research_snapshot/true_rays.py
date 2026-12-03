#!/usr/bin/env python3
"""Exact predicted rays for train/val from the frozen v1 vision outputs (vision/<split>/*.npz).

Same layout as recover_rays.py output: rays (n,11) in metres and beta (n,11) = 1/scale,
so stage3 can switch between the exact rays (train/val only) and the recovered ones.
"""
import sys
from pathlib import Path

import numpy as np

JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
from acoustic_branch.pilot_evaluate import angular_rays   # noqa: E402
from common import OUT, V1, SPLITS                          # noqa: E402

for split in ("train", "val"):
    out = {}
    for s in SPLITS[split]:
        with np.load(V1 / "vision" / split / f"{s}.npz") as v:
            pairs = [angular_rays(l, c) for l, c in zip(v["location"], v["scale"])]
        out[f"{s}__rays"] = np.array([p[0] for p in pairs])
        out[f"{s}__beta"] = 1.0 / np.array([p[1] for p in pairs])
    np.savez_compressed(OUT / f"true_rays_{split}.npz", **out)
    print(split, {k: v.shape for k, v in out.items() if k.endswith('rays')})
