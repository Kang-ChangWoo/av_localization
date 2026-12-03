#!/usr/bin/env python3
"""Omnidirectional early-reflection envelope of every query RIR (observed, and FP twin).

Channel mean of the 6-mic ring (source at the ring centre, so the mean is the
omni response), 500-4000 Hz band, Hilbert envelope, 0.5 ms bins from 2 ms to
64 ms after the direct sound (direct peak index taken per RIR), normalised to
unit maximum. Bin b covers delay [2 + 0.5 b, 2.5 + 0.5 b) ms, i.e. a co-located
first-order wall reflection at perpendicular distance d lands in
b = (2 d / 343 * 1000 - 2) / 0.5. No ground truth is read.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import signal

from common import OUT, ROOT, scene_dirs

SR = 48000; START_MS = 2.0; END_MS = 64.0; BIN_MS = 0.5
NB = int((END_MS - START_MS) / BIN_MS)
SOS = signal.butter(4, [500, 4000], btype="bandpass", fs=SR, output="sos")


def omni_envelope(rir):
    x = np.asarray(rir, np.float64).mean(0)
    direct = int(np.abs(x[:200]).argmax())
    x = signal.sosfiltfilt(SOS, np.pad(x, 2048))[2048:-2048]
    env = np.abs(signal.hilbert(x))
    a = direct + int(START_MS * SR / 1000); step = int(BIN_MS * SR / 1000)
    seg = env[a: a + NB * step]
    seg = np.pad(seg, (0, NB * step - len(seg))).reshape(NB, step).mean(1)
    return (seg / max(seg.max(), 1e-12)).astype(np.float32), direct


def run(split, role):
    out = {}
    for folder in scene_dirs(split):
        qs = json.loads((folder / "queries.json").read_text())
        key = "observed_rir_path" if role == "observed" else "fp_rir_path"
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(lambda q: omni_envelope(np.load(ROOT / q[key])), qs))
        out[f"{folder.name}__env"] = np.stack([r[0] for r in res])
        out[f"{folder.name}__direct"] = np.array([r[1] for r in res])
        print(split, role, folder.name, len(qs), "direct idx median", int(np.median(out[f'{folder.name}__direct'])), flush=True)
    np.savez_compressed(OUT / f"envelopes_{split}_{role}.npz", **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--roles", nargs="+", default=["observed", "fp"])
    a = p.parse_args()
    for s in a.splits:
        for r in a.roles:
            run(s, r)
