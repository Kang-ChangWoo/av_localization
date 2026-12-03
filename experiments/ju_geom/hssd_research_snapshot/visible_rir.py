#!/usr/bin/env python3
"""Visible-geometry RIR: an image-source early response from the 11 predicted rays only.

The camera sees a 100 deg fan. Its 11 ray endpoints (bearing (k-5)*10 deg from the
heading, range r_k) are joined into wall segments; every segment that is not too
oblique to its neighbours is a reflector. For the co-located source/receiver ring
(6 mics, radius 0.05 m, angles [pi,4pi/3,5pi/3,0,pi/3,2pi/3] about the heading, the
same convention as the HSSD RIR metadata), first- and second-order image sources are
built over the visible segments and rendered as impulses with 1/path amplitude at
48 kHz, direct sound at sample 7 like the real renders. The result is passed through
the frozen feature extractor and encoder trunk to give e_vis(q): the acoustic
embedding of *what the camera can explain*. Nothing invisible is modelled, by design.

Handedness of the ring relative to the camera (left/right) is not written down for
HSSD, so it is calibrated on the TRAIN split: the sign whose synthetic coherence
features agree better with the real observed features is kept (no ground-truth pose
is used, only the frozen inputs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
from acoustic_branch.features import extract            # noqa: E402
from acoustic_branch.data import read                   # noqa: E402
from acoustic_branch.train import AcousticEncoder       # noqa: E402
from common import OUT, ROOT, V1, SPLITS                # noqa: E402

FS = 48000; C = 343.0; DIRECT = 7; N = DIRECT + int(0.130 * FS)
BEAR = np.deg2rad((np.arange(11) - 5) * 10.0)
MIC_ANG = np.array([np.pi, 4 * np.pi / 3, 5 * np.pi / 3, 0.0, np.pi / 3, 2 * np.pi / 3])
RING = 0.05


def mic_positions(hand):
    return np.stack([RING * np.cos(MIC_ANG), hand * RING * np.sin(MIC_ANG)], 1)      # (6,2), x = heading


def segments(rays, cap=9.5):
    P = np.stack([rays * np.cos(BEAR), rays * np.sin(BEAR)], 1)
    segs = []
    for k in range(len(rays) - 1):
        if rays[k] >= cap or rays[k + 1] >= cap or np.linalg.norm(P[k + 1] - P[k]) > 4.0:
            continue                                                            # capped ray or a depth jump: no wall
        segs.append((P[k], P[k + 1]))
    return segs


def reflect(point, a, b):
    """Mirror `point` across the line through a,b; return (image, normal_unit, foot_in_segment)."""
    d = b - a; n = np.array([-d[1], d[0]]); n /= max(np.linalg.norm(n), 1e-9)
    t = np.dot(point - a, d) / max(np.dot(d, d), 1e-12)
    foot_in = -0.1 <= t <= 1.1
    return point - 2 * np.dot(point - a, n) * n, n, foot_in


def image_sources(segs, max_order=2):
    """Co-located source at the origin. Returns list of (image_xy, order)."""
    out = []
    src = np.zeros(2)
    first = []
    for i, (a, b) in enumerate(segs):
        img, n, ok = reflect(src, a, b)
        if ok:
            first.append((img, i)); out.append((img, 1))
    if max_order >= 2:
        for img1, i1 in first:
            for j, (a, b) in enumerate(segs):
                if j == i1:
                    continue
                img2, n, ok = reflect(img1, a, b)
                if ok and np.linalg.norm(img2) > np.linalg.norm(img1):      # path must grow
                    out.append((img2, 2))
    return out


def synth_rir(rays, hand=1.0, max_order=2):
    rir = np.zeros((6, N), np.float32)
    rir[:, DIRECT] = 1.0
    mics = mic_positions(hand)
    for img, order in image_sources(segments(rays), max_order):
        for m in range(6):
            path = np.linalg.norm(img - mics[m])
            tau = DIRECT + path / C * FS
            i = int(np.floor(tau)); f = tau - i
            if i + 1 < N:
                amp = (0.7 ** order) / max(path, 0.1)
                rir[m, i] += amp * (1 - f); rir[m, i + 1] += amp * f
    return rir


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--rays", choices=["true", "recovered"], default="recovered")
    a = p.parse_args()
    dev = torch.device("cuda")
    cfg = read(V1 / "config.json")
    st = torch.load(ROOT / cfg["acoustic_checkpoint"], map_location="cpu", weights_only=False)
    trunk = AcousticEncoder(**cfg["acoustic_model"]).to(dev).eval(); trunk.load_state_dict(st["model"])
    # handedness calibration on train: agreement of synthetic vs observed coherence features
    hand_score = {}
    rays_tr = np.load(OUT / f"{'true' if a.rays == 'true' else 'recovered'}_rays_train.npz")
    for hand in (1.0, -1.0):
        agree = []
        for s in SPLITS["train"][:3]:
            R = rays_tr[f"{s}__rays"][:60]
            obs = np.load(OUT / "emb" / "train" / f"{s}_obsfeat.npz")["coherence"][:60].astype(np.float32)
            for r, oc in zip(R, obs):
                try:
                    en, co = extract(synth_rir(r, hand))
                except ValueError:
                    continue                                    # no specular visible reflection
                sc, so = co.reshape(-1), oc.reshape(-1)
                agree.append(float(np.dot(sc, so) / (np.linalg.norm(sc) * np.linalg.norm(so) + 1e-9)))
        hand_score[hand] = float(np.mean(agree))
    hand = max(hand_score, key=hand_score.get)
    print("handedness calibration (train, coherence cosine):", hand_score, "->", hand, flush=True)
    for split in a.splits:
        src = "true" if (a.rays == "true" and split != "test") else "recovered"
        rays = np.load(OUT / f"{src}_rays_{split}.npz")
        out = {}
        for s in SPLITS[split]:
            E, Cc, valid = [], [], []
            for r in rays[f"{s}__rays"]:
                try:
                    en, co = extract(synth_rir(r, hand)); valid.append(True)
                except ValueError:
                    en, co = np.zeros((6, 19, 95), np.float32), np.zeros((2, 6, 2, 19), np.float32); valid.append(False)
                E.append(en); Cc.append(co)
            E, Cc, valid = np.stack(E).astype(np.float32), np.stack(Cc).astype(np.float32), np.array(valid)
            with torch.inference_mode():
                emb = trunk(torch.tensor(E, device=dev), torch.tensor(Cc, device=dev)).cpu().numpy()
            emb[~valid] = 0.0
            out[f"{s}__evis"] = emb; out[f"{s}__valid"] = valid; out[f"{s}__energy"] = E.astype(np.float16)
            print(split, s, emb.shape, "valid", round(float(valid.mean()), 3), flush=True)
        np.savez_compressed(OUT / "emb" / f"visible_rir_{split}.npz", hand=hand, **out)
    (OUT / "emb" / "visible_rir_calibration.json").write_text(json.dumps(dict(hand_score=hand_score, hand=hand, rays=a.rays)))


if __name__ == "__main__":
    main()
