#!/usr/bin/env python3
"""Acoustic-only localisation of several encoders on the lite 19-scene val protocol.

For each scene: bank embeddings for 6 headings per cell (rolls of the base-000 features),
query embeddings, cosine score (C,6) -> argmax -> xy error. Metrics per scene and pooled:
R@1m, far confusion (>5 m), truth rank. Scene-cluster bootstrap CI for paired differences
against the frozen encoder. Also reports the pilot 3 scenes separately for calibration
against the full protocol. CPU.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(16)
from hssd_paths import JU
sys.path.insert(0, str(JU / "code"))
from acoustic_branch.data import read
from acoustic_branch.train import AcousticEncoder
from common import OUT, ROOT, V1

PILOT_VAL = {"102344457", "105515448_173104512", "108736737_177263406"}


def load_encoder(path):
    cfg = read(V1 / "config.json"); m = AcousticEncoder(**cfg["acoustic_model"]).eval()
    st = torch.load(path, map_location="cpu", weights_only=False); m.load_state_dict(st["model"]); return m


@torch.no_grad()
def embed(model, E, C, bs=512):
    out = []
    for k in range(0, len(E), bs):
        out.append(model(torch.tensor(E[k:k + bs].astype(np.float32)), torch.tensor(C[k:k + bs].astype(np.float32))).numpy())
    return np.concatenate(out)


def evaluate(model, z):
    valid, q_valid = z["valid"], z["q_valid"]
    if not valid.any() or not q_valid.any():
        raise ValueError("Lite evaluation requires valid bank cells and valid queries")
    E, C, xyz = z["energy"][valid], z["coherence"][valid], z["xyz"][valid]
    bank = []
    for roll in range(6):                                   # heading = roll * 60 deg relative to base 000
        Er = np.roll(E, roll, axis=1); Cr = np.roll(C, roll, axis=2)
        bank.append(embed(model, Er, Cr))
    bank = np.stack(bank, 1)                                 # (cells, 6, 128)
    q = embed(model, z["q_energy"][q_valid], z["q_coherence"][q_valid])
    S = np.einsum("chd,nd->nch", bank, q)
    best = S.reshape(len(q), -1).argmax(1) // 6
    gt = z["q_xyz"][q_valid][:, [0, 2]]; err = np.linalg.norm(xyz[best][:, [0, 2]] - gt, axis=1)
    d = np.linalg.norm(xyz[None, :, [0, 2]] - gt[:, None], axis=2); g = d.argmin(1)
    sxy = S.max(2); rank = (sxy > sxy[np.arange(len(q)), g][:, None]).sum(1) + 1
    return err, rank


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoders", nargs="+", required=True, help="name=path, first one is the reference")
    p.add_argument("--tag", default="")
    p.add_argument("--parity-baseline", type=float, help="Report the seed spread against a fixed lite macro reference.")
    a = p.parse_args()
    encs = dict(e.split("=", 1) for e in a.encoders)
    scenes = json.loads((ROOT / "manifests/scene_splits_v1.json").read_text())["val"]
    files = [OUT / "lite_val" / f"{scene}.npz" for scene in sorted(scenes)]
    per = {n: {} for n in encs}; errs = {n: {} for n in encs}
    for f in files:
        z = dict(np.load(f, allow_pickle=True)); s = f.stem
        for n, path in encs.items():
            model = load_encoder(path if Path(path).is_absolute() else ROOT / path)
            err, rank = evaluate(model, z)
            errs[n][s] = err
            per[n][s] = dict(n=int(len(err)), R1=float((err <= 1).mean()), R2=float((err <= 2).mean()), far5=float((err > 5).mean()),
                             median_rank=float(np.median(rank)), cells=int(z["valid"].sum()))
        print(s, {n: round(100 * per[n][s]["R1"], 1) for n in encs}, flush=True)
    ref = list(encs)[0]; scenes = sorted(per[ref]); res = dict(per_scene=per, summary={})
    rng = np.random.default_rng(0)
    for n in encs:
        e_all = np.concatenate([errs[n][s] for s in scenes]); pil = np.concatenate([errs[n][s] for s in scenes if s in PILOT_VAL])
        d_scene = np.array([per[n][s]["R1"] - per[ref][s]["R1"] for s in scenes])
        boots = [np.mean(d_scene[rng.integers(0, len(scenes), len(scenes))]) for _ in range(10000)]
        res["summary"][n] = dict(pooled_R1=float((e_all <= 1).mean()), scene_macro_R1=float(np.mean([per[n][s]["R1"] for s in scenes])),
                                 far5=float((e_all > 5).mean()), pilot3_R1=float((pil <= 1).mean()),
                                 delta_macro_vs_ref=float(d_scene.mean()), scene_ci=[float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                                 scenes_improved=int((d_scene > 0).sum()), scenes=len(scenes))
        print(n, res["summary"][n], flush=True)
    if a.parity_baseline is not None:
        values = np.array([row["scene_macro_R1"] for row in res["summary"].values()])
        if len(values) < 2:
            p.error("--parity-baseline requires two or more encoders")
        mean = float(values.mean())
        if mean >= a.parity_baseline:
            decision = "Go (mean parity)"
        elif values.max() >= a.parity_baseline:
            decision = "Pivot (seed-sensitive)"
        else:
            decision = "Stop"
        res["parity"] = dict(decision=decision, reference=a.parity_baseline, mean=mean,
                             sample_std=float(values.std(ddof=1)), minimum=float(values.min()), maximum=float(values.max()))
        print("parity", res["parity"], flush=True)
    (OUT / f"lite_eval{a.tag}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
