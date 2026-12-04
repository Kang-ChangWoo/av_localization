#!/usr/bin/env python3
"""Test ONCE (3 test scenes, full protocol) for a fine-tuned acoustic encoder.

Bank and query embeddings are recomputed from the frozen feature caches (test evaluation
bank + Observed features, as the original pipeline did); vision scores come from the cached
test score maps. The fusion weight w is chosen on the 3 VAL scenes for the same encoder, then
applied once to test. Reports acoustic-only, fused, far confusion, and paired CI vs the frozen
encoder at its own val-selected w. CPU.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(16)
JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
import acoustic_branch.data as data_mod
from gap01_hssd import safe_path
data_mod.safe_path = safe_path
import acoustic_branch.pilot_evaluate as pe
pe.safe_path = safe_path
from acoustic_branch.data import read
from acoustic_branch.train import AcousticEncoder
from acoustic_branch.evaluation import standardized
from common import OUT, ROOT, V1, load_scene, paired_ci

W = np.round(np.arange(0, 1.0001, 0.05), 2)
TEST_EVAL = ROOT / "AcousticContrastive/pilots/scene_subset_v1/corrected_yup_v2/evaluation"


def load_model(path):
    cfg = read(V1 / "config.json"); m = AcousticEncoder(**cfg["acoustic_model"]).eval()
    st = torch.load(path, map_location="cpu", weights_only=False); m.load_state_dict(st["model"]); return m


def scores(model, split):
    """per query: ok(w) over the grid for fused, plus acoustic-only error."""
    index = read(V1 / "bank_index.json")
    if split == "val":
        ready = read(V1 / "ready.json"); entries = [e for e in index["scenes"] if e["split"] == "val"]
    else:
        ready = read(TEST_EVAL / "ready.json"); entries = read(TEST_EVAL / "bank_index.json")["scenes"]
    M, E, scn = [], [], []
    for entry in entries:
        s = entry["scene_id"]; d = load_scene(V1 / "score_cache" / split / s)
        cand, obs, queries = pe.embeddings(ROOT, entry, ready, model, torch.device("cpu"), 256)
        assert len(queries) == len(d["truth"])
        for i in range(len(obs)):
            gt = d["truth"][i]; dist = np.linalg.norm(d["xy"] - gt[:2], axis=1)
            za = standardized(np.einsum("cyd,d->cy", cand, obs[i])); zv = np.asarray(d["scores"][i, 0])
            M.append([bool(dist[int(((1 - w) * zv + w * za).argmax()) // 36] <= 1.0) for w in W]); E.append(dist[int(za.argmax()) // 36]); scn.append(s)
    return np.array(M), np.array(E), np.array(scn)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoders", nargs="+", required=True, help="name=path; first is the frozen reference"); p.add_argument("--tag", default="")
    a = p.parse_args()
    res = {}; ref = None
    for spec in a.encoders:
        name, path = spec.split("=", 1); model = load_model(path if Path(path).is_absolute() else ROOT / path)
        Mv, Ev, _ = scores(model, "val"); j = int(np.argmax(Mv.mean(0)))
        Mt, Et, st = scores(model, "test")
        r = dict(val_best_w=float(W[j]), val_fused=float(Mv[:, j].mean()), val_acoustic=float((Ev <= 1).mean()),
                 test_fused=float(Mt[:, j].mean()), test_fused_w010=float(Mt[:, 2].mean()), test_acoustic=float((Et <= 1).mean()),
                 test_far5=float((Et > 5).mean()), test_per_scene_fused={s: float(Mt[st == s][:, j].mean()) for s in np.unique(st)},
                 test_acoustic_per_scene={s: float((Et[st == s] <= 1).mean()) for s in np.unique(st)}, n_test=int(len(Et)))
        if ref is None:
            ref = (Mt[:, j], Et <= 1)
        else:
            r["test_fused_delta_vs_frozen"] = float(Mt[:, j].mean() - ref[0].mean()); r["ci"] = paired_ci(Mt[:, j], ref[0])
            r["test_acoustic_delta_vs_frozen"] = float((Et <= 1).mean() - ref[1].mean()); r["ci_acoustic"] = paired_ci(Et <= 1, ref[1])
        res[name] = r; print(name, json.dumps(r), flush=True)
    (OUT / f"test_eval_encoder{a.tag}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
