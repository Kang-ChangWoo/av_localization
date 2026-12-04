#!/usr/bin/env python3
"""Strongest simple baseline check: the colleague's full-scene (116 train scenes, 8-way mined
negatives, features=all incl. envelope, GPU, epoch-3 'best') acoustic encoder, evaluated under
MY protocols so that cycle-7's fine-tuned encoder has a fair reference.

  val-19 lite   : acoustic-only, bank = their dense-val bank embeddings restricted to the base-000
                  physical record (6 rolls = 6 headings), queries encoded here with their model.
  val-3 fused   : pilot scenes, full 36-heading bank from their embeddings (assemble), fused with the
                  cached vision z-scores over the w grid (w selected on val).
Query features: energy/coherence via their features.extract, envelope via their envelope_cache.extract,
both rolled by the query's channel roll. CPU only; test is NOT touched here.
"""
from __future__ import annotations

import json, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

torch.set_num_threads(16)
from hssd_paths import JU
ROOT = JU / "workspace" / "hssd_root"
SNAP = ROOT / "AcousticContrastive/tools/full_dense_val/ccc4a5b23d16a997"
sys.path.insert(0, str(SNAP))
from acoustic_branch.train import AcousticEncoder                      # noqa: E402  (snapshot version, supports 'all')
from acoustic_branch.features import extract, roll_features           # noqa: E402
from acoustic_branch.envelope_cache import extract as env_extract     # noqa: E402
from acoustic_branch.contracts import recipe                          # noqa: E402
from common import OUT, V1, load_scene, require_query_order, scene_ids             # noqa: E402

from featmask import mask_np

FULL = ROOT / "AcousticContrastive/full_scene_v1"
DV = FULL / "dense_val_best_last_v1"
W = np.round(np.arange(0, 1.0001, 0.05), 2)
PILOT = {"102344457", "105515448_173104512", "108736737_177263406"}


def load_model():
    cfg = json.loads((FULL / "config.json").read_text())
    m = AcousticEncoder(**cfg["model"]).eval()
    st = torch.load(FULL / "runs/energy_coherence_envelope_seed42/best.pt", map_location="cpu", weights_only=False)
    m.load_state_dict(st["model"]); print("colleague model: features", cfg["model"]["features"], "epoch", st.get("epoch"), flush=True)
    return m


def query_feats(path, roll):
    raw = np.load(path); e, c = extract(raw); n = env_extract(raw)
    e, c = roll_features(e, c, roll); n = np.roll(n, int(roll), axis=0)
    return e.astype(np.float32), c.astype(np.float32), n.astype(np.float32)


@torch.no_grad()
def encode(model, feats, bs=256):
    out = []
    for k in range(0, len(feats), bs):
        E = torch.tensor(np.stack([f[0] for f in feats[k:k + bs]])); C = torch.tensor(np.stack([f[1] for f in feats[k:k + bs]]))
        N = torch.tensor(np.stack([f[2] for f in feats[k:k + bs]]))
        features = mask_np(E.numpy(), C.numpy(), N.numpy(), getattr(model, "feature_mask", "none"))
        out.append(model(*(torch.from_numpy(array) for array in features)).numpy())
    return np.concatenate(out)


def bank_shards(scene):
    folder = DV / "embeddings" / scene
    return [(int(p.name) * 256, np.load(p / "best.npy")) for p in sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: int(p.name))]


def assemble(shards, cells):
    cand = np.empty((cells, 36, 128), np.float32)
    covered = np.zeros(cells * 6, dtype=bool)
    for first, values in shards:
        last = first + len(values)
        if first < 0 or last > len(covered) or covered[first:last].any() or values.shape[1:] != (6, 128):
            raise ValueError(f"Invalid or overlapping bank shard at row {first}")
        covered[first:last] = True
        for yaw in range(36):
            base, roll = recipe(yaw * 10); raw = np.arange(first, first + len(values)); sel = raw % 6 == base // 10
            cand[raw[sel] // 6, yaw] = values[sel, roll % 6]
    if not covered.all():
        raise ValueError("Missing physical bank rows")
    return cand


def main():
    model = load_model(); res = {"lite19": {}, "fused3": {}}
    sched_dir = ROOT / "RIR/manifests/dense_banks_v1/schedules/val"
    lite_rows = {}
    val_scenes = scene_ids("val")
    for s in val_scenes:
        sp = sched_dir / f"{s}.json"
        if not sp.exists():
            sp = V1 / "candidate_schedules" / "val" / f"{s}.json"
        pos = json.loads(sp.read_text())["positions"]; xy = np.array([[p["centre_xyz_m"][0], p["centre_xyz_m"][2]] for p in pos])
        shards = bank_shards(s); n_rec = sum(len(v) for _, v in shards)
        assert n_rec == 6 * len(pos), (s, n_rec, len(pos))
        full = np.concatenate([v for _, v in shards])                       # (6*cells, 6 rolls, 128)
        lite_bank = full[0::6]                                              # base 000 record per cell -> (cells, 6, 128)
        q = json.loads((ROOT / f"RIR/manifests/positive_pairs_v1/schedules/val/{s}.json").read_text())["queries"]
        with ThreadPoolExecutor(16) as ex:
            feats = list(ex.map(lambda x: query_feats(ROOT / x["observed_rir_path"], x["channel_roll"]), q))
        qe = encode(model, feats)
        gt = np.array([[x["centre_xyz_m"][0], x["centre_xyz_m"][2]] for x in q])
        S = np.einsum("chd,nd->nch", lite_bank, qe); best = S.reshape(len(q), -1).argmax(1) // 6
        err = np.linalg.norm(xy[best] - gt, axis=1); lite_rows[s] = err
        res["lite19"][s] = dict(n=len(q), R1=float((err <= 1).mean()), far5=float((err > 5).mean()))
        print("lite", s, round(100 * res["lite19"][s]["R1"], 1), flush=True)
        if s in PILOT:
            d = load_scene(V1 / "score_cache" / "val" / s)
            assert np.allclose(d["xy"], xy, atol=1e-6), "pilot bank cell order mismatch"
            cand = assemble(shards, len(pos))
            # queries in the pilot cache follow the same positive_pairs schedule order
            require_query_order(d["truth"], [x["centre_xyz_m"] for x in q], [x["world_yaw_deg"] for x in q])
            M = []
            for i in range(len(q)):
                gt3 = d["truth"][i]; ok = np.linalg.norm(xy - gt3[:2], axis=1) <= 1.0
                a = np.einsum("cyd,d->cy", cand, qe[i]); za = (a - a.mean()) / max(a.std(), 1e-9); zv = np.asarray(d["scores"][i, 0])
                M.append([bool(ok[int(((1 - w) * zv + w * za).argmax()) // 36]) for w in W])
            res["fused3"][s] = np.array(M)
    macro = float(np.mean([r["R1"] for r in res["lite19"].values()])); pooled = float((np.concatenate(list(lite_rows.values())) <= 1).mean())
    res["lite19_summary"] = dict(scene_macro_R1=macro, pooled_R1=pooled, pilot3_R1=float((np.concatenate([lite_rows[s] for s in PILOT]) <= 1).mean()))
    Mv = np.concatenate([res["fused3"][s] for s in sorted(res["fused3"])]); j = int(np.argmax(Mv.mean(0)))
    res["fused3_summary"] = dict(best_w=float(W[j]), fused=float(Mv[:, j].mean()), fused_w010=float(Mv[:, 2].mean()), acoustic=float(Mv[:, -1].mean()),
                                 per_scene_at_best={s: float(res["fused3"][s][:, j].mean()) for s in res["fused3"]})
    res["fused3"] = {s: None for s in res["fused3"]}
    (OUT / "colleague_encoder_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("lite19_summary", "fused3_summary")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
