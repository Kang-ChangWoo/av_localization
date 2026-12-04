#!/usr/bin/env python3
"""Cycle 7 (H5): does scaling the in-scene many-negative fine-tune from 12 to all 116 train
scenes raise acoustic-only localisation further? Same architecture, init, tau, loss as cycle 6;
data from outputs/hssd_research/dense_feat/train/<scene>/{Observed,FP} shards (corrected FP
positives + mined negatives, capped per scene). Positive of a query = the FP array named by the
positive_pairs_v1 schedule (same pose and heading). Selection: the 3 pilot val scenes, full
protocol (as cycle 6); the 19-scene lite protocol is the judge afterwards (lite_eval.py).
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

torch.set_num_threads(24)
JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
import acoustic_branch.data as data_mod
from gap01_hssd import safe_path
data_mod.safe_path = safe_path
import acoustic_branch.pilot_evaluate as pe
pe.safe_path = safe_path
from acoustic_branch.data import read
from acoustic_branch.features import roll_features
from acoustic_branch.train import AcousticEncoder
from common import OUT, ROOT, V1
from train_encoder_inscene import val_eval

FEAT = OUT / "dense_feat" / "train"
EXTRA_FP = None      # second FP folder (dense p2000000+ banks) merged in as additional in-scene negatives
EXTRA_CAP = 2000


def load_role(scene, role, root=None):
    root = root or FEAT
    E, C, xyz, yaw, path = [], [], [], [], []
    for f in sorted((root / scene / role).glob("shard_*.npz")):
        z = np.load(f, allow_pickle=True); v = z["valid"]
        E.append(z["energy"][v]); C.append(z["coherence"][v]); xyz.append(z["xyz"][v]); yaw.append(z["base_yaw"][v]); path += list(z["path"][v])
    if not E:
        return None
    return dict(E=np.concatenate(E), C=np.concatenate(C), xyz=np.concatenate(xyz), yaw=np.concatenate(yaw), path=path)


def build(scenes, min_bank=40):
    banks = {}
    for s in scenes:
        if not (FEAT / s / "FP" / "index.json").exists() or not (FEAT / s / "Observed" / "index.json").exists():
            continue
        fp, ob = load_role(s, "FP"), load_role(s, "Observed")
        if fp is None or ob is None or len(fp["E"]) < min_bank:
            continue
        if EXTRA_FP is not None and (EXTRA_FP / s / "FP" / "index.json").exists():
            ex = load_role(s, "FP", EXTRA_FP)
            if ex is not None:
                have = set(fp["path"]); keep = np.array([p not in have for p in ex["path"]])
                if keep.sum() > EXTRA_CAP:
                    pick = np.zeros(len(keep), bool); pick[np.random.default_rng(0).choice(np.nonzero(keep)[0], EXTRA_CAP, replace=False)] = True; keep = pick
                for k in ("E", "C", "xyz", "yaw"):
                    fp[k] = np.concatenate([fp[k], ex[k][keep]])
                fp["path"] = fp["path"] + [p for p, kk in zip(ex["path"], keep) if kk]
        sched = json.loads((ROOT / f"RIR/manifests/positive_pairs_v1/schedules/train/{s}.json").read_text())["queries"]
        fidx = {p: i for i, p in enumerate(fp["path"])}; oidx = {p: i for i, p in enumerate(ob["path"])}
        Q = []
        for q in sched:
            if q["fp_rir_path"] in fidx and q["observed_rir_path"] in oidx:
                i = oidx[q["observed_rir_path"]]
                e, c = roll_features(ob["E"][i].astype(np.float32), ob["C"][i].astype(np.float32), q["channel_roll"])
                # the positive must be expressed in the same rolled frame: roll its features too
                j = fidx[q["fp_rir_path"]]
                Q.append(dict(E=e, C=c, pos=j, roll=q["channel_roll"], xyz=np.array(q["centre_xyz_m"]), yaw=q["world_yaw_deg"]))
        if len(Q) < 8:
            continue
        banks[s] = dict(E=torch.tensor(fp["E"]), C=torch.tensor(fp["C"]), xyz=fp["xyz"], yaw=fp["yaw"], queries=Q)   # float16 in RAM
    print("scenes", len(banks), "bank arrays", sum(len(b["E"]) for b in banks.values()), "queries", sum(len(b["queries"]) for b in banks.values()), flush=True)
    return banks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=6); p.add_argument("--batch", type=int, default=32); p.add_argument("--bank", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--tau", type=float, default=0.07); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scenes", nargs="*", default=None); p.add_argument("--tag", default="scaled")
    p.add_argument("--device", default="cpu")
    p.add_argument("--extra-fp-dir", default=None, help="e.g. dense_feat_full: merge dense p2000000+ bank arrays as extra negatives")
    p.add_argument("--extra-cap", type=int, default=2000)
    p.add_argument("--negatives", type=int, default=None,
                   help="control: per-query random in-scene negatives (e.g. 7 -> 8-way) instead of the shared many-negative bank")
    a = p.parse_args()
    device = torch.device(a.device)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    global EXTRA_FP, EXTRA_CAP
    if a.extra_fp_dir:
        EXTRA_FP = OUT / a.extra_fp_dir / "train"; EXTRA_CAP = a.extra_cap
    cfg = read(V1 / "config.json"); index = read(V1 / "bank_index.json"); ready = read(V1 / "ready.json")
    st = torch.load(ROOT / cfg["acoustic_checkpoint"], map_location="cpu", weights_only=False)
    model = AcousticEncoder(**cfg["acoustic_model"]); model.load_state_dict(st["model"]); model.to(device)
    scenes = a.scenes or json.loads((ROOT / "manifests/scene_splits_v1.json").read_text())["train"]
    banks = build(scenes)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    out_dir = OUT / "encoder_runs" / f"{a.tag}_s{a.seed}"; out_dir.mkdir(parents=True, exist_ok=True)
    base = val_eval(model, index, ready); print("init val", base, flush=True); best = (base["acoustic_R1"], 0, base); hist = [dict(epoch=0, **base)]
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = n = 0
        steps = [(s, ids) for s, b in banks.items() for ids in np.array_split(rng.permutation(len(b["queries"])), max(1, len(b["queries"]) // a.batch))]
        rng.shuffle(steps)
        for s, ids in steps:
            b = banks[s]; qs = [b["queries"][i] for i in ids]
            query_energy = torch.as_tensor(np.stack([q["E"] for q in qs]), device=device)
            query_coherence = torch.as_tensor(np.stack([q["C"] for q in qs]), device=device)
            oq = model(query_energy, query_coherence)
            pos = np.array([q["pos"] for q in qs]); pool = np.setdiff1d(np.arange(len(b["E"])), pos)
            if a.negatives is not None:
                # few-negative control: K random in-scene negatives per query, scored only against its own set
                take = rng.choice(pool, min(a.negatives * len(qs), len(pool)), replace=False) if len(pool) else np.array([], int)
            else:
                take = rng.choice(pool, min(a.bank - len(pos), len(pool)), replace=False) if len(pool) else np.array([], int)
            sel = np.concatenate([pos, take]).astype(int)
            # bank features are in the base frame; roll each by the query's roll so positive and query share a frame
            Eb = b["E"][sel].to(device=device, dtype=torch.float32)
            Cb = b["C"][sel].to(device=device, dtype=torch.float32)
            rolls = np.array([q["roll"] for q in qs])
            logits = []
            for r in np.unique(rolls):
                ce = model(torch.roll(Eb, int(r), dims=1), torch.roll(Cb, int(r), dims=2))
                rows = torch.as_tensor(rolls == r, device=device)
                logits.append((rows, oq[rows] @ ce.T / a.tau))
            L = oq.new_zeros((len(qs), len(sel))); tgt = torch.arange(len(qs), device=device)
            for rows, lg in logits:
                L[rows] = lg
            dxy = np.linalg.norm(np.stack([q["xyz"] for q in qs])[:, None, [0, 2]] - b["xyz"][sel][None][:, :, [0, 2]], axis=2)
            ign = torch.as_tensor(dxy < 0.5, device=device); ign[tgt, tgt] = False
            if a.negatives is not None:
                # each query sees only its own positive + its own K negatives (others masked), like the 8-way recipe
                own = torch.ones(len(qs), len(sel), dtype=torch.bool, device=device); own[tgt, tgt] = False
                for i in range(len(qs)):
                    own[i, len(pos) + i * a.negatives: len(pos) + (i + 1) * a.negatives] = False
                ign = ign | own
            loss = Fn.cross_entropy(L.masked_fill(ign, -1e4), tgt)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss.detach()) * len(qs); n += len(qs)
        row = dict(epoch=ep, loss=tot / n, seconds=time.time() - t0); row.update(val_eval(model, index, ready))
        if row["acoustic_R1"] > best[0]:
            best = (row["acoustic_R1"], ep, row); torch.save(dict(model=model.state_dict(), epoch=ep), out_dir / "best.pt")
        torch.save(dict(model=model.state_dict(), epoch=ep), out_dir / "last.pt"); hist.append(row); print(a.tag, row, flush=True)
        (out_dir / "history.json").write_text(json.dumps(dict(init=base, best_epoch=best[1], best=best[2], history=hist, scenes=len(banks)), indent=2))
    print("DONE", a.tag, best[1], best[2], flush=True)


if __name__ == "__main__":
    main()
