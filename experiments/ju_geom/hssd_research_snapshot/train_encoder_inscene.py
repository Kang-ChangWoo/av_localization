#!/usr/bin/env python3
"""Cycle 6 (H4): fine-tune the acoustic encoder with in-scene many-negative softmax vs the
original 8-way recipe, same data / init / tau / schedule. CPU.

Data: the acoustic training cache (12 train scenes): every query has its furnished Observed
features and 8 FP candidates (positive + 7 mined negatives). 'inscene' arm: the bank for a
batch is the union of ALL FP refs of that scene (positive included; up to --bank entries
sampled per step, positives always kept); entries within 0.5 m and 30 deg of a query other
than its own positive are ignored. '8way' arm: the query's own 8 candidates (original loss).
Selection: val acoustic-only R@1m on the 3 dense val banks every 2 epochs (frozen bank
re-encoded with the current weights). Reports acoustic-only, fused at w=0.10 and far-confusion.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

torch.set_num_threads(16)
JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
import acoustic_branch.data as data_mod
from gap01_hssd import safe_path
data_mod.safe_path = safe_path
import acoustic_branch.pilot_evaluate as pe
pe.safe_path = safe_path
from acoustic_branch.data import read, load_manifest
from acoustic_branch.features import roll_features
from acoustic_branch.train import AcousticEncoder
from acoustic_branch.evaluation import standardized
from common import OUT, ROOT, V1, load_scene
from twin_pairs import shard_lut, ACFG

dev = torch.device("cpu")


def feat(lut, ref):
    e, c, j = lut[ref["path"]]
    return roll_features(np.asarray(e[j], np.float32), np.asarray(c[j], np.float32), ref["roll"])


def build_scene_banks(records, lut):
    """per scene: unique FP refs (path, roll) -> features, xyz, yaw; and per query its positive index."""
    banks = {}
    for q in records:
        s = q["scene_id"]; b = banks.setdefault(s, dict(key={}, E=[], C=[], xyz=[], yaw=[], queries=[]))
        for r in q["candidates"]:
            k = (r["path"], r["roll"])
            if k not in b["key"]:
                en, co = feat(lut, r); b["key"][k] = len(b["E"]); b["E"].append(en); b["C"].append(co)
                b["xyz"].append(r["xyz"]); b["yaw"].append(r["yaw"])
        oe, oc = feat(lut, q["observed"])
        b["queries"].append(dict(E=oe, C=oc, pos=b["key"][(q["candidates"][0]["path"], q["candidates"][0]["roll"])],
                                 cand=[b["key"][(r["path"], r["roll"])] for r in q["candidates"]],
                                 xyz=np.array(q["observed"]["xyz"]), yaw=float(q["observed"]["yaw"])))
    for s, b in banks.items():
        for k in ("E", "C"):
            b[k] = torch.tensor(np.stack(b[k]))
        b["xyz"] = np.array(b["xyz"]); b["yaw"] = np.array(b["yaw"])
        print("bank", s, "FP refs", len(b["E"]), "queries", len(b["queries"]), flush=True)
    return banks


@torch.no_grad()
def val_eval(model, index, ready):
    model.eval(); e_all, ok10, ac_ok = [], [], []
    device = next(model.parameters()).device
    for entry in index["scenes"]:
        if entry["split"] != "val":
            continue
        s = entry["scene_id"]; cand, obs, queries = pe.embeddings(ROOT, entry, ready, model, device, 256)
        d = load_scene(V1 / "score_cache" / "val" / s); xy = d["xy"]
        for i in range(len(obs)):
            gt = d["truth"][i]; dist = np.linalg.norm(xy - gt[:2], axis=1)
            za = standardized(np.einsum("cyd,d->cy", cand, obs[i])); zv = np.asarray(d["scores"][i, 0])
            e_all.append(dist[int(za.argmax()) // 36]); ac_ok.append(e_all[-1] <= 1.0)
            ok10.append(dist[int((0.9 * zv + 0.1 * za).argmax()) // 36] <= 1.0)
    e_all = np.array(e_all)
    return dict(acoustic_R1=float(np.mean(ac_ok)), fused_w010_R1=float(np.mean(ok10)), far_gt5m=float((e_all > 5).mean()), n=int(len(e_all)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["inscene", "8way"], required=True)
    p.add_argument("--epochs", type=int, default=10); p.add_argument("--batch", type=int, default=32)
    p.add_argument("--bank", type=int, default=512); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--tau", type=float, default=0.07); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    cfg = read(V1 / "config.json"); acfg = read(ACFG); index = read(V1 / "bank_index.json"); ready = read(V1 / "ready.json")
    st = torch.load(ROOT / cfg["acoustic_checkpoint"], map_location="cpu", weights_only=False)
    model = AcousticEncoder(**cfg["acoustic_model"]); model.load_state_dict(st["model"])
    records, _ = load_manifest(ROOT, "train", acfg); lut = shard_lut("train")
    banks = build_scene_banks(records, lut)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    base = val_eval(model, index, ready); print("init val", base, flush=True)
    best = (base["acoustic_R1"], 0, base); hist = [dict(epoch=0, **base)]
    out_dir = OUT / "encoder_runs" / f"{a.arm}_s{a.seed}"; out_dir.mkdir(parents=True, exist_ok=True)
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = n = 0
        order = [(s, i) for s, b in banks.items() for i in range(len(b["queries"]))]; rng.shuffle(order)
        by_scene = {}
        for s, i in order:
            by_scene.setdefault(s, []).append(i)
        steps = []
        for s, ids in by_scene.items():
            for k in range(0, len(ids), a.batch):
                steps.append((s, ids[k:k + a.batch]))
        rng.shuffle(steps)
        for s, ids in steps:
            b = banks[s]; qs = [b["queries"][i] for i in ids]
            oq = model(torch.stack([torch.tensor(q["E"]) for q in qs]), torch.stack([torch.tensor(q["C"]) for q in qs]))
            if a.arm == "8way":
                cand_idx = torch.tensor([q["cand"] for q in qs])                               # (B,8), positive at 0
                flat = cand_idx.flatten(); ce = model(b["E"][flat], b["C"][flat]).reshape(len(qs), 8, -1)
                logits = torch.einsum("bd,bkd->bk", oq, ce) / a.tau; target = torch.zeros(len(qs), dtype=torch.long)
            else:
                pos = np.array([q["pos"] for q in qs]); pool = np.setdiff1d(np.arange(len(b["E"])), pos)
                take = rng.choice(pool, min(a.bank - len(pos), len(pool)), replace=False)
                sel = np.concatenate([pos, take]); ce = model(b["E"][sel], b["C"][sel])
                logits = oq @ ce.T / a.tau
                # ignore bank entries that are near-duplicates of a query's own pose (other than its positive)
                dxy = np.linalg.norm(np.stack([q["xyz"] for q in qs])[:, None, [0, 2]] - b["xyz"][sel][None][:, :, [0, 2]], axis=2)
                dyaw = np.abs((np.array([q["yaw"] for q in qs])[:, None] - b["yaw"][sel][None] + 180) % 360 - 180)
                ign = torch.tensor((dxy < 0.5) & (dyaw < 30)); ign[torch.arange(len(qs)), torch.arange(len(qs))] = False
                logits = logits.masked_fill(ign, -1e4); target = torch.arange(len(qs))
            loss = Fn.cross_entropy(logits, target)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss.detach()) * len(qs); n += len(qs)
        row = dict(epoch=ep, loss=tot / n, seconds=time.time() - t0)
        if ep % 2 == 0 or ep == a.epochs:
            row.update(val_eval(model, index, ready))
            if row["acoustic_R1"] > best[0]:
                best = (row["acoustic_R1"], ep, row); torch.save(dict(model=model.state_dict(), epoch=ep, arm=a.arm), out_dir / "best.pt")
        hist.append(row); print(a.arm, row, flush=True)
        (out_dir / "history.json").write_text(json.dumps(dict(arm=a.arm, seed=a.seed, init=base, best_epoch=best[1], best=best[2], history=hist), indent=2))
    torch.save(dict(model=model.state_dict(), epoch=a.epochs, arm=a.arm), out_dir / "last.pt")
    print("DONE", a.arm, "best", best[1], best[2], flush=True)


if __name__ == "__main__":
    main()
