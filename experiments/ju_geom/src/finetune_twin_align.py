#!/usr/bin/env python3
"""Cycle 13: fine-tune the colleague encoder on (furnished query, floorplan twin) pairs of 116 train scenes.

Arms (same init = colleague best.pt, same batches, same seed; the ONLY difference is the alignment term):
  control : in-scene softmax contrastive, query -> twins of the batch; positive set = twins within 0.5 m and 15 deg
  twin    : control + lambda * (1 - cos(q_i, twin_i))   (explicit furniture-invariance pull toward the own twin)
Logs loss parts and parameter drift per epoch; saves ep{k}.pt under outputs/hssd_research/colleague_ft/<arm>_s<seed>/.
CPU (encoder is small): ~4 min/epoch at 61k pairs.
"""
from __future__ import annotations

import argparse, json, sys, time
from itertools import cycle, islice

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(24)
from hssd_paths import JU
ROOT = JU / "workspace" / "hssd_root"
SNAP = ROOT / "AcousticContrastive/tools/full_dense_val/ccc4a5b23d16a997"
sys.path.insert(0, str(SNAP))
from common import OUT, require_scenes, scene_ids
from colleague_encoder_eval import load_model
from featmask import mask_t, MASKS

FEAT = OUT / "twin_pairs_feat" / "train_all"


def load_scenes(*, observed_only=False):
    sc = {}
    files = sorted(FEAT.glob("*.npz"))
    require_scenes("train", (f.stem for f in files))
    if observed_only and ({f.stem for f in files} != set(scene_ids("train")) or len(files) != 116):
        raise ValueError("Furnished pairs require the complete fixed 116-scene training split")
    for f in files:
        with np.load(f) as d:
            keys = ("E_o", "C_o", "N_o", "xyz", "yaw") if observed_only else d.files
            features = {k: torch.from_numpy(d[k]) for k in keys}
        sc[f.stem] = {k: v.half() if v.dtype == torch.float32 and k[0] in "ECN" else v
                      for k, v in features.items()}
    return sc


def posset_loss(q, t, xyz, yaw, tau, *, exclude_self=False):
    q = F.normalize(q, dim=-1); t = F.normalize(t, dim=-1); logits = q @ t.T / tau
    d = torch.cdist(xyz, xyz); dy = (yaw[:, None] - yaw[None, :] + 180) % 360 - 180
    pos = (d < 0.5) & (dy.abs() < 15)
    if exclude_self:
        diagonal = torch.eye(len(q), dtype=torch.bool, device=q.device)
        pos = (d <= 0.5) & (dy.abs() <= 15) & ~diagonal
        valid = pos.any(dim=1)
        if not valid.any():
            return None
        logits = logits.masked_fill(diagonal, -1e9)[valid]
        pos = pos[valid]
    return -(torch.logsumexp(logits.masked_fill(~pos, -1e9), 1) - torch.logsumexp(logits, 1)).mean()


def furnished_neighbors(xyz, yaw):
    position = np.asarray(xyz)[:, [0, 2]]
    yaw = np.asarray(yaw)
    delta = position[:, None] - position
    near = np.square(delta).sum(axis=2) <= .25
    near &= np.abs((yaw[:, None] - yaw + 180) % 360 - 180) <= 15
    np.fill_diagonal(near, False)
    return [np.flatnonzero(row) for row in near]


def furnished_batches(order, neighbors, batch_size, rng):
    half = batch_size // 2
    for start in range(0, len(order), half):
        anchors = order[start:start + half]
        partners = [rng.choice(neighbors[i]) for i in anchors if len(neighbors[i])]
        if partners:
            yield torch.from_numpy(np.unique(np.concatenate((anchors, partners))))


def epoch_batches(scenes, names, neighbors, batch_size, rng, mode, shuffle):
    furnished, twins = [], []
    for scene in rng.permutation(names):
        n = len(scenes[scene]["E_o"])
        order = rng.permutation(n)
        if mode != "twin_pairs":
            for batch in furnished_batches(order, neighbors[scene], batch_size, rng):
                item = (scene, batch, None)
                if mode == "furnished_pairs":
                    yield item
                else:
                    furnished.append(item)
        if mode == "furnished_pairs":
            continue
        targets = rng.permutation(n) if shuffle else order
        for start in range(0, n, batch_size):
            batch = torch.from_numpy(order[start:start + batch_size])
            if len(batch) < 16:
                continue
            target = torch.from_numpy(targets[start:start + batch_size]) if shuffle else batch
            item = (scene, batch, target)
            if mode == "twin_pairs":
                yield item
            else:
                twins.append(item)
    if mode == "combined":
        if not furnished or not twins:
            raise RuntimeError("Combined training requires distinct furnished positives and a twin batch")
        for pair in islice(zip(cycle(furnished), cycle(twins)), max(len(furnished), len(twins))):
            yield from pair


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["control", "twin"], required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=4); p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--lam", type=float, default=1.0); p.add_argument("--bs", type=int, default=256); p.add_argument("--device", default="cpu"); p.add_argument("--init", choices=["colleague", "scratch"], default="colleague"); p.add_argument("--towers", choices=["shared", "query_only", "two"], default="shared"); p.add_argument("--shuffle", action="store_true", help="Destroy within-scene correspondence for both losses as a negative control."); p.add_argument("--mask", choices=MASKS, default="none"); p.add_argument("--aug", choices=["none", "delta"], default="none"); p.add_argument("--aug-p", type=float, default=0.5)
    p.add_argument("--run-suffix", default="", help="Append a suffix to keep a new run separate from earlier checkpoints.")
    p.add_argument("--mode", choices=("twin_pairs", "furnished_pairs", "combined"), default="twin_pairs")
    a = p.parse_args(); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    observed_only = a.mode == "furnished_pairs"
    if observed_only and (a.arm != "control" or a.towers != "shared" or a.init != "colleague" or a.shuffle or a.aug != "none"):
        p.error("furnished_pairs uses colleague initialization, a shared tower, and the contrastive loss only")
    combined = a.mode == "combined"
    if combined and (a.arm != "twin" or a.towers != "shared" or a.init != "colleague" or a.shuffle or a.aug != "none" or a.bs < 16):
        p.error("combined uses colleague initialization, a shared tower, unshuffled twin alignment, and batch size >=16")
    if observed_only and a.bs < 2:
        p.error("furnished_pairs requires room for two distinct renders")
    arm_name = a.mode if a.mode != "twin_pairs" else a.arm
    out = OUT / "colleague_ft" / f"{arm_name}{'_scratch' if a.init == 'scratch' else ''}{'' if a.towers == 'shared' else '_' + a.towers}{'_shuf' if a.shuffle else ''}{'' if a.mask == 'none' else '_' + a.mask}{'' if a.aug == 'none' else '_aug' + a.aug}_s{a.seed}{a.run_suffix}"
    if a.mode != "twin_pairs" and (out / "ep6.pt").exists():
        p.error(f"Furnished run already completed: {out}")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device); model = load_model()
    if a.init == "scratch":
        for mod in model.modules():
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
    model = model.train().to(dev); p0 = torch.cat([q.detach().flatten() for q in model.parameters()]).clone()
    import copy
    bank = model if a.towers == "shared" else copy.deepcopy(model)          # bank tower: shared / frozen copy / trainable copy
    if a.towers == "query_only":
        bank.eval()
        for q in bank.parameters(): q.requires_grad_(False)
    params = list(model.parameters()) + (list(bank.parameters()) if a.towers == "two" else [])
    opt = torch.optim.Adam(params, lr=a.lr); sc = load_scenes(observed_only=observed_only); names = sorted(sc)
    if combined and (len(names) != 116 or set(names) != set(scene_ids("train"))):
        raise ValueError("Combined training requires the complete fixed 116-scene training split")
    print("scenes", len(sc), "pairs", sum(len(v["E_o"]) for v in sc.values()), flush=True); hist = []
    neighbors = {name: furnished_neighbors(v["xyz"], v["yaw"]) for name, v in sc.items()} if a.mode != "twin_pairs" else {}
    if neighbors:
        print("eligible furnished anchors", sum(bool(len(p)) for rows in neighbors.values() for p in rows), flush=True)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        total = {"furnished": 0.0, "twin": 0.0, "align": 0.0, "n_furnished": 0, "n_twin": 0}
        for scene, b, tb in epoch_batches(sc, names, neighbors, a.bs, rng, a.mode, a.shuffle):
            v = sc[scene]
            q = model(*mask_t(v["E_o"][b].float().to(dev), v["C_o"][b].float().to(dev), v["N_o"][b].float().to(dev), a.mask))
            xyz = v["xyz"][b][:, [0, 2]].float().to(dev); yaw = v["yaw"][b].float().to(dev)
            if tb is None:
                con = posset_loss(q, q, xyz, yaw, a.tau, exclude_self=True)
                if con is None:
                    continue
                opt.zero_grad(); con.backward(); opt.step()
                total["furnished"] += float(con.detach()) * len(b); total["n_furnished"] += len(b)
                continue
            Et, Ct, Nt = v["E_t"][tb].float().to(dev), v["C_t"][tb].float().to(dev), v["N_t"][tb].float().to(dev)
            if a.aug == "delta":        # furniture-delta transfer: add another in-scene pair's (observed - twin) perturbation to the twin (bank-domain) features
                j = torch.randperm(len(tb)); sel = (torch.rand(len(tb), device=dev) < a.aug_p).float()
                dE = v["E_o"][tb][j].float().to(dev) - v["E_t"][tb][j].float().to(dev); dC = v["C_o"][tb][j].float().to(dev) - v["C_t"][tb][j].float().to(dev); dN = v["N_o"][tb][j].float().to(dev) - v["N_t"][tb][j].float().to(dev)
                Et = Et + sel.view(-1, 1, 1, 1) * dE; Ct = Ct + sel.view(-1, 1, 1, 1, 1) * dC; Nt = Nt + sel.view(-1, 1, 1) * dN
            t = bank(*mask_t(Et, Ct, Nt, a.mask))
            con = posset_loss(q, t, xyz, yaw, a.tau); align = (1 - F.cosine_similarity(q, t)).mean()
            loss = con + (a.lam * align if a.arm == "twin" else 0.0)
            opt.zero_grad(); loss.backward(); opt.step()
            total["twin"] += float(con.detach()) * len(b); total["align"] += float(align.detach()) * len(b); total["n_twin"] += len(b)
        drift = float((torch.cat([q.detach().flatten() for q in model.parameters()]) - p0).norm())
        nf, nt = total["n_furnished"], total["n_twin"]
        if not (nf or nt) or (combined and not (nf and nt)):
            raise RuntimeError("No usable batches for one or more training losses")
        rec = dict(epoch=ep, con=(total["furnished"] + total["twin"]) / (nf + nt),
                   align_cos_gap=total["align"] / nt if nt else None, param_drift=drift, seconds=time.time() - t0)
        if combined:
            rec.update(furnished_con=total["furnished"] / nf, twin_con=total["twin"] / nt,
                       furnished_rows=nf, twin_rows=nt)
        hist.append(rec)
        torch.save({"mask": a.mask, "model": {k: v.cpu() for k, v in model.state_dict().items()}, "bank": None if a.towers == "shared" else {k: v.cpu() for k, v in bank.state_dict().items()}, "epoch": ep, "arm": a.arm, "args": vars(a)}, out / f"ep{ep}.pt")
        (out / "history.json").write_text(json.dumps(hist, indent=1)); print(a.arm, json.dumps(rec), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
