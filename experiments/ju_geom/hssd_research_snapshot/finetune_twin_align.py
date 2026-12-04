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

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(24)
from hssd_paths import JU
ROOT = JU / "workspace" / "hssd_root"
SNAP = ROOT / "AcousticContrastive/tools/full_dense_val/ccc4a5b23d16a997"
sys.path.insert(0, str(SNAP))
from common import OUT, require_scenes
from colleague_encoder_eval import load_model
from featmask import mask_t, MASKS

FEAT = OUT / "twin_pairs_feat" / "train_all"


def load_scenes():
    sc = {}
    files = sorted(FEAT.glob("*.npz"))
    require_scenes("train", (f.stem for f in files))
    for f in files:
        with np.load(f) as d:
            features = {k: torch.from_numpy(d[k]) for k in d.files}
        sc[f.stem] = {k: v.half() if v.dtype == torch.float32 and k[0] in "ECN" else v
                      for k, v in features.items()}
    return sc


def posset_loss(q, t, xyz, yaw, tau):
    q = F.normalize(q, dim=-1); t = F.normalize(t, dim=-1); logits = q @ t.T / tau
    d = torch.cdist(xyz, xyz); dy = (yaw[:, None] - yaw[None, :] + 180) % 360 - 180
    pos = (d < 0.5) & (dy.abs() < 15)
    return -(torch.logsumexp(logits.masked_fill(~pos, -1e9), 1) - torch.logsumexp(logits, 1)).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["control", "twin"], required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=4); p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--lam", type=float, default=1.0); p.add_argument("--bs", type=int, default=256); p.add_argument("--device", default="cpu"); p.add_argument("--init", choices=["colleague", "scratch"], default="colleague"); p.add_argument("--towers", choices=["shared", "query_only", "two"], default="shared"); p.add_argument("--shuffle", action="store_true", help="Destroy within-scene correspondence for both losses as a negative control."); p.add_argument("--mask", choices=MASKS, default="none"); p.add_argument("--aug", choices=["none", "delta"], default="none"); p.add_argument("--aug-p", type=float, default=0.5)
    p.add_argument("--run-suffix", default="", help="Append a suffix to keep a new run separate from earlier checkpoints.")
    a = p.parse_args(); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    out = OUT / "colleague_ft" / f"{a.arm}{'_scratch' if a.init == 'scratch' else ''}{'' if a.towers == 'shared' else '_' + a.towers}{'_shuf' if a.shuffle else ''}{'' if a.mask == 'none' else '_' + a.mask}{'' if a.aug == 'none' else '_aug' + a.aug}_s{a.seed}{a.run_suffix}"; out.mkdir(parents=True, exist_ok=True)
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
    opt = torch.optim.Adam(params, lr=a.lr); sc = load_scenes(); names = sorted(sc)
    print("scenes", len(sc), "pairs", sum(len(v["E_o"]) for v in sc.values()), flush=True); hist = []
    for ep in range(1, a.epochs + 1):
        t0 = time.time(); tot = {"con": 0.0, "align": 0.0, "n": 0}
        for s in rng.permutation(names):
            v = sc[s]; n = len(v["E_o"]); perm = rng.permutation(n); tperm = rng.permutation(n) if a.shuffle else None
            for k in range(0, n, a.bs):
                b = torch.tensor(perm[k:k + a.bs])
                if len(b) < 16:
                    continue
                q = model(*mask_t(v["E_o"][b].float().to(dev), v["C_o"][b].float().to(dev), v["N_o"][b].float().to(dev), a.mask)); tb = torch.tensor(tperm[k:k + a.bs]) if a.shuffle else b
                Et, Ct, Nt = v["E_t"][tb].float().to(dev), v["C_t"][tb].float().to(dev), v["N_t"][tb].float().to(dev)
                if a.aug == "delta":        # furniture-delta transfer: add another in-scene pair's (observed - twin) perturbation to the twin (bank-domain) features
                    j = torch.randperm(len(tb)); sel = (torch.rand(len(tb), device=dev) < a.aug_p).float()
                    dE = v["E_o"][tb][j].float().to(dev) - v["E_t"][tb][j].float().to(dev); dC = v["C_o"][tb][j].float().to(dev) - v["C_t"][tb][j].float().to(dev); dN = v["N_o"][tb][j].float().to(dev) - v["N_t"][tb][j].float().to(dev)
                    Et = Et + sel.view(-1, 1, 1, 1) * dE; Ct = Ct + sel.view(-1, 1, 1, 1, 1) * dC; Nt = Nt + sel.view(-1, 1, 1) * dN
                t = bank(*mask_t(Et, Ct, Nt, a.mask))
                xyz = v["xyz"][b][:, [0, 2]].float().to(dev); yaw = v["yaw"][b].float().to(dev)
                con = posset_loss(q, t, xyz, yaw, a.tau); align = (1 - F.cosine_similarity(q, t)).mean()
                loss = con + (a.lam * align if a.arm == "twin" else 0.0)
                opt.zero_grad(); loss.backward(); opt.step()
                tot["con"] += float(con) * len(b); tot["align"] += float(align) * len(b); tot["n"] += len(b)
        drift = float((torch.cat([q.detach().flatten() for q in model.parameters()]) - p0).norm())
        rec = dict(epoch=ep, con=tot["con"] / tot["n"], align_cos_gap=tot["align"] / tot["n"], param_drift=drift, seconds=time.time() - t0); hist.append(rec)
        torch.save({"mask": a.mask, "model": {k: v.cpu() for k, v in model.state_dict().items()}, "bank": None if a.towers == "shared" else {k: v.cpu() for k, v in bank.state_dict().items()}, "epoch": ep, "arm": a.arm, "args": vars(a)}, out / f"ep{ep}.pt")
        (out / "history.json").write_text(json.dumps(hist, indent=1)); print(a.arm, json.dumps(rec), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
