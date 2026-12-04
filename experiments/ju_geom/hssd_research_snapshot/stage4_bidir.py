#!/usr/bin/env python3
"""Bidirectional modality-friendly adapters + spatially adaptive fusion (HSSD, frozen trunks).

Frozen: UnLoc vision output (11 rays r_k, confidence beta_k), the acoustic encoder trunk
(conv energy/coherence branches + projection), the floorplan DESDF and candidate
embeddings. Everything learned is a small zero-initialised adapter; before training each
variant is exactly fixed fusion at w0.

Vision -> Acoustic ("V2A"): a probabilistic reflection prior from the visible rays,
   p(t) = sum_k pi_k N(t; 2 r_k / c, sigma_k),  sigma_k from beta_k (probabilistic) or a
   fixed 1-frame width (deterministic), rendered on the encoder's own 95 STFT frames
   (2 ms + 1.333 ms j). Physically aligned conditioning of the query energy feature:
   energy'(f, t) = energy(f, t) * exp(gamma_f * h(p)(t)), with h a zero-init 1-D conv over
   time, so the adapter can boost or suppress frames the visible geometry explains and
   treat the remaining frames (complementary evidence) differently. The frozen trunk then
   re-encodes the query; candidates stay frozen.
Acoustic -> Vision ("A2V"): the frozen query acoustic embedding o conditions the vision
   rays: per-ray weight g_k = 1 + a_k(o, r, beta) and offset d_k(o, r, beta) (clamped to
   +-0.5 m), i.e. an acoustic-conditioned ray prior. Vision-only recall is reported.
Fusion: fixed w0 / query gate / candidate gate / region gate (weight from the candidate's
   own floorplan geometry only: a coarse spatial weighting that cannot see the scores).
Controls: shuffled conditioning input (rays or o permuted within the scene), deterministic
   vs probabilistic prior, parameter-matched adapters fed zeros instead of the other modality,
   unimodal-objective adapters (friendly training without propagation).
Objective: -log P(top pose in the correct 1 m / 30 deg set) at tau (see stage3).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as Fn

import stage3_adapt as S3
from common import OUT, ROOT, V1, metrics, paired_ci
from acoustic_branch.data import read
from acoustic_branch.train import AcousticEncoder

dev = S3.dev
C_MS = 343.0 / 1000.0                                   # m per ms
FRAME_T = torch.tensor(2.0 + np.arange(95) * (64 / 48000 * 1000), dtype=torch.float32, device=dev)  # ms


class Scene(S3.Scene):
    def __init__(self, split, folder, rays_npz):
        super().__init__(split, folder, rays_npz)
        z = np.load(S3.EMB / split / f"{self.name}_obsfeat.npz")
        self.energy = torch.tensor(z["energy"], dtype=torch.float32, device=dev)        # (n,6,19,95)
        self.coh = torch.tensor(z["coherence"], dtype=torch.float32, device=dev)        # (n,2,6,2,19)
        # heading-relative candidate geometry (C,36,4): mean/min range, openness, anisotropy
        R = self.W[:, :, 5]                                                              # (C,36) range at bearing y
        rel = torch.stack([torch.roll(R, -y, 1) for y in range(36)], 1)                  # (C,36 heading,36 rel)
        self.geom = torch.stack([rel.mean(2) / 5, rel.min(2).values / 5, (rel > 5).float().mean(2),
                                 rel.std(2) / rel.mean(2).clamp_min(1e-6)], -1).reshape(-1, 4)
        self.perm = None                                                                 # shuffled-control permutation
        vp = OUT / "emb" / f"visible_rir_{split}.npz"
        if vp.exists():
            z = np.load(vp)
            self.evis = torch.tensor(z[f"{self.name}__evis"], dtype=torch.float32, device=dev)   # (n,128), 0 if none
            self.evalid = torch.tensor(z[f"{self.name}__valid"], dtype=torch.float32, device=dev)


def load_split(split, rays_npz=None):
    rays = np.load(OUT / f"{'true' if S3.RAY_SOURCE[split] == 'true' else 'recovered'}_rays_{split}.npz")
    return [Scene(split, f, rays) for f in S3.scene_dirs(split)]


def frozen_trunk():
    cfg = read(V1 / "config.json")
    st = torch.load(ROOT / cfg["acoustic_checkpoint"], map_location="cpu", weights_only=False)
    m = AcousticEncoder(**cfg["acoustic_model"]).to(dev).eval(); m.load_state_dict(st["model"])
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def reflection_prior(rays, beta, probabilistic=True):
    """(B,11) rays, beta -> (B,95) mixture over arrival frame, max-normalised."""
    t_k = 2 * rays / C_MS                                                    # ms, co-located source/receiver
    if probabilistic:
        sigma_m = (0.3 / beta.clamp_min(0.2)).clamp(0.05, 1.5)               # metres; beta is relative (mean 1)
        sig = 2 * sigma_m / C_MS
    else:
        sig = torch.full_like(t_k, 64 / 48000 * 1000)                        # one frame
    pi = (1.0 / rays.clamp_min(0.3))                                         # 1/r energy decay
    p = (pi[:, :, None] * torch.exp(-0.5 * ((FRAME_T[None, None] - t_k[:, :, None]) / sig[:, :, None]) ** 2)).sum(1)
    return p / p.max(1, keepdim=True).values.clamp_min(1e-9)


class Bidir(S3.Fusion):
    def __init__(self, w0, trunk, v2a=None, a2v=None, gate="fixed", audio_lr=False, vrc=None):
        """v2a: None | 'prob' | 'det' | 'zeros' (parameter-matched, prior replaced by zeros)
           a2v: None | 'audio' | 'zeros' (parameter-matched, o replaced by zeros)
           vrc: visible-RIR conditioning. 'cond'  o' = o + MLP([o, e_vis, valid])  (vision-embedded audio encoding)
                'zeros' same MLP with e_vis := 0 (parameter-matched); 'comp' o' = o - lam (o.e_vis) e_vis (explained
                part removed, 1 scalar); 'score' third evidence lam * z(cos(e_vis, e_c)) (geometry-consistency matching)"""
        super().__init__(w0, audio=audio_lr, vision=False, gate=gate if gate not in ("region", "qrich") else "fixed")
        self.trunk = trunk; self.v2a, self.a2v, self.vrc = v2a, a2v, vrc
        if vrc in ("cond", "zeros"):
            self.vrc_net = S3.mlp(128 + 128 + 1, 128, 64)
        if vrc in ("comp", "score"):
            self.vrc_lam = torch.nn.Parameter(torch.zeros(()))
        if v2a in ("emb", "emb_zeros", "sym"):
            # vision-conditioned audio embedding: o' = o + f(o, visible geometry)
            self.v2a_q = S3.mlp(128 + 22 + S3.CTX, 128, 64)
            if v2a == "sym":
                # candidate side gets the same kind of conditioning from its own floorplan rays
                self.v2a_c = S3.mlp(128 + 11, 128, 64)
        elif v2a is not None:
            self.h = torch.nn.Conv1d(1, 1, 7, padding=3); torch.nn.init.zeros_(self.h.weight); torch.nn.init.zeros_(self.h.bias)
            # gamma must NOT start at zero: gain is zero-init, so with gamma == 0 both gradients vanish
            # (a saddle; the first launch sat there for 15 epochs). gamma = 1 keeps the init exact
            # (gain is 0) while giving h a gradient.
            self.gamma = torch.nn.Parameter(torch.ones(19))
        if a2v is not None:
            self.a2v_net = S3.mlp(11 * 2 + 128 + S3.CTX, 22)
        self.rich = gate == "qrich"
        if self.rich:
            self.qrich = S3.mlp(S3.CTX + 128 + 6, 1, 64)
        self.region = gate == "region"
        if self.region:
            self.rgate = S3.mlp(4 + S3.CTX, 1, 16)

    def query_embedding(self, sc, idx, rays, beta):
        e = sc.energy[idx]
        if self.v2a in ("emb", "emb_zeros", "sym"):
            return sc.obs[idx]                                   # conditioning is applied in scores()
        if self.v2a is not None:
            p = torch.zeros(len(idx), 95, device=dev) if self.v2a == "zeros" else reflection_prior(rays, beta, self.v2a == "prob")
            gain = self.h(p[:, None])[:, 0]                                      # (B,95)
            e = e * torch.exp(self.gamma[None, None, :, None] * gain[:, None, None, :])
        if self.v2a is None and self.pq is None:
            return sc.obs[idx]
        return self.trunk(e, sc.coh[idx])

    def scores(self, sc, idx):
        r, b = sc.rays[idx], sc.beta[idx]
        o0 = sc.obs[idx]
        if self.a2v is not None:
            oc = torch.zeros_like(o0) if self.a2v == "zeros" else (sc.obs[sc.perm[idx]] if sc.perm is not None else o0)
        res0 = (sc.W[None] - r[:, None, None, :]).abs()
        v0 = -(res0 * b[:, None, None, :]).sum(-1).reshape(len(idx), -1)
        a0 = torch.einsum("cyd,bd->bcy", Fn.normalize(sc.cand, dim=-1), Fn.normalize(o0, dim=-1)).reshape(len(idx), -1)
        zv0, za0 = S3.zscore(v0), S3.zscore(a0)
        if S3.EXACT_VISION and self.a2v is None:
            zv0 = torch.tensor(np.asarray(sc.zv_cache[idx.cpu().numpy(), 0]), dtype=torch.float32, device=dev).reshape(len(idx), -1)
        ctx = S3.context(zv0, za0, r, b)
        zv, za = zv0, za0
        r_eff, b_eff = r, b
        if self.a2v is not None:
            out = self.a2v_net(torch.cat([r / 5.0, b, oc, ctx], 1))
            g = (1 + out[:, :11]).clamp_min(0.0); d = 0.5 * torch.tanh(out[:, 11:])
            res = (sc.W[None] - (r + d)[:, None, None, :]).abs()
            zv = S3.zscore(-(res * (b * g)[:, None, None, :]).sum(-1).reshape(len(idx), -1))
            r_eff, b_eff = r + d, b * g                          # intertwined: V2A sees the audio-corrected rays
        if self.v2a is not None or self.pq is not None or self.vrc is not None:
            rq, bq = (sc.rays[sc.perm[idx]], sc.beta[sc.perm[idx]]) if (sc.perm is not None and self.v2a) else (r_eff, b_eff)
            oq = self.query_embedding(sc, idx, rq, bq)
            if self.v2a in ("emb", "emb_zeros", "sym"):
                geo = torch.zeros(len(idx), 22, device=dev) if self.v2a == "emb_zeros" else torch.cat([rq / 5.0, bq], 1)
                oq = oq + self.v2a_q(torch.cat([oq, geo, ctx], 1))
            if self.pq is not None:
                oq = self.pq(oq)
            if self.vrc is not None:
                ev_idx = sc.perm[idx] if sc.perm is not None else idx
                ev = sc.evis[ev_idx] if self.vrc != "zeros" else torch.zeros_like(oq)
                valid = sc.evalid[ev_idx][:, None]
                if self.vrc in ("cond", "zeros"):
                    oq = oq + self.vrc_net(torch.cat([oq, ev, valid], 1))
                elif self.vrc == "comp":
                    oq = oq - self.vrc_lam * (oq * ev).sum(1, keepdim=True) * ev
            ec = self.pc(sc.cand) if self.pc is not None else sc.cand
            if self.v2a == "sym":
                ec = ec + self.v2a_c(torch.cat([ec, sc.W / 5.0], -1))
            ec = Fn.normalize(ec, dim=-1)
            za = S3.zscore(torch.einsum("cyd,bd->bcy", ec, Fn.normalize(oq, dim=-1)).reshape(len(idx), -1))
            if self.vrc == "score":
                svis = torch.einsum("cyd,bd->bcy", ec, Fn.normalize(ev, dim=-1)).reshape(len(idx), -1)
                za = za + self.vrc_lam * S3.zscore(svis) * valid
        self._geom = sc.geom
        if self.rich:
            f = (1 - self.w0) * zv + self.w0 * za
            k = f.argmax(1); Wc = sc.W[k // 36, k % 36]; res = Wc - r
            furn = torch.stack([res.clamp_min(0).mean(1), res.clamp_min(0).max(1).values, (res > 0.5).float().mean(1),
                                res.abs().mean(1), r.mean(1) / 5, b.std(1)], 1)
            self._rich = torch.cat([ctx, sc.obs[idx], furn], 1)
        return zv, za, ctx

    def weight(self, zv, za, ctx):
        if self.rich:
            lw = float(np.log(self.w0 / (1 - self.w0)))
            return torch.sigmoid(lw + self.qrich(self._rich))
        if self.region:
            lw = float(np.log(self.w0 / (1 - self.w0)))
            f = torch.cat([self._geom[None].expand(len(ctx), -1, -1), ctx[:, None, :].expand(-1, zv.shape[1], -1)], -1)
            return torch.sigmoid(lw + self.rgate(f).squeeze(-1))
        return super().weight(zv, za, ctx)


VARIANTS = {
    # name: dict(v2a, a2v, gate, audio_lr, objective)
    "v2a_prob": dict(v2a="prob", obj="fusion"),
    "v2a_det": dict(v2a="det", obj="fusion"),
    "v2a_zeros": dict(v2a="zeros", obj="fusion"),               # parameter-matched, no geometry
    "v2a_prob_shuf": dict(v2a="prob", obj="fusion", shuf="vision"),
    "v2a_prob_unimodal": dict(v2a="prob", obj="audio"),         # friendly training, judged in fusion at own w
    "a2v_audio": dict(a2v="audio", obj="fusion"),
    "a2v_zeros": dict(a2v="zeros", obj="fusion"),               # parameter-matched, no audio
    "a2v_audio_shuf": dict(a2v="audio", obj="fusion", shuf="audio"),
    "a2v_audio_unimodal": dict(a2v="audio", obj="vision"),      # vision branch alone improved?
    "a2v_zeros_unimodal": dict(a2v="zeros", obj="vision"),
    "region_gate": dict(gate="region", obj="fusion"),
    "qrich_gate": dict(gate="qrich", obj="fusion"),
    "qrich_gate_a2v": dict(gate="qrich", a2v="audio", obj="fusion"),
    "vrc_cond": dict(vrc="cond", obj="fusion"),
    "vrc_zeros": dict(vrc="zeros", obj="fusion"),
    "vrc_cond_shuf": dict(vrc="cond", obj="fusion", shuf="vision"),
    "vrc_comp": dict(vrc="comp", obj="fusion"),
    "vrc_score": dict(vrc="score", obj="fusion"),
    "vrc_score_shuf": dict(vrc="score", obj="fusion", shuf="vision"),
    "vrc_cond_unimodal": dict(vrc="cond", obj="audio"),
    # embedding-level, intertwined
    "v2a_emb": dict(v2a="emb", obj="fusion"),
    "v2a_emb_zeros": dict(v2a="emb_zeros", obj="fusion"),
    "v2a_emb_shuf": dict(v2a="emb", obj="fusion", shuf="vision"),
    "v2a_emb_unimodal": dict(v2a="emb", obj="audio"),
    "v2a_sym": dict(v2a="sym", obj="fusion"),
    "v2a_sym_unimodal": dict(v2a="sym", obj="audio"),
    "bidir_emb": dict(v2a="emb", a2v="audio", obj="fusion"),
    "bidir_emb_zeros": dict(v2a="emb_zeros", a2v="zeros", obj="fusion"),
    "bidir_sym": dict(v2a="sym", a2v="audio", obj="fusion"),
    "bidir_sym_cgate": dict(v2a="sym", a2v="audio", gate="cand", obj="fusion"),
    "bidir_fixed": dict(v2a="prob", a2v="audio", obj="fusion"),
    "bidir_cgate": dict(v2a="prob", a2v="audio", gate="cand", obj="fusion"),
    "bidir_qgate": dict(v2a="prob", a2v="audio", gate="query", obj="fusion"),
    "bidir_region": dict(v2a="prob", a2v="audio", gate="region", obj="fusion"),
}


@torch.no_grad()
def vision_only(model, scenes):
    return S3.evaluate(scenes, S3.predict(model, scenes, mode="vision"))


def set_scene_permutations(scenes, shuffle, seed):
    generator = torch.Generator(device=dev).manual_seed(seed)
    for scene in scenes:
        scene.perm = torch.randperm(scene.n, generator=generator, device=dev) if shuffle else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=15); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2); p.add_argument("--tau", type=float, default=0.02)
    p.add_argument("--trainval-rays", choices=["true", "recovered"], default="true"); p.add_argument("--tag", default="")
    p.add_argument("--evaluate-test", action="store_true", required=True, help="Historical protocol, run only after a documented Go.")
    a = p.parse_args()
    S3.RAY_SOURCE["train"] = S3.RAY_SOURCE["val"] = a.trainval_rays
    S3.LOSS, S3.TAU = "posset", a.tau
    trunk = frozen_trunk()
    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    ref = Bidir(0.5, trunk).to(dev); w0 = S3.best_fixed_w(ref, va)
    fix, e_fix = S3.evaluate(te, S3.predict(ref, te, w=w0))
    refv = Bidir(0.5, trunk, a2v="zeros").to(dev); w0v = S3.best_fixed_w(refv, va)
    fixv, e_fixv = S3.evaluate(te, S3.predict(refv, te, w=w0v))
    vis0, _ = vision_only(refv, te)
    res = dict(w0=w0, fixed_val_w=dict(test=fix), fixed_val_w_recovered_vision=dict(w=w0v, test=fixv),
               vision_only_frozen=dict(test=vis0), ray_source=dict(S3.RAY_SOURCE), tau=a.tau)
    print("w0", w0, "fixed", round(100 * fix["R@1m"], 1), "| recovered-vision fixed", w0v, round(100 * fixv["R@1m"], 1),
          "vision-only", round(100 * vis0["R@1m"], 1), flush=True)
    out_dir = OUT / "stage4_runs"; out_dir.mkdir(exist_ok=True)
    for name in a.variants:
        cfg = VARIANTS[name]; runs = []
        for seed in a.seeds:
            set_scene_permutations(tr, cfg.get("shuf"), seed)
            set_scene_permutations(va, cfg.get("shuf"), seed + 1)
            model = S3.seeded_model(seed, Bidir, w0v if cfg.get("a2v") else w0, trunk,
                                    cfg.get("v2a"), cfg.get("a2v"), cfg.get("gate", "fixed"),
                                    vrc=cfg.get("vrc")).to(dev)
            obj = cfg["obj"]
            info = S3.train(model, tr, va, obj, a.epochs, a.lr, a.wd, seed, select_w=(obj != "fusion"))
            set_scene_permutations(te, cfg.get("shuf"), seed + 2)
            m, e = S3.evaluate(te, S3.predict(model, te, w=info["w"]) if obj != "fusion" else S3.predict(model, te))
            mtr, _ = S3.evaluate(tr, S3.predict(model, tr, w=info["w"]) if obj != "fusion" else S3.predict(model, tr))
            info["train"] = mtr; info["final_drift"] = info["history"][-1].get("param_drift")
            base = e_fixv if cfg.get("a2v") else e_fix
            info.update(test=m, delta_vs_fixed=float((e <= 1).mean() - (base <= 1).mean()), ci_vs_fixed=paired_ci(e <= 1, base <= 1))
            if cfg.get("a2v"):
                vm, _ = vision_only(model, te); info["vision_only_test"] = vm
            if cfg.get("vrc") in ("comp", "score"):
                info["vrc_lambda"] = float(model.vrc_lam)
            if cfg.get("v2a") in ("prob", "det"):
                info["gamma"] = model.gamma.detach().cpu().tolist(); info["h_kernel"] = model.h.weight.detach().cpu().flatten().tolist()
            runs.append(info)
            print(name, seed, "ep", info["best_epoch"], "val", round(100 * info["val"], 1), "test R@1m", round(100 * m["R@1m"], 1),
                  "Δfixed", round(100 * info["delta_vs_fixed"], 1),
                  ("vis-only " + str(round(100 * info["vision_only_test"]["R@1m"], 1))) if cfg.get("a2v") else "", flush=True)
        res[name] = dict(config=cfg, runs=runs, test_R1_mean=float(np.mean([r["test"]["R@1m"] for r in runs])),
                         test_R1_std=float(np.std([r["test"]["R@1m"] for r in runs])),
                         params=sum(p.numel() for p in model.parameters() if p.requires_grad))
        (out_dir / f"stage4{a.tag}.json").write_text(json.dumps(res, indent=2, default=float))
    print("done")


if __name__ == "__main__":
    main()
