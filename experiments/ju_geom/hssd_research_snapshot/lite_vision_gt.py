#!/usr/bin/env python3
"""Cycle 14 infrastructure: vision score maps for the 19-scene lite val protocol.

For every lite query (positive_pairs_v1 val schedule; sample_index -> frame row of frame_adapter_v4 depth40.npy)
build the UnLoc-style ray comparison against the DESDF at every lite bank cell (0.2 m grid) and all 36 yaw bins:
    v = -(|windows - rays| / scale).sum(-1) / 40   (11 rays at 10 deg, same as the pilot cache)
Two ray sources: GT  = aligned furnished depth40 (available for all 19 scenes; scale = 1), written to
<scene>_vgt.npz; PRED = frozen UnLoc predictions (pilot val scenes only, location+scale) to <scene>_vpred.npz,
used to calibrate how optimistic the GT proxy is. Scores float16 (queries, cells, 36). CPU."""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import numpy as np

JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
from acoustic_branch.pilot_evaluate import angular_rays, bank_windows
from common import OUT, ROOT, V1

LITE = OUT / "lite_val"; FA = ROOT / "UnLoc/frame_adapter_v4_furnished_qa/frames"


def scores(windows, rays, scale):
    # windows (cells,36,11); rays (11,); scale (11,)
    return (-(np.abs(windows - rays[None, None, :]) / scale[None, None, :]).sum(-1) / 40).astype(np.float16)


def main():
    for s in json.loads((ROOT / "manifests/scene_splits_v1.json").read_text())["val"]:
        out = LITE / f"{s}_vgt.npz"
        if out.exists():
            continue
        t0 = time.time(); d = np.load(LITE / f"{s}.npz")
        payload = np.load(ROOT / f"UnLoc/structural_targets/{s}/desdf.npy", allow_pickle=True).item()
        xy = d["xyz"][:, [0, 2]].astype(np.float64)
        try:
            windows = bank_windows(payload, xy)                       # (cells,36,11)
        except ValueError as e:
            print("SKIP", s, e, flush=True); continue
        q = json.loads((ROOT / f"RIR/manifests/positive_pairs_v1/schedules/val/{s}.json").read_text())["queries"]
        depth = np.load(FA / s / "depth40.npy"); rows = {json.loads(l)["sample_index"]: i for i, l in enumerate((FA / s / "sample_metadata.jsonl").read_text().splitlines())}
        ok = np.array([x["sample_index"] in rows for x in q]); V = np.zeros((len(q), len(xy), 36), np.float16)
        for i, x in enumerate(q):
            if not ok[i]:
                continue
            r, sc = angular_rays(depth[rows[x["sample_index"]]], np.ones(40)); V[i] = scores(windows, r, sc)
        np.savez(out, scores=V, valid=ok)
        msg = f"{s}: queries {len(q)} with depth {ok.sum()} cells {len(xy)} {time.time() - t0:.0f}s"
        pv = V1 / "vision" / "val" / f"{s}.npz"
        if pv.exists():                                              # pilot scene: predicted rays too
            with np.load(pv) as v:
                lut = {int(k): i for i, k in enumerate(v["sample_indices"])}; P = np.zeros_like(V); pok = np.array([x["sample_index"] in lut for x in q])
                for i, x in enumerate(q):
                    if pok[i]:
                        r, sc = angular_rays(v["location"][lut[x["sample_index"]]], v["scale"][lut[x["sample_index"]]]); P[i] = scores(windows, r, sc)
            np.savez(LITE / f"{s}_vpred.npz", scores=P, valid=pok); msg += f" | pred rays {pok.sum()}"
        print(msg, flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
