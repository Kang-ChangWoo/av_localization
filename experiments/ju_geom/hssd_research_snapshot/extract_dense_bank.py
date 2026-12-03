#!/usr/bin/env python3
"""Go-branch precompute for H4: frozen-recipe acoustic features (energy, coherence) for the
dense proxy banks and the furnished Observed queries of additional HSSD scenes.

Reads RIR/FP/<split>/<scene>/records/pNNNNN/base_acoustic_yaw_{000,015,030,045}.npy (+ .json
metadata with centre_xyz_m / base_acoustic_yaw_deg) and RIR/Observed/<split>/<scene>/records/...,
runs acoustic_branch.features.extract (same config as the encoder was trained with) and writes
float16 shards under outputs/hssd_research/dense_feat/<split>/<scene>/{FP,Observed}/. IO-bound on
the NAS, so files are read with a thread pool; feature extraction runs in a process pool.
Resumable: shards already present are skipped. Never touches the shared dataset.
"""
from __future__ import annotations

import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path

import numpy as np

JU = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(JU / "code"), str(JU / "hssd_research")]
from acoustic_branch.features import extract
from common import OUT, ROOT

DEST = OUT / "dense_feat"


INCLUDE_DENSE = False


def list_records(split, scene, role, max_files=None, seed=0):
    """all base_acoustic_yaw_*.npy of a scene/role; pilot (p2000000+) and global-grid (p3000000+)
    namespaces are excluded so the training pool stays the corrected positives + mined negatives.
    With max_files, a seeded random subset of positions is kept (all headings of a position)."""
    root = ROOT / "RIR" / role / split / scene / "records"
    dirs = sorted(p for p in root.iterdir() if INCLUDE_DENSE or int(p.name[1:]) < 2000000)
    if max_files is not None and len(dirs) * 4 > max_files:
        rng = np.random.default_rng(seed); dirs = [dirs[i] for i in sorted(rng.choice(len(dirs), max_files // 4, replace=False))]
    return [f for p in dirs for f in sorted(p.glob("base_acoustic_yaw_*.npy"))]


def load(f):
    try:
        return np.load(f), json.loads(f.with_suffix(".json").read_text())
    except Exception as e:
        return None, str(e)


def featurise(rir):
    try:
        return extract(rir)
    except ValueError:
        return None


def run_scene(split, scene, role, shard=512, readers=16, workers=8, max_files=None):
    out = DEST / split / scene / role; out.mkdir(parents=True, exist_ok=True)   # DEST may be overridden by --dest
    if (out / "index.json").exists():
        return
    files = list_records(split, scene, role, max_files)
    done = {int(p.stem.split("_")[1]) for p in out.glob("shard_*.npz")}
    t0 = time.time(); n_ok = 0
    with ThreadPoolExecutor(readers) as io, ProcessPoolExecutor(workers) as cpu:
        for k in range(0, len(files), shard):
            idx = k // shard
            if idx in done:
                continue
            chunk = files[k:k + shard]
            loaded = list(io.map(load, chunk))
            rirs = [r for r, _ in loaded]; metas = [m for _, m in loaded]
            feats = list(cpu.map(featurise, [r if r is not None else np.zeros((6, 7000), np.float32) for r in rirs]))
            E, C, pos, yaw, valid, names = [], [], [], [], [], []
            for f, (r, m), fe in zip(chunk, loaded, feats):
                ok = r is not None and fe is not None
                E.append(fe[0] if ok else np.zeros((6, 19, 95), np.float32)); C.append(fe[1] if ok else np.zeros((2, 6, 2, 19), np.float32))
                pos.append(m["centre_xyz_m"] if ok else [np.nan] * 3); yaw.append(m["base_acoustic_yaw_deg"] if ok else -1)
                valid.append(ok); names.append(str(f.relative_to(ROOT)))
            np.savez(out / f"shard_{idx:04d}.npz", energy=np.stack(E).astype(np.float16), coherence=np.stack(C).astype(np.float16),
                     xyz=np.array(pos, np.float32), base_yaw=np.array(yaw, np.int16), valid=np.array(valid), path=np.array(names))
            n_ok += int(np.sum(valid))
            print(f"{split}/{scene}/{role} shard {idx} ({k + len(chunk)}/{len(files)}) ok={int(np.sum(valid))} {time.time() - t0:.0f}s", flush=True)
    (out / "index.json").write_text(json.dumps(dict(files=len(files), shards=(len(files) + shard - 1) // shard, seconds=time.time() - t0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True); p.add_argument("--scenes", nargs="+", default=[])
    p.add_argument("--roles", nargs="+", default=["Observed", "FP"]); p.add_argument("--readers", type=int, default=16)
    p.add_argument("--workers", type=int, default=8); p.add_argument("--max-fp-files", type=int, default=3000)
    p.add_argument("--all-split-scenes", action="store_true")
    p.add_argument("--include-dense", action="store_true", help="also the p2000000+ dense proxy-bank positions (train dense scenes)")
    p.add_argument("--dest", default=None, help="output folder name under outputs/hssd_research (default dense_feat)")
    a = p.parse_args()
    INCLUDE_DENSE = a.include_dense
    if a.dest:
        DEST = OUT / a.dest
    scenes = json.loads((ROOT / "manifests/scene_splits_v1.json").read_text())[a.split] if a.all_split_scenes else a.scenes
    for s in scenes:
        for role in a.roles:
            run_scene(a.split, s, role, readers=a.readers, workers=a.workers, max_files=(a.max_fp_files if role == "FP" else None))
