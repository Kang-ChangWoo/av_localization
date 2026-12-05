#!/usr/bin/env python3
"""CPU evaluation of cycle 18 after the approved furnished-bank render completes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json

import numpy as np

from common import OUT, paired_ci, save_npz_atomic
from render_furnished_bank import (
    DEST, FULL_BASES, SCENE, SCHEDULE_NAME, THREADS, read_json, record_path, scene_paths, sha,
)

TWIN_CKPT = OUT / "colleague_ft/twin_s0/ep4.pt"
RESULT = DEST / "eval.json"


def checked_paths(scene=SCENE):
    inputs = scene_paths(scene)
    bank, observed = read_json(inputs.bank), read_json(inputs.observed)
    centres = np.asarray([p["centre_xyz_m"] for p in bank["positions"]], dtype=np.float32)
    queries = observed["queries"]
    q_xyz = np.asarray([q["centre_xyz_m"] for q in queries], dtype=np.float32)
    q_yaw = np.asarray([q["world_yaw_deg"] for q in queries], dtype=np.float32)
    q_roll = np.asarray([q["channel_roll"] for q in queries])
    with (np.load(inputs.lite) as lite,
          np.load(inputs.lite.with_name(f"{scene}_env.npz")) as envelope,
          np.load(OUT / "twin_pairs_feat/val" / f"{scene}.npz") as twins):
        np.testing.assert_array_equal(lite["xyz"], centres)
        np.testing.assert_array_equal(lite["q_xyz"], q_xyz)
        np.testing.assert_array_equal(lite["q_yaw"], q_yaw)
        np.testing.assert_array_equal(lite["q_roll"], q_roll)
        np.testing.assert_array_equal(twins["xyz"], q_xyz)
        np.testing.assert_array_equal(twins["yaw"], q_yaw)
        if not all(np.all(cache[key]) for cache in (lite, envelope) for key in ("valid", "q_valid")):
            raise ValueError("The fixed pilot experiment requires every bank cell and query")
    if not TWIN_CKPT.is_file():
        raise FileNotFoundError(TWIN_CKPT)
    return [record_path(inputs.dest, p["pose_id"], scene) for p in bank["positions"]]


def verify_record(path, meta, pose, schedule, schedule_hash, base=0, *, role="Observed"):
    geometry = ("canonical_map_extrusion", "geometry_sha256") if role == "FP" else ("furnished_native_scene", "scene_sha256")
    expected = {
        "role": role,
        "geometry_kind": geometry[0],
        "scene_id": schedule["scene_id"],
        "split": schedule["split"],
        "geometry_sha256": schedule[geometry[1]],
        "schedule_sha256": schedule_hash,
        "pose_id": pose["pose_id"],
        "centre_xyz_m": pose["centre_xyz_m"],
        "base_acoustic_yaw_deg": base,
        "acoustics": schedule["acoustics"],
        "microphone_angles_rad": (np.asarray(schedule["microphone_angles_rad"]) + np.deg2rad(base)).tolist(),
        "acoustic_threads": THREADS,
        "cpu_only": True,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Furnished RIR metadata mismatch on {key}: {path}")


def build_features(paths, workers, scene=SCENE, *, full=False, render_dir=None, role="Observed"):
    inputs = scene_paths(scene, full=full)
    destination = render_dir if render_dir is not None else inputs.dest
    schedule_path = destination / SCHEDULE_NAME
    schedule = read_json(schedule_path)
    status = read_json(destination / "run/status.json")
    if status["status"] != "complete" or status["total_records"] != len(paths):
        raise ValueError("Complete the verified furnished-bank render before evaluation")
    if (schedule["scene_id"] != scene or schedule["split"] != "val"
            or schedule["bank_source_sha256"] != sha(inputs.bank)
            or schedule["observed_schedule_sha256"] != sha(inputs.observed)):
        raise ValueError("Furnished-bank provenance disagrees with the preregistered inputs")
    bases = list(FULL_BASES) if full else [0]
    if any(p["base_headings"] != bases for p in schedule["positions"]):
        raise ValueError("Furnished bank physical headings differ from the fixed pilot protocol")
    positions = [(pose, base) for pose in schedule["positions"] for base in bases]
    if [record_path(destination, pose["pose_id"], scene, base, role=role) for pose, base in positions] != paths:
        raise ValueError("Furnished poses or physical headings differ from the fixed pilot grid or its order")

    from colleague_encoder_eval import FULL, env_extract, extract

    # Match the checkpoint's training contract for finite RLR responses.
    feature_config = read_json(FULL / "runs/energy_coherence_envelope_seed42/config.json")["features"]

    def read_record(path, position, schedule_hash):
        pose, base = position
        meta = read_json(path.with_suffix(".json"))
        verify_record(path, meta, pose, schedule, schedule_hash, base, role=role)
        if meta["rir_sha256"] != sha(path):
            raise ValueError(f"Furnished RIR checksum mismatch: {path}")
        raw = np.load(path)
        if list(raw.shape) != meta["rir_shape"] or not np.isfinite(raw).all():
            raise ValueError(f"Furnished RIR array shape or values disagree with the receipt: {path}")
        energy, coherence = extract(raw, feature_config)
        return energy, coherence, env_extract(raw)

    digest = sha(schedule_path)
    with ThreadPoolExecutor(workers) as executor:
        arrays = list(executor.map(partial(read_record, schedule_hash=digest), paths, positions))
    features = [np.stack(values).astype(np.float16) for values in zip(*arrays)]
    with np.load(inputs.lite) as lite:
        xyz = lite["xyz"]
    np.testing.assert_array_equal(xyz, np.asarray([p["centre_xyz_m"] for p in schedule["positions"]], np.float32))
    save_npz_atomic(destination / "bank_features.npz", energy=features[0], coherence=features[1],
                    envelope=features[2], xyz=xyz, valid=np.ones(len(paths), dtype=bool), schedule_sha256=digest)
    return features, xyz, digest


def evaluate(furnished, xyz):
    from eval_colleague_ckpt import enc, get_model, rolled

    lite_path = scene_paths(SCENE).lite
    with (np.load(lite_path) as lite,
          np.load(lite_path.with_name(f"{SCENE}_env.npz")) as envelope,
          np.load(OUT / "twin_pairs_feat/val" / f"{SCENE}.npz") as twins):
        floorplan = (lite["energy"], lite["coherence"], envelope["envelope"])
        observed = (lite["q_energy"], lite["q_coherence"], envelope["q_envelope"])
        twin_query = tuple(twins[f"{key}_t"].astype(np.float16) for key in ("E", "C", "N"))
        truth = lite["q_xyz"][:, [0, 2]]

    def embed_bank(model, features):
        return np.stack([enc(model, *rolled(*features, roll)) for roll in range(6)], axis=1)

    def hits(bank, query):
        scores = np.einsum("chd,qd->qch", bank, query)
        best = scores.reshape(len(query), -1).argmax(axis=1) // 6
        return np.linalg.norm(xyz[best][:, [0, 2]] - truth, axis=1) <= 1.0

    rows = {}
    for name, checkpoint in (("colleague", "colleague"), ("twin_s0_ep4", str(TWIN_CKPT))):
        model = get_model(checkpoint)
        fb, cb = embed_bank(model, floorplan), embed_bank(model, furnished)
        qo, qt = enc(model, *observed), enc(model, *twin_query)
        a, b, c, d = hits(fb, qo), hits(cb, qo), hits(fb, qt), hits(cb, qt)
        lift = float(np.mean(b.astype(float) - a))
        ci = paired_ci(b, a)
        if lift <= 0:
            decision = "Kill"
        elif lift >= 0.10 and ci[0] > 0:
            decision = "Go"
        else:
            decision = "Unknown"
        gap = float(np.mean(c.astype(float) - a))
        rows[name] = {
            "acoustic_R1m": {
                "a_observed_floorplan": float(a.mean()), "b_observed_furnished": float(b.mean()),
                "c_twin_floorplan": float(c.mean()), "d_twin_furnished": float(d.mean()),
            },
            "observed_b_minus_a": lift, "observed_paired_query_ci95": ci,
            "twin_gap_c_minus_a": gap, "fraction_of_twin_gap_recovered": lift / gap if gap > 0 else None,
            "reverse_d_minus_c": float(np.mean(d.astype(float) - c)), "reverse_paired_query_ci95": paired_ci(d, c),
            "delta_rule": decision, "queries": len(a),
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, help="Parallel CPU feature extractors.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    paths = checked_paths()
    features, xyz, schedule_hash = build_features(paths, args.workers)
    rows = evaluate(features, xyz)
    result = {"scene_id": SCENE, "split": "val", "cells": len(paths), "render_schedule_sha256": schedule_hash,
              "primary_encoder": "colleague", "decision": rows["colleague"]["delta_rule"], "encoders": rows}
    from acoustic_branch.contracts import atomic_json
    atomic_json(RESULT, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
