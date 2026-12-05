#!/usr/bin/env python3
"""Full 36-heading furnished validation with the fixed predicted-UnLoc score cache."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import subprocess

import numpy as np
import torch

from common import JU, OUT, ROOT, V1, load_scene, require_query_order
from eval_colleague_ckpt import TWIN, W, enc, get_model, rolled, standardized, val3
from colleague_encoder_eval import assemble
from finish_hssd_followup import (
    BOARD, KST, MIRROR, REPO, close_report, git, interval, signed, write_verified,
)
from furnished_bank_cycle19 import paired
from furnished_bank_eval import build_features
from render_furnished_bank import FULL_BASES, PILOT_CELLS, SCENE, SCHEDULE_NAME, read_json, record_path, scene_paths, sha

INPUTS = scene_paths(SCENE, full=True)
CELLS = PILOT_CELLS[SCENE]
RECORDS = CELLS * len(FULL_BASES)
RESULT = OUT / "furnished_bank_full_cycle20.json"
FLOOR = OUT / "emb_colleague_feats/val" / f"{SCENE}.npz"
TWINS = OUT / "twin_pairs_feat/val" / f"{SCENE}.npz"
VISION = V1 / "score_cache/val" / SCENE
WEIGHT_SOURCE = MIRROR / "results/eval_colleague_ckpt_cycle13.json"
CYCLE19_SOURCE = MIRROR / "results/furnished_bank_cycle19.json"
SEED_EPOCHS = {0: 4, 1: 6, 2: 6}
ARMS = ("control", "twin")
SEED_METRICS = ("acoustic", "fused_at_val_weight")


def checkpoint_name(arm, seed):
    return f"{arm}_s{seed}_ep{SEED_EPOCHS[seed]}"


def checkpoints():
    archived = read_json(CYCLE19_SOURCE)["seed_replication"]["encoders"]
    names = ["colleague", *(checkpoint_name(arm, seed) for arm in ARMS for seed in SEED_EPOCHS)]
    verified = {}
    for name in names:
        record = archived[name]
        path = JU / record["checkpoint"]
        if sha(path) != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint differs from the Cycle 19 replication: {path}")
        verified[name] = {key: record[key] for key in (
            "checkpoint", "checkpoint_sha256", "training_arm", "training_seed",
        )}
    return verified


def pilot_inputs(model_records):
    observed = read_json(INPUTS.observed)
    bank = read_json(INPUTS.bank)
    receipt = read_json(VISION / "receipt.json")
    visual_config = read_json(V1 / "config.json")
    vision_recipe = read_json(V1 / "vision/val" / f"{SCENE}.json")
    if (receipt["scene_id"] != SCENE or receipt["split"] != "val" or receipt["test_accessed"]
            or vision_recipe["checkpoint_sha256"] != visual_config["visual_sha256"]
            or vision_recipe["observation_schedule_sha256"] != sha(INPUTS.observed)):
        raise ValueError("Predicted vision receipt disagrees with the fixed pilot validation contract")
    cache = load_scene(VISION)
    np.testing.assert_array_equal(cache["xy"], np.array([pose["centre_xyz_m"] for pose in bank["positions"]])[:, [0, 2]])
    if cache["queries"] != observed["queries"]:
        raise ValueError("Predicted cache queries differ in order or identity")
    with np.load(TWINS) as q:
        require_query_order(cache["truth"], q["xyz"], q["yaw"])
    if (cache["scores"].shape != (receipt["queries"], 2, CELLS, 36)
            or receipt["queries"] != 680 or receipt["cells"] != CELLS):
        raise ValueError("Incorrect full score-cache shape")
    with np.load(FLOOR) as f:
        if int(f["n_cells"]) != CELLS:
            raise ValueError("Floorplan feature cache differs from the fixed grid")
    weight_rows = read_json(WEIGHT_SOURCE)
    weights = {name: weight_rows[name]["val3_fused_best_w"] for name in model_records if name in weight_rows}
    if any(weights.get(name) != .15 for name in ("colleague", "twin_s0_ep4")) or not all(w in W for w in weights.values()):
        raise ValueError("Archived full-val floorplan weights differ from preregistration")
    return cache, receipt, weights, vision_recipe["checkpoint_sha256"]


def furnished_features():
    relevant = read_json(INPUTS.dest / "run/status.json")
    if (relevant["status"] != "complete" or relevant["total_records"] != RECORDS
            or relevant["records_written"] + relevant["records_verified_existing"] != RECORDS):
        raise ValueError("Full furnished bank does not yet contain all verified RIRs")
    paths = [record_path(INPUTS.dest, pose["pose_id"], SCENE, base)
             for pose in read_json(INPUTS.bank)["positions"] for base in FULL_BASES]
    digest = sha(INPUTS.dest / SCHEDULE_NAME)
    features = INPUTS.dest / "bank_features.npz"
    if not features.exists():
        build_features(paths, workers=8, scene=SCENE, full=True)
    with np.load(features) as f:
        if f["schedule_sha256"].item() != digest or f["valid"].shape != (RECORDS,) or not f["valid"].all():
            raise ValueError("Full furnished features lack matching verified render provenance")
    return features, digest


def embed_full(model, path, keys, cells=CELLS):
    with np.load(path) as data:
        arrays = tuple(data[key] for key in keys)
    records = cells * len(FULL_BASES)
    if any(len(array) != records for array in arrays):
        raise ValueError(f"Expected {records} physical features in {path}")
    rolled_embeddings = [enc(model, *rolled(*arrays, roll)) for roll in range(6)]
    return assemble([(0, np.stack(rolled_embeddings, axis=1))], cells)


def successes(bank, observed, twin, cache):
    full = np.zeros((len(observed), len(W)), dtype=bool)
    reverse = np.zeros(len(observed), dtype=bool)
    for i, (qo, qt) in enumerate(zip(observed, twin)):
        position_ok = np.linalg.norm(cache["xy"] - cache["truth"][i, :2], axis=1) <= 1.0
        acoustic = standardized(np.einsum("cyd,d->cy", bank, qo))
        visual = np.asarray(cache["scores"][i, 0])
        if not np.isfinite(visual).all():
            raise ValueError(f"Predicted visual score map {i} contains nonfinite scores")
        for j, weight in enumerate(W):
            best = ((1 - weight) * visual + weight * acoustic).argmax() // 36
            full[i, j] = position_ok[best]
        reverse[i] = position_ok[np.einsum("cyd,d->cy", bank, qt).argmax() // 36]
    return full, reverse


def compare(model, cache, feature_path, weight):
    with np.load(TWINS) as q:
        observed = enc(model, *(q[f"{key}_o"] for key in ("E", "C", "N")))
        twin = enc(model, *(q[f"{key}_t"] for key in ("E", "C", "N")))
    floor, twin_floor = successes(embed_full(model, FLOOR, ("E", "C", "N")), observed, twin, cache)
    furnished, twin_furnished = successes(
        embed_full(model, feature_path, ("energy", "coherence", "envelope")), observed, twin, cache)
    selected = np.flatnonzero(W == weight).item()
    w15 = np.flatnonzero(W == .15).item()
    return {
        "selected_weight": weight,
        "acoustic": paired(floor[:, -1], furnished[:, -1]),
        "fused_at_val_weight": paired(floor[:, selected], furnished[:, selected]),
        "fused_at_w015": paired(floor[:, w15], furnished[:, w15]),
        "twin_query_acoustic": paired(twin_floor, twin_furnished),
        "fused_grid": [{"w": float(w), "floorplan": float(floor[:, j].mean()),
                        "furnished": float(furnished[:, j].mean())} for j, w in enumerate(W)],
    }


def verdict(models):
    primary = models["colleague"]
    fused, acoustic = primary["fused_at_val_weight"], primary["acoustic"]
    if fused["delta"] <= 0 or acoustic["delta"] <= 0:
        return "Kill"
    if (fused["paired_query_ci95"][0] > 0 and acoustic["delta"] >= .10
            and all(models[name]["twin_query_acoustic"]["delta"] < 0 for name in ("colleague", "twin_s0_ep4"))):
        return "Go"
    return "Unknown"


def seed_replication(models):
    def metric_stats(values):
        mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
        return {"n": len(values), "mean_delta": mean, "sample_sd": sd, "min_delta": float(np.min(values)),
                "all_positive": bool(np.all(np.asarray(values) > 0)), "mean_gt_sample_sd": mean > sd}

    names = [checkpoint_name(arm, seed) for arm in ARMS for seed in SEED_EPOCHS]
    deltas = {metric: np.array([[models[checkpoint_name(arm, seed)][metric]["delta"]
                                for seed in SEED_EPOCHS] for arm in ARMS]) for metric in SEED_METRICS}
    all_six = {metric: metric_stats(values.ravel()) for metric, values in deltas.items()}
    paired_seeds = {metric: metric_stats(values.mean(axis=0)) for metric, values in deltas.items()}
    by_arm = {arm: {metric: metric_stats(values[i]) for metric, values in deltas.items()}
              for i, arm in enumerate(ARMS)}
    threshold_failures = [name for name in names if (models[name]["acoustic"]["delta"] < .10
                          or models[name]["fused_at_val_weight"]["delta"] <= 0)]
    dispersion_passed = all(stats["all_positive"] and stats["mean_gt_sample_sd"]
                            for group in (all_six, paired_seeds, *by_arm.values()) for stats in group.values())
    reverse_passed = all(row["twin_query_acoustic"]["delta"] < 0 for row in models.values())
    return {
        "training_seed_ids": list(SEED_EPOCHS), "epoch_by_training_seed": {str(k): v for k, v in SEED_EPOCHS.items()},
        "checkpoint_count_for_criterion_3": len(names),
        "criterion_2": {"acoustic_min_delta_inclusive": .10, "fused_min_delta_exclusive": 0,
                        "passed": not threshold_failures, "failures": threshold_failures},
        "criterion_3": {"sample_sd_ddof": 1, "colleague_included": False, "all_six": all_six,
                        "by_paired_training_seed": paired_seeds, "by_training_arm": by_arm,
                        "passed": dispersion_passed},
        "all_reverse_controls_negative": reverse_passed,
    }


def win_grade(decision, replication):
    if decision != "Go":
        return 0
    return 2 if (replication["criterion_2"]["passed"] and replication["criterion_3"]["passed"]
                 and replication["all_reverse_controls_negative"]) else 1


def evaluate():
    torch.set_num_threads(8)
    model_records = checkpoints()
    cache, receipt, weights, vision_sha = pilot_inputs(model_records)
    features, schedule_sha = furnished_features()
    models = {}
    for name, record in model_records.items():
        model = get_model("colleague" if name == "colleague" else str(JU / record["checkpoint"]))
        if name in weights:
            weight, selection = weights[name], str(WEIGHT_SOURCE.relative_to(JU))
        else:
            print(f"Cycle 20 selecting {name} weight on the full floorplan val-3 only", flush=True)
            TWIN.clear()
            hits, _, _ = val3(model)
            TWIN.clear()
            weight, selection = float(W[hits.mean(axis=0).argmax()]), "full floorplan val-3, pooled query R@1m"
        models[name] = {**record, "weight_selection": selection, **compare(model, cache, features, weight)}
        print(f"Cycle 20 finished {name}", flush=True)
    decision = verdict(models)
    replication = seed_replication(models)
    data = {
        "scene_id": SCENE, "split": "val", "cells": CELLS, "physical_rirs": RECORDS, "queries": receipt["queries"],
        "headings": 36, "render_schedule_sha256": schedule_sha, "vision_checkpoint_sha256": vision_sha,
        "vision_score_path": str((VISION / "scores.npy").relative_to(ROOT)),
        "vision_score_sha256": receipt["files"]["scores.npy"],
        "weight_selection_source": str(WEIGHT_SOURCE.relative_to(MIRROR)),
        "primary_encoder": "colleague", "encoders": models, "decision": decision,
        "seed_replication": replication, "win_grade": win_grade(decision, replication),
    }
    write_verified(RESULT, (json.dumps(data, indent=2) + "\n").encode())
    return data


def cell(metric):
    return (f"{100 * metric['floorplan']:.2f} → {100 * metric['furnished']:.2f} "
            f"({signed(metric['delta'])} pt {interval(metric['paired_query_ci95'])})")


def publish_board(label):
    git(BOARD, "pull", "--rebase", "origin", "main")
    card, usage = BOARD / "fallback/n1-k.md", BOARD / "usage/n1-k.txt"
    lines = card.read_text().splitlines(keepends=True)
    paths = []
    for i, line in enumerate(lines):
        if line.startswith("**Cycle 20 RUNNING since "):
            lines[i] = (f"**Cycle 20 {label}.** Full predicted-vision validation for `{SCENE}`. "
                        "See `/root/research_guide/cycles/av_localization_ju_hssd_20261204_2030.md`. "
                        "Extension renders await Changwoo's decision.\n")
            write_verified(card, "".join(lines).encode())
            paths.append("fallback/n1-k.md")
            break
    current = usage.read_text()
    status = current.split(" CPU Cycle 20", 1)[0].rstrip()
    if "] " in status:
        status = f"[{datetime.now(KST):%Y-%m-%d %H:%M} KST] " + status.split("] ", 1)[1]
    updated = f"{status} CPU Cycle 20 {label}.\n"
    if current != updated:
        write_verified(usage, updated.encode())
        paths.append("usage/n1-k.txt")
    if paths:
        git(BOARD, "-c", "user.name=n1-k", "-c", "user.email=branden.c.w.kang@gmail.com",
            "commit", "--only", "-m", "n1-k: cycle 20 terminal status", "--", *paths)
        try:
            git(BOARD, "push", "origin", "main")
        except subprocess.CalledProcessError:
            git(BOARD, "pull", "--rebase", "origin", "main")
            git(BOARD, "push", "origin", "main")


def finalize():
    rc = int((INPUTS.dest / "render.exit").read_text())
    if rc:
        close_report("cycle20", 0, "Cycle 20 full 렌더 미완료", f"렌더 종료 코드 {rc}. 판정을 보류한다.", [])
        publish_board("render incomplete")
        return
    try:
        data = read_json(RESULT) if RESULT.exists() else evaluate()
    except Exception:
        publish_board("evaluation interrupted (see eval_furnished_bank_cycle20.log)")
        raise
    decision = verdict(data["encoders"])
    replication = seed_replication(data["encoders"])
    grade = win_grade(decision, replication)
    if (data["scene_id"] != SCENE or data["physical_rirs"] != RECORDS or decision != data["decision"]
            or replication != data["seed_replication"] or grade != data["win_grade"]):
        raise ValueError("The Cycle 20 result does not match its registered protocol")
    primary = data["encoders"]["colleague"]
    table = ["| Encoder | Floorplan w | Acoustic R@1m % | Fused, selected w | Fused, w=0.15 | Twin-query acoustic control |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, values in data["encoders"].items():
        columns = [cell(values[k]) for k in ("acoustic", "fused_at_val_weight", "fused_at_w015", "twin_query_acoustic")]
        table.append(f"| {name} | {values['selected_weight']:.2f} | {' | '.join(columns)} |")
    criterion_3 = replication["criterion_3"]
    summary = ["| 집계 | Acoustic Δ 평균 / 표본 SD (pt) | Fused Δ 평균 / 표본 SD (pt) |", "|---|---:|---:|"]
    groups = {"6 checkpoints": criterion_3["all_six"], "3 paired seeds": criterion_3["by_paired_training_seed"],
              **criterion_3["by_training_arm"]}
    for name, group in groups.items():
        columns = [f"{signed(group[key]['mean_delta'])} / {100 * group[key]['sample_sd']:.2f}" for key in SEED_METRICS]
        summary.append(f"| {name} | {' | '.join(columns)} |")
    failed = replication["criterion_2"]["failures"]
    gate = "통과" if not failed else "미달: " + ", ".join(failed)
    stable = "통과" if criterion_3["passed"] else "미달"
    reverse = "통과" if replication["all_reverse_controls_negative"] else "미달"
    summary_table = "\n".join(summary)
    body = "\n".join(table) + f"""

각 셀은 floorplan → furnished와 paired query bootstrap 95% CI를 나타낸다. 모든 weight는 full val-3 floorplan에서 고정했다.

{summary_table}

- ② 여섯 checkpoint 각각 acoustic ≥ +10 pt와 fused > 0 기준은 **{gate}**다.
- ③ 3개 학습 seed를 썼다. 6 checkpoints, 동일 seed의 두 arm 평균, 각 arm별 3-seed의 양수 및 평균 Δ > 표본 SD 기준은 **{stable}**다. 동료 encoder는 이 집계에서 제외했다.
- 일곱 encoder의 twin 음성 대조 감소 기준은 **{reverse}**다.

- 배운 점은 예측 UnLoc와 전체 36 headings에서 동료 fused 변화가 {signed(primary['fused_at_val_weight']['delta'])} pt라는 것이다.
- 사전등록 판정은 **{decision} / WIN {grade}**다.
- 남은 불확실성은 다른 scene에서의 full-protocol 재현성과 test-time 가구 형상 확보, 그리고 native-stage 차이의 기여다. Cycle 19의 복제 단위는 세 scene이고 이번 비교는 그중 한 scene이다. 이 결과는 가구가 있는 test-time floorplan을 요구하는 oracle이다.
- 투자 판정은 **{decision}**이다. 확장 렌더는 사전 산정한 비용을 바탕으로 창우가 결정한다."""
    close_report("cycle20", grade, f"Cycle 20 predicted-UnLoc full fused {signed(primary['fused_at_val_weight']['delta'])} pt, {decision}",
                 body, [(RESULT, RESULT.name)])
    if decision == "Go" and grade == 2:
        git(REPO, "push", "origin", "ju/geom-acoustic")
    publish_board(f"complete ({decision} / WIN {grade})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-inputs", action="store_true")
    action.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.check_inputs:
        model_records = checkpoints()
        _, receipt, weights, checkpoint = pilot_inputs(model_records)
        print(f"{receipt['cells']} cells, {receipt['queries']} aligned queries, UnLoc {checkpoint}, floorplan weights {weights}")
        print(f"{len(model_records)} checkpoint hashes match Cycle 19, floorplan-only weight selection pending for "
              f"{', '.join(name for name in model_records if name not in weights)}")
    else:
        finalize()


if __name__ == "__main__":
    main()
