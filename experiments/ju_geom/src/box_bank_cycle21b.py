#!/usr/bin/env python3
"""Evaluate the matched Cycle 21b banks with the Cycle 19 lite judge and seven fixed encoders."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import subprocess

import numpy as np
import torch

from common import JU, OUT
from finish_hssd_followup import BOARD, KST, REPO, close_report, git, interval, signed, write_verified
from furnished_bank_cycle19 import BANK_DIR, W, get_model, paired, score_bank
from furnished_bank_cycle20 import ARMS, CYCLE19_SOURCE, SEED_EPOCHS, checkpoint_name, checkpoints
from furnished_bank_eval import build_features, checked_paths
from render_box_bank import EXPECTED, task_plan
from render_furnished_bank import SCENE, SCHEDULE_NAME, read_json, record_path, scene_paths, sha

RESULT = OUT / "box_bank_cycle21b.json"
RENDER_ARMS = ("A", "C")
CYCLE_FILENAME = "av_localization_ju_hssd_20261205_0000.md"


def feature_path(arm):
    dest, schedule, _, _, _ = task_plan(arm)
    status = read_json(dest / "run/status.json")
    if (status["status"] != "complete" or status["total_records"] != EXPECTED
            or status["records_written"] + status["records_verified_existing"] != EXPECTED):
        raise ValueError(f"Bank {arm} has incomplete verified RIRs")
    paths = [record_path(dest, p["pose_id"], role="FP") for p in schedule["positions"]]
    feature = dest / "bank_features.npz"
    if not feature.exists():
        build_features(paths, workers=8, render_dir=dest, role="FP")
    with np.load(feature) as data:
        if (data["schedule_sha256"].item() != sha(dest / SCHEDULE_NAME)
                or data["valid"].shape != (EXPECTED,) or not data["valid"].all()):
            raise ValueError(f"Bank {arm} feature provenance or coverage mismatch")
    return feature


def evaluation_inputs():
    count = len(checked_paths(SCENE))
    if count != EXPECTED:
        raise ValueError("Box and existing banks must use the same candidate grid")
    with np.load(scene_paths(SCENE).lite.with_name(f"{SCENE}_vgt.npz")) as vis:
        if not vis["valid"].all():
            raise ValueError("Incomplete fixed GT-vision proxy queries")
        queries = len(vis["valid"])
    cycle19 = read_json(CYCLE19_SOURCE)
    schedule_hash = sha(scene_paths(SCENE).dest / SCHEDULE_NAME)
    if cycle19["queries"][SCENE] != queries or cycle19["render_schedule_sha256"][SCENE] != schedule_hash:
        raise ValueError("Cycle 19 furnished bank or query receipt changed")
    return queries, cycle19["seed_replication"]["encoders"], checkpoints()


def compare(model, query_count, twins, weights, features, *, recovery_ci=False, acoustic_contrasts=()):
    floor, reverse = score_bank(model, SCENE, twins, None, query_count)
    scores = {"ceiling": score_bank(model, SCENE, twins, BANK_DIR, query_count)}
    scores.update({arm: score_bank(model, SCENE, twins, None, query_count, bank_features=path)
                   for arm, path in features.items()})
    result = {name: {"acoustic": paired(floor[:, -1], observed[:, -1]),
                     "fused": paired(floor[:, weights], observed[:, weights]),
                     "twin_acoustic": paired(reverse, twin)} for name, (observed, twin) in scores.items()}
    if recovery_ci:
        base = floor[:, -1].astype(float)
        draw = np.random.default_rng(0).integers(0, len(base), (10000, len(base)))
        ceiling = (scores["ceiling"][0][:, -1] - base)[draw].mean(axis=1)
        positive = ceiling > 0
        for name in features:
            gains = (scores[name][0][:, -1] - base)[draw].mean(axis=1)
            result[name]["recovery_paired_query_ci95"] = (np.quantile(gains[positive] / ceiling[positive], [.025, .975]).tolist()
                                                           if positive.any() else None)
            result[name]["recovery_bootstrap_nonpositive_ceiling"] = int((~positive).sum())
    if acoustic_contrasts:
        result["acoustic_contrasts"] = {f"{arm}_minus_{reference}": paired(scores[reference][0][:, -1], scores[arm][0][:, -1])
                                        for arm, reference in acoustic_contrasts}
    return result


def band(row):
    if row["recovery_A"] < .20:
        return "Kill"
    if row["recovery_A"] >= .50 and row["A"]["acoustic"]["paired_query_ci95"][0] > 0 and row["recovery_C"] <= .20:
        return "Go"
    return "Unknown"


def grade_results(rows):
    def stats(values):
        mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
        return {"n": len(values), "mean_delta": mean, "sample_sd": sd, "all_positive": bool(np.all(np.asarray(values) > 0)),
                "mean_gt_sample_sd": mean > sd}

    names = [checkpoint_name(arm, seed) for arm in ARMS for seed in SEED_EPOCHS]
    summary = {"six_checkpoints": {}, "paired_seeds": {}, **{arm: {} for arm in ARMS}}
    for metric in ("acoustic", "fused"):
        gains = np.array([[rows[checkpoint_name(arm, seed)]["A"][metric]["delta"] for seed in SEED_EPOCHS] for arm in ARMS])
        summary["six_checkpoints"][metric] = stats(gains.ravel())
        summary["paired_seeds"][metric] = stats(gains.mean(axis=0))
        for arm, values in zip(ARMS, gains):
            summary[arm][metric] = stats(values)
    seeds_pass = all(group["all_positive"] and group["mean_gt_sample_sd"]
                     for metrics in summary.values() for group in metrics.values())
    thresholds_pass = all(rows[name]["recovery_A"] >= .50 and rows[name]["recovery_C"] <= .20
                          and rows[name]["A"]["fused"]["delta"] > 0 for name in names)
    fused_confirmed = rows["colleague"]["A"]["fused"]["paired_query_ci95"][0] > 0
    decision = band(rows["colleague"])
    grade = (2 if seeds_pass and thresholds_pass and fused_confirmed else 1) if decision == "Go" else 0
    return {"decision": decision, "win_grade": grade, "fixed_weight_fused_primary_ci_positive": fused_confirmed,
            "six_checkpoint_thresholds_passed": thresholds_pass, "seed_dispersion_passed": seeds_pass,
            "training_seeds": list(SEED_EPOCHS), "statistics": summary}


def evaluate_arms(features, *, recovery_ci=False, acoustic_contrasts=()):
    torch.set_num_threads(8)
    counts, archive, models = evaluation_inputs()
    with np.load(OUT / "twin_pairs_feat/val" / f"{SCENE}.npz") as source:
        twins = tuple(source[f"{key}_t"].astype(np.float16) for key in ("E", "C", "N"))
    rows = {}
    for name, model in models.items():
        net = get_model("colleague" if name == "colleague" else str(JU / model["checkpoint"]))
        weight = archive[name]["floorplan_selected_fusion_weight"]
        selected = np.flatnonzero(W == weight).item()
        result = compare(net, counts, twins, selected, features, recovery_ci=recovery_ci, acoustic_contrasts=acoustic_contrasts)
        expected = archive[name]["per_scene"][SCENE]
        for metric, measures in result["ceiling"].items():
            for key, value in measures.items():
                np.testing.assert_allclose(value, expected[metric][key], rtol=0, atol=1e-12)
        ceiling_gain = result["ceiling"]["acoustic"]["delta"]
        if ceiling_gain <= 0:
            raise ValueError(f"Recovery fraction is undefined for {name} with a nonpositive furnished gain")
        rows[name] = {**model, "fixed_floorplan_weight": weight, **result,
                      **{f"recovery_{arm}": result[arm]["acoustic"]["delta"] / ceiling_gain for arm in features}}
        print(f"{name} evaluation complete", flush=True)
    return counts, rows


def evaluate():
    features = {arm: feature_path(arm) for arm in RENDER_ARMS}
    counts, rows = evaluate_arms(features)
    data = {"scene": SCENE, "split": "val", "cells": EXPECTED, "queries": counts, "vision": "vgt",
            "checkpoint_source": str(CYCLE19_SOURCE.relative_to(JU)), "encoders": rows,
            "geometry": {arm: {"glb_sha256": sha(path.with_name("box_scene.glb")),
                               "schedule_sha256": sha(path.with_name(SCHEDULE_NAME))} for arm, path in features.items()},
            **grade_results(rows)}
    write_verified(RESULT, (json.dumps(data, indent=2) + "\n").encode())
    return data


def publish_board(label, *, cycle_label="Cycle 21b", cycle_filename=CYCLE_FILENAME, previous="QUEUED"):
    git(BOARD, "pull", "--rebase", "origin", "main")
    card, usage = BOARD / "fallback/n1-k.md", BOARD / "usage/n1-k.txt"
    lines = card.read_text().splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.startswith(f"**{cycle_label} {previous}"):
            lines[i] = f"**{cycle_label} {label}.** See `/root/research_guide/cycles/{cycle_filename}`.\n"
            write_verified(card, "".join(lines).encode())
            break
    prior = usage.read_text().strip().split(f" CPU {cycle_label}", 1)[0]
    if "] " in prior:
        prior = f"[{datetime.now(KST):%Y-%m-%d %H:%M} KST] " + prior.split("] ", 1)[1]
    write_verified(usage, f"{prior} CPU {cycle_label} {label}.\n".encode())
    paths = ("fallback/n1-k.md", "usage/n1-k.txt")
    changed = git(BOARD, "diff", "--name-only", "--", *paths, capture_output=True).stdout.strip().splitlines()
    if changed:
        git(BOARD, "-c", "user.name=n1-k", "-c", "user.email=branden.c.w.kang@gmail.com",
            "commit", "--only", "-m", f"n1-k: {cycle_label.lower()} terminal status", "--", *changed)
        try:
            git(BOARD, "push", "origin", "main")
        except subprocess.CalledProcessError:
            git(BOARD, "pull", "--rebase", "origin", "main")
            git(BOARD, "push", "origin", "main")


def finalize():
    data = read_json(RESULT) if RESULT.exists() else evaluate()
    gates = grade_results(data["encoders"])
    if data["scene"] != SCENE or any(data[key] != value for key, value in gates.items()):
        raise ValueError("Cycle 21b report disagrees with its preregistration")
    rows = data["encoders"]
    primary = rows["colleague"]
    decision, grade = data["decision"], data["win_grade"]
    lines = ["| Encoder | w | Acoustic FP / A / C / furnished (%) | A acoustic Δ pt [95% CI] | A / C recovery | A fused Δ pt [95% CI] |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, row in rows.items():
        acoustic = row["A"]["acoustic"]
        fused = row["A"]["fused"]
        levels = [acoustic["floorplan"], *(row[key]["acoustic"]["furnished"] for key in ("A", "C", "ceiling"))]
        lines.append(f"| {name} | {row['fixed_floorplan_weight']:.2f} | {' / '.join(f'{100*x:.2f}' for x in levels)} | "
                     f"{signed(acoustic['delta'])} {interval(acoustic['paired_query_ci95'])} | "
                     f"{100*row['recovery_A']:.1f}% / {100*row['recovery_C']:.1f}% | "
                     f"{signed(fused['delta'])} {interval(fused['paired_query_ci95'])} |")
    lines.extend(("", "| Seed summary | Acoustic Δ mean / sample SD (pt) | Fused Δ mean / sample SD (pt) |", "|---|---:|---:|"))
    for grouping, metrics in data["statistics"].items():
        values = [f"{signed(metric['mean_delta'])} / {100*metric['sample_sd']:.2f}" for metric in metrics.values()]
        lines.append(f"| {grouping} | {' | '.join(values)} |")
    body = "\n".join(lines) + f"""

- 배운 점은 동료 encoder 기준 A가 furnished acoustic gain의 {100*primary['recovery_A']:.1f}%, C가 {100*primary['recovery_C']:.1f}%를 회복했다는 것이다.
- 반증 및 판정은 **{decision} / WIN {grade}**이다. Cycle 19의 floorplan과 furnished 결과를 재현한 뒤 고정 weight로 비교했다.
- 남은 불확실성은 다른 scene 재현 여부와 실제 가구 심볼의 배치·크기 오차다. 이 실험은 native scene에서 가져온 footprint와 높이를 쓰는 oracle이다.
- 투자 판정은 **{decision}**이다. Go인 경우 두 다른 pilot scene의 box bank와 단일 높이 B를 평가할 근거가 생긴다. JSON에 각 bank의 paired CI 및 twin 역대조를 남긴다."""
    close_report("cycle21b", grade, f"Cycle 21b box acoustic recovery {100*primary['recovery_A']:.1f}%, {decision}",
                 body, [(RESULT, RESULT.name)])
    if decision == "Go" and grade == 2:
        git(REPO, "push", "origin", "ju/geom-acoustic")
    publish_board(f"complete ({decision} / WIN {grade})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-inputs", action="store_true")
    action.add_argument("--finalize", action="store_true")
    action.add_argument("--failed-stage")
    args = parser.parse_args()
    if args.check_inputs:
        queries, _, records = evaluation_inputs()
        print(f"{EXPECTED} cells, {queries} aligned queries, {len(records)} hashes match Cycle 19")
        for arm in RENDER_ARMS:
            _, _, _, stats, tasks = task_plan(arm)
            print(f"{arm}: {stats['glb_sha256']} in {len(tasks)} chunks")
    elif args.failed_stage:
        close_report("cycle21b", 0, "Cycle 21b 실행 미완료", f"`{args.failed_stage}` 단계 실패. 판정을 보류한다.", [])
        publish_board(f"interrupted ({args.failed_stage})")
    else:
        finalize()


if __name__ == "__main__":
    main()
