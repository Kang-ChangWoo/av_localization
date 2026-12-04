#!/usr/bin/env python3
"""Evaluate and close the fixed three-scene furnished-bank replication."""
from __future__ import annotations

import argparse
import json
import subprocess

import numpy as np

from common import OUT, paired_ci
from finish_hssd_followup import (
    BOARD, CYCLE_IDS, MIRROR, REPO, TRAILER, close_report, git, interval, signed, write_verified,
)
from furnished_bank_eval import TWIN_CKPT, build_features, checked_paths
from lite_fused_eval import W, get_model, ok_grid, scene_lite_matrices
from render_furnished_bank import PILOT_CELLS, SCENE, SCHEDULE_NAME, read_json, scene_paths, sha

SCENES = tuple(PILOT_CELLS)
NEW_SCENES = tuple(scene for scene in SCENES if scene != SCENE)
RESULT = OUT / "furnished_bank_cycle19.json"
BANK_DIR = OUT / "furnished_bank"
CHECKPOINTS = {"colleague": "colleague", "twin_s0_ep4": str(TWIN_CKPT)}


def prepare_features():
    hashes = {}
    queries = {}
    for scene in SCENES:
        inputs = scene_paths(scene)
        rir_paths = checked_paths(scene)
        count = PILOT_CELLS[scene]
        status = read_json(inputs.dest / "run/status.json")
        if status["status"] != "complete" or status["records_written"] + status["records_verified_existing"] != count:
            raise ValueError(f"Incomplete verified render for {scene}")
        if len(rir_paths) != count or not all(path.is_file() for path in rir_paths):
            raise ValueError(f"Preregistered RIR files are missing for {scene}")
        schedule = inputs.dest / SCHEDULE_NAME
        digest = sha(schedule)
        with np.load(inputs.lite.with_name(f"{scene}_vgt.npz")) as vis:
            if not vis["valid"].all():
                raise ValueError(f"GT-depth proxy is missing preregistered queries for {scene}")
            queries[scene] = len(vis["valid"])
        features = inputs.dest / "bank_features.npz"
        if features.is_file():
            with np.load(features) as bank:
                if "schedule_sha256" in bank:
                    cached_hash = str(bank["schedule_sha256"].item())
                elif scene == SCENE:
                    cached_hash = read_json(inputs.dest / "eval.json")["render_schedule_sha256"]
                else:
                    raise ValueError(f"Missing feature-cache render provenance for {scene}")
                if cached_hash != digest or len(bank["xyz"]) != count:
                    raise ValueError(f"Stale furnished-bank features for {scene}")
        else:
            build_features(rir_paths, workers=8, scene=scene)
        hashes[scene] = digest
    return hashes, queries


def paired(floorplan, furnished):
    if floorplan.shape != furnished.shape or len(floorplan) == 0:
        raise ValueError("Expected nonempty aligned paired query successes")
    return {
        "floorplan": float(floorplan.mean()),
        "furnished": float(furnished.mean()),
        "delta": float(np.mean(furnished.astype(float) - floorplan)),
        "paired_query_ci95": paired_ci(furnished, floorplan),
    }


def score_bank(model, scene, twins, bank_dir, query_count):
    scores, vision, xy, truth, twin_scores = scene_lite_matrices(
        model, scene, bank_dir=bank_dir, twin_features=twins)
    if len(truth) != query_count or not np.isfinite(vision).all():
        raise ValueError(f"Missing paired queries or nonfinite GT scores for {scene}")
    best_twin_cells = twin_scores.reshape(len(truth), -1).argmax(axis=1) // 6
    reverse = np.linalg.norm(xy[best_twin_cells] - truth, axis=1) <= 1.0
    return ok_grid(scores, vision, xy, truth), reverse


def score_encoder(checkpoint, query_counts):
    model = get_model(checkpoint)
    banks = {}
    for scene in SCENES:
        with np.load(OUT / "twin_pairs_feat/val" / f"{scene}.npz") as source:
            twins = tuple(source[f"{key}_t"].astype(np.float16) for key in ("E", "C", "N"))
        floor, reverse_floor = score_bank(model, scene, twins, None, query_counts[scene])
        furnished, reverse_furnished = score_bank(model, scene, twins, BANK_DIR, query_counts[scene])
        banks[scene] = floor, furnished, reverse_floor, reverse_furnished

    floor_macro_grid = np.mean([floor.mean(0) for floor, _, _, _ in banks.values()], axis=0)
    weight = 1 + int(np.argmax(floor_macro_grid[1:-1]))
    per_scene = {}
    pairs = {"acoustic": [], "fused": [], "twin_acoustic": []}
    for scene, (floor, furnished, rev_floor, rev_furnished) in banks.items():
        comparison = {"acoustic": (floor[:, -1], furnished[:, -1]),
                      "fused": (floor[:, weight], furnished[:, weight]),
                      "twin_acoustic": (rev_floor, rev_furnished)}
        per_scene[scene] = {"queries": len(floor)}
        for metric, (base, oracle) in comparison.items():
            pairs[metric].append((base, oracle))
            per_scene[scene][metric] = paired(base, oracle)
    pooled = {metric: paired(*(np.concatenate(arms) for arms in zip(*values))) for metric, values in pairs.items()}
    macro = {arm: float(np.mean([per_scene[scene]["fused"][arm] for scene in SCENES]))
             for arm in ("floorplan", "furnished", "delta")}
    return {"floorplan_selected_fusion_weight": float(W[weight]), "per_scene": per_scene,
            "query_pooled": pooled, "scene_macro_fused": macro}


def gates(encoders):
    primary = encoders["colleague"]
    per = primary["per_scene"]
    return {
        "acoustic_scenes_at_least_10pt": sum(per[s]["acoustic"]["delta"] >= .10 for s in SCENES),
        "fused_positive_scenes": sum(per[s]["fused"]["delta"] > 0 for s in SCENES),
        "fused_macro_positive": primary["scene_macro_fused"]["delta"] > 0,
        "reverse_control_negative_on_every_scene": all(
            row["per_scene"][s]["twin_acoustic"]["delta"] < 0 for row in encoders.values() for s in SCENES),
    }


def passed(gate):
    return (gate["acoustic_scenes_at_least_10pt"] == len(SCENES)
            and gate["fused_positive_scenes"] == len(SCENES)
            and gate["fused_macro_positive"] and gate["reverse_control_negative_on_every_scene"])


def evaluate():
    hashes, query_counts = prepare_features()
    encoders = {}
    for name, checkpoint in CHECKPOINTS.items():
        encoders[name] = score_encoder(checkpoint, query_counts)
        print(f"Finished Cycle 19 evaluator for {name}", flush=True)
    gate = gates(encoders)
    data = {"split": "val", "scene_ids": list(SCENES), "n_replication_scenes": len(SCENES),
            "cells": PILOT_CELLS, "queries": query_counts, "render_schedule_sha256": hashes,
            "primary_encoder": "colleague", "vision": "vgt", "encoders": encoders,
            "gates": gate, "decision": "Go" if passed(gate) else "Else"}
    write_verified(RESULT, (json.dumps(data, indent=2) + "\n").encode())
    return data


def line_metrics(metrics):
    a, f, t = (metrics[key] for key in ("acoustic", "fused", "twin_acoustic"))
    return (f"{100*a['floorplan']:.2f} → {100*a['furnished']:.2f} | {signed(a['delta'])} {interval(a['paired_query_ci95'])} | "
            f"{100*f['floorplan']:.2f} → {100*f['furnished']:.2f} | {signed(f['delta'])} {interval(f['paired_query_ci95'])} | "
            f"{signed(t['delta'])} {interval(t['paired_query_ci95'])}")


def report(data):
    gate = gates(data["encoders"])
    go = passed(gate)
    decision = "Go" if go else "Else"
    if (data["scene_ids"] != list(SCENES) or data["n_replication_scenes"] != 3
            or gate != data["gates"] or data["decision"] != decision):
        raise ValueError("Cycle 19 results disagree with the preregistered decision")
    table = [
        "| Encoder | Scene | Acoustic R@1m % | Acoustic Δ pt [95% CI] | Fused R@1m % | Fused Δ pt [95% CI] | Reverse control Δ pt [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    weights = []
    for name, rows in data["encoders"].items():
        for scene, metrics in rows["per_scene"].items():
            table.append(f"| {name} | {scene} | {line_metrics(metrics)} |")
        table.append(f"| {name} | Query-pooled | {line_metrics(rows['query_pooled'])} |")
        macro = rows["scene_macro_fused"]
        weights.append(f"`{name}` w={rows['floorplan_selected_fusion_weight']:.2f}, 3-scene macro fused "
                       f"{100 * macro['floorplan']:.2f} → {100 * macro['furnished']:.2f}% ({signed(macro['delta'])} pt)")
    summary = (f"주판정 acoustic ≥ +10 pt {gate['acoustic_scenes_at_least_10pt']}/3, "
               f"fused 양수 {gate['fused_positive_scenes']}/3")
    primary = data["encoders"]["colleague"]
    scene_deltas = np.array([primary["per_scene"][s]["fused"]["delta"] for s in SCENES])
    fused_mean, fused_sd = scene_deltas.mean(), scene_deltas.std(ddof=1)
    grade = 2 if go and fused_mean > fused_sd else 1
    reverse = "모든 scene에서 예상대로 감소했다" if gate["reverse_control_negative_on_every_scene"] else "한 개 이상의 scene/encoder에서 예상 방향을 재현하지 못했다"
    body = "\n".join(table) + f"""

floorplan에서 고정한 fused weight와 macro 결과는 {" / ".join(weights)}다. 표의 pooled CI는 묶은 질의 bootstrap이다.

- 최초 detached 평가는 기본 extractor가 6,151 samples 미만인 RIR 두 개를 거부해 종료됐다. 동료 체크포인트의 학습 설정 `energy_complex_zero_tail_v2`로 평가해 원본 RIR과 고정 셀을 모두 보존했다.
- 배운 점은 {summary}이다. 복제 단위는 사전 고정한 세 scene이다.
- 음성 대조의 twin query 성능은 furnished bank에서 {reverse}.
- 남은 불확실성은 새로운 test scene, 예측 depth와의 fused 성능, native stage 차이의 기여다. Test-time floorplan에 가구 형상이 필요하므로 검증 oracle로 해석한다.
- 투자 판정은 **{decision} / WIN {grade}**이다. 주지표 fused의 세 scene 평균은 {signed(fused_mean)} pt, scene 간 표본 SD는 {100 * fused_sd:.2f} pt이다."""
    close_report("cycle19", grade, f"Cycle 19 furnished bank {summary}, {decision}", body, [(RESULT, RESULT.name)])
    return grade


def publish_win2(data):
    report_file = MIRROR / "cycles" / f"av_localization_ju_hssd_20261204_{CYCLE_IDS['cycle19']}.md"
    if any(path.stat().st_size > 5_000_000 for path in (report_file, MIRROR / "results" / RESULT.name)):
        raise ValueError("Cycle 19 report or result exceeds the 5 MB publication limit")
    report_name = "REPORT_hssd_cycles_20261204.md"
    consolidated, mirror = OUT / report_name, MIRROR / report_name
    old = consolidated.read_text()
    if mirror.read_text() != old:
        raise ValueError("Consolidated report and mirror differ")
    primary = data["encoders"]["colleague"]["scene_macro_fused"]
    headline = (f"WIN: 2 | HSSD 가구 포함 bank 3/3 scene 재현, GT-depth fused {signed(primary['delta'])} pt | "
                f"src: av_localization/experiments/ju_geom/results/{RESULT.name}")
    _, _, body = old.partition("\n")
    body = body.replace(
        "Cycle 19에서 재현성과 fused 효과를 확인 중이다.",
        f"Cycle 19에서 세 val scene의 acoustic 기준을 모두 통과했고 GT-depth fused macro가 {signed(primary['delta'])} pt 올랐다.",
    ).replace("scene 간 재현, GT-depth 융합 효과, 예측 depth", "추가 scene에서의 재현, 예측 depth")
    content = (headline + "\n" + body).encode()
    if content != old.encode():
        write_verified(consolidated, content)
        write_verified(mirror, content)
        path = str(mirror.relative_to(REPO))
        git(REPO, "diff", "--check", "--", path)
        git(REPO, "-c", "user.name=Claude (ju session)", "-c", "user.email=branden.c.w.kang@gmail.com",
            "commit", "--only", "-m", "ju_geom: record Cycle 19 WIN 2 in consolidated report", "-m", TRAILER, "--", path)
    git(REPO, "push", "origin", "ju/geom-acoustic")
    publish_board("evaluated (Go / WIN 2)")


def publish_board(decision):
    git(BOARD, "pull", "--rebase", "origin", "main")
    paths = []
    usage = BOARD / "usage/n1-k.txt"
    old_usage = usage.read_text()
    if " CPU Cycle 19 active " in old_usage:
        updated = old_usage.split(" CPU Cycle 19", 1)[0].rstrip() + f" CPU Cycle 19 {decision}.\n"
        write_verified(usage, updated.encode())
        paths.append("usage/n1-k.txt")
    card = BOARD / "fallback/n1-k.md"
    old_card = card.read_text()
    lines = old_card.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.startswith("**Cycle 19 RUNNING since "):
            _, _, remainder = line.partition(".** ")
            lines[index] = f"**Cycle 19 {decision}.** {remainder}"
            write_verified(card, "".join(lines).encode())
            paths.append("fallback/n1-k.md")
            break
    if paths:
        git(BOARD, "-c", "user.name=n1-k", "-c", "user.email=branden.c.w.kang@gmail.com",
            "commit", "--only", "-m", "n1-k: cycle 19 terminal status", "--", *paths)
        try:
            git(BOARD, "push", "origin", "main")
        except subprocess.CalledProcessError:
            git(BOARD, "pull", "--rebase", "origin", "main")
            git(BOARD, "push", "origin", "main")


def finalize():
    codes = {scene: int((scene_paths(scene).dest / "render.exit").read_text()) for scene in NEW_SCENES}
    if any(codes.values()):
        close_report("cycle19", 0, "Cycle 19 렌더 미완료, 판정 보류",
                     f"렌더의 종료 코드는 `{codes}`이다. 고정된 셀을 전부 검증하지 못해 fused 및 acoustic 판정을 보류한다.", [])
        return
    data = read_json(RESULT) if RESULT.exists() else evaluate()
    print(json.dumps(data, indent=2), flush=True)
    if report(data) == 2:
        publish_win2(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs", action="store_true", help="Verify paired path and query contracts without running models.")
    mode.add_argument("--finalize", action="store_true", help="Evaluate the completed render chain, report, and apply the preregistered push gate.")
    args = parser.parse_args()
    if args.check_inputs:
        for scene in SCENES:
            print(f"{scene}: {len(checked_paths(scene))} aligned lite-bank cell paths")
    else:
        finalize()


if __name__ == "__main__":
    main()
