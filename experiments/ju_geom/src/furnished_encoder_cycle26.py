#!/usr/bin/env python3
"""Judge furnished-pair training against Cycle 19/20's frozen banks and controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from box_bank_cycle21b import evaluation_inputs
from common import OUT
from eval_colleague_ckpt import W, enc, get_model
from finish_hssd_followup import MIRROR, REPO, TRAILER, close_report, git, interval, signed, write_verified
from furnished_bank_cycle19 import BANK_DIR, score_bank
from furnished_bank_cycle20 import FLOOR, RESULT as CYCLE20, TWINS, checkpoint_name, embed_full, furnished_features, pilot_inputs, successes
from render_furnished_bank import SCENE, read_json, sha

RESULT = OUT / "furnished_encoder_cycle26.json"
SEEDS = (0, 1, 2)
W15 = np.flatnonzero(W == .15).item()


def training_checkpoint(seed):
    return OUT / "colleague_ft" / f"furnished_pairs_s{seed}" / "ep6.pt"


def hits(model, queries, cache, furnished_full):
    with np.load(TWINS) as q:
        obs = enc(model, *(q[f"{key}_o"] for key in "ECN"))
        twins = tuple(q[f"{key}_t"] for key in "ECN")
    twin = enc(model, *twins)
    lite_floor, _ = score_bank(model, SCENE, twins, None, queries)
    lite_furnished, _ = score_bank(model, SCENE, twins, BANK_DIR, queries)
    full_floor, _ = successes(embed_full(model, FLOOR, tuple("ECN")), obs, twin, cache)
    full_furnished, _ = successes(embed_full(model, furnished_full, ("energy", "coherence", "envelope")), obs, twin, cache)
    return {"lite_fp_acoustic": lite_floor[:, -1], "lite_furnished_acoustic": lite_furnished[:, -1],
            "full_fp_acoustic": full_floor[:, -1], "full_furnished_acoustic": full_furnished[:, -1],
            "full_fp_fused_w015": full_floor[:, W15], "full_furnished_fused_w015": full_furnished[:, W15]}


def archived_metrics(lite, full):
    return {"lite_fp_acoustic": lite["acoustic"]["floorplan"], "lite_furnished_acoustic": lite["acoustic"]["furnished"],
            "full_fp_acoustic": full["acoustic"]["floorplan"], "full_furnished_acoustic": full["acoustic"]["furnished"],
            "full_fp_fused_w015": full["fused_at_w015"]["floorplan"], "full_furnished_fused_w015": full["fused_at_w015"]["furnished"]}


def compare(actual, frozen, control_r1):
    from common import paired_ci
    rate = float(actual.mean())
    return {"r1": rate, "delta_vs_colleague": float((actual.astype(float) - frozen).mean()),
            "paired_query_ci95_vs_colleague": paired_ci(actual, frozen),
            "cycle13_control_r1": control_r1, "delta_vs_cycle13_control": rate - control_r1}


def classify(rows):
    lite = [row["metrics"]["lite_furnished_acoustic"] for row in rows]
    floor = [row["metrics"]["lite_fp_acoustic"] for row in rows]
    mean = float(np.mean([r["delta_vs_colleague"] for r in lite]))
    if mean <= 0:
        return "Kill", 0
    if not all(r["delta_vs_colleague"] >= .03 and r["paired_query_ci95_vs_colleague"][0] > 0
               and fp["delta_vs_colleague"] >= -.03 for r, fp in zip(lite, floor, strict=True)):
        return "Unknown", 0
    fused = [row["metrics"]["full_furnished_fused_w015"] for row in rows]
    deltas = [r["delta_vs_colleague"] for r in fused]
    robust = all(r["paired_query_ci95_vs_colleague"][0] > 0 for r in fused) and np.mean(deltas) > np.std(deltas, ddof=1)
    return "Go", 2 if robust else 1


def evaluate():
    torch.set_num_threads(8)
    queries, lite, checkpoints = evaluation_inputs()
    full = read_json(CYCLE20)["encoders"]
    cache, _, _, vision_sha = pilot_inputs(checkpoints)
    feature, schedule_sha = furnished_features()
    frozen = hits(get_model("colleague"), queries, cache, feature)
    reference = archived_metrics(lite["colleague"]["per_scene"][SCENE], full["colleague"])
    for name, values in frozen.items():
        np.testing.assert_allclose(values.mean(), reference[name], rtol=0, atol=1e-12)
    rows = []
    for seed in SEEDS:
        path = training_checkpoint(seed)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt["epoch"] != 6 or ckpt["args"]["seed"] != seed or ckpt["args"]["mode"] != "furnished_pairs":
            raise ValueError(f"Wrong Cycle 26 checkpoint: {path}")
        control = checkpoint_name("control", seed)
        baseline = archived_metrics(lite[control]["per_scene"][SCENE], full[control])
        evaluated = hits(get_model(str(path)), queries, cache, feature)
        metrics = {name: compare(values, frozen[name], baseline[name]) for name, values in evaluated.items()}
        history = read_json(path.with_name("history.json"))
        rows.append({"seed": seed, "checkpoint_sha256": sha(path), "control": checkpoints[control],
                     "training_seconds_in_epochs": sum(r["seconds"] for r in history), "metrics": metrics})
        print(f"Cycle 26 seed {seed} evaluated", flush=True)
    decision, grade = classify(rows)
    data = {"scene_id": SCENE, "split": "val", "queries": queries, "reference_colleague": reference, "seeds": rows,
            "furnished_schedule_sha256": schedule_sha, "vision_checkpoint_sha256": vision_sha, "decision": decision, "win_grade": grade}
    write_verified(RESULT, (json.dumps(data, indent=2) + "\n").encode())
    return data


def publish_grade_two():
    branch = "ju/geom-acoustic"
    git(REPO, "fetch", "origin", f"refs/heads/{branch}")
    paths = [MIRROR / "cycles/av_localization_ju_hssd_20261205_1210.md", MIRROR / "results" / RESULT.name]
    with tempfile.TemporaryDirectory(dir="/root/local1/changwoo/av_localization_ju", prefix="cycle26-publish-") as tmp:
        checkout = Path(tmp) / "checkout"
        git(REPO, "worktree", "add", "--quiet", "--detach", str(checkout), "FETCH_HEAD")
        try:
            relative = [str(path.relative_to(REPO)) for path in paths]
            for source, destination in zip(paths, relative, strict=True):
                shutil.copyfile(source, checkout / destination)
            git(checkout, "add", "--", *relative)
            staged = git(checkout, "diff", "--cached", "--name-only", "--", *relative, capture_output=True).stdout
            if staged:
                git(checkout, "diff", "--cached", "--check", "--", *relative)
                git(checkout, "-c", "user.name=Claude (ju session)", "-c", "user.email=branden.c.w.kang@gmail.com",
                    "commit", "--only", "-m", "ju_geom: publish Cycle 26 WIN 2 report", "-m", TRAILER, "--", *relative)
                git(checkout, "push", "origin", f"HEAD:refs/heads/{branch}")
        finally:
            git(REPO, "worktree", "remove", str(checkout))


def finalize():
    data = read_json(RESULT) if RESULT.exists() else evaluate()
    decision, grade = classify(data["seeds"])
    if (data["decision"], data["win_grade"]) != (decision, grade):
        raise ValueError("Cycle 26 results disagree with preregistration")
    lines = ["| Seed | Bank/metric | Furnished-trained % | Cycle 13 control % | Δ vs colleague pt [95% CI] |",
             "|---|---|---:|---:|---:|"]
    for row in data["seeds"]:
        for metric, val in row["metrics"].items():
            lines.append(f"| {row['seed']} | {metric} | {100*val['r1']:.2f} | {100*val['cycle13_control_r1']:.2f} | "
                         f"{signed(val['delta_vs_colleague'])} {interval(val['paired_query_ci95_vs_colleague'])} |")
    delta = float(np.mean([r["metrics"]["lite_furnished_acoustic"]["delta_vs_colleague"] for r in data["seeds"]]))
    body = "\n".join(lines) + f"""

- 배운 점은 동료 대비 lite furnished acoustic의 세 seed 평균이 {signed(delta)} pt라는 것이다.
- 사전등록 판정은 **{decision} / WIN {grade}**이다. 값은 같은 validation query에서 계산했으며, 계측 기준과 CI를 JSON에 기록했다.
- 남은 불확실성은 한 scene에서 다른 scene으로의 전이와 positive 확보용 batch 구성이 기존 control과 달랐다는 점이다. 이 비교는 furnished bank에 가구 형상이 있는 oracle 조건이다.
- 투자 판정은 **{decision}**이다."""
    close_report("cycle26", grade, f"Cycle 26 furnished-pair lite acoustic {signed(delta)} pt, {decision}", body,
                 [(RESULT, RESULT.name)])
    if grade >= 2:
        publish_grade_two()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-stage")
    args = parser.parse_args()
    if args.failed_stage:
        close_report("cycle26", 0, "Cycle 26 평가 미완료", f"실패 또는 대기 종료 단계는 `{args.failed_stage}`다. 판정을 보류한다.", [])
    else:
        finalize()


if __name__ == "__main__":
    main()
