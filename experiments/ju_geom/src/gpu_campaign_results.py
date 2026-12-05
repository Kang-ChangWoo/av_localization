#!/usr/bin/env python3
"""Score individual campaign seeds with the frozen evaluators and update cycle reports."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json

import numpy as np
import torch

from common import OUT, paired_ci, save_npz_atomic, scene_ids
from eval_colleague_ckpt import get_model
from finish_hssd_followup import CYCLES, MIRROR, REPO, git, write_verified
from furnished_encoder_cycle26 import (
    BANK_DIR, CYCLE20, SCENE, SEEDS, archived_metrics, classify, compare, evaluation_inputs,
    furnished_features, hits, pilot_inputs, sha, training_checkpoint, checkpoint_name,
)

CYCLE_PREFIX = "av_localization_ju_hssd_20261205"
TIMES = {"26": "1210", "26b": "1400", "28": "1410"}
FILENAMES = {"26": "furnished_encoder_cycle26.json", "26b": "furnished_encoder_cycle26b.json",
             "28": "furniture_descriptor_cycle28.json"}
PARTS = OUT / "campaign_metrics"


@contextmanager
def locked(name):
    PARTS.mkdir(exist_ok=True)
    with (PARTS / f"{name}.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def write_json(path, value):
    write_verified(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def read_json(path):
    return json.loads(path.read_text())


def floorplan_lite(model, control, seed):
    from lite_fused_eval import ok_grid, scene_lite
    from pairwise_lite import ci

    control_path = OUT / "lite_fused_perscene" / f"control_s{seed}_ep{4 if seed == 0 else 6}_cycle13ps.npz"
    with np.load(control_path) as baseline:
        results = {}
        for scene in sorted(scene_ids("val")):
            actual = ok_grid(*scene_lite(model, scene))[:, -1]
            expected = baseline[scene][:, -1]
            if actual.shape != expected.shape:
                raise ValueError(f"Cycle 13 control query count mismatch in {scene}")
            results[scene] = {"combined": float(actual.mean()), "control": float(expected.mean())}
    mean = float(np.mean([row["combined"] for row in results.values()]))
    reference = float(np.mean([row["control"] for row in results.values()]))
    delta = np.array([row["combined"] - row["control"] for row in results.values()])
    return {"r1": mean, "control_r1": reference, "control": control,
            "delta_vs_fixed_41p8": mean - .418, "delta_vs_control": float(delta.mean()),
            "scene_ci95_vs_control": list(ci(delta, np.random.default_rng(0))), "by_scene": results}


def score_acoustic(cycle, seed):
    torch.set_num_threads(8)
    queries, lite, checkpoints = evaluation_inputs()
    full = read_json(CYCLE20)["encoders"]
    cache, _, _, vision_sha = pilot_inputs(checkpoints)
    feature, schedule_sha = furnished_features()
    reference = archived_metrics(lite["colleague"]["per_scene"][SCENE], full["colleague"])
    frozen_path = PARTS / "colleague_hits.npz"
    with locked("colleague_hits"):
        if not frozen_path.exists():
            frozen = hits(get_model("colleague"), queries, cache, feature)
            save_npz_atomic(frozen_path, **frozen)
    with np.load(frozen_path) as arrays:
        frozen = {name: arrays[name] for name in reference}
    for name, values in frozen.items():
        np.testing.assert_allclose(values.mean(), reference[name], rtol=0, atol=1e-12)
    path = training_checkpoint(seed) if cycle == "26" else OUT / "colleague_ft" / f"combined_s{seed}" / "ep6.pt"
    mode = "furnished_pairs" if cycle == "26" else "combined"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if (checkpoint["epoch"], checkpoint["args"]["seed"], checkpoint["args"]["mode"]) != (6, seed, mode):
        raise ValueError(f"Wrong Cycle {cycle} checkpoint: {path}")
    control = checkpoint_name("control", seed)
    baseline = archived_metrics(lite[control]["per_scene"][SCENE], full[control])
    model = get_model(str(path))
    evaluated = hits(model, queries, cache, feature)
    metrics = {name: compare(values, frozen[name], baseline[name]) for name, values in evaluated.items()}
    history = read_json(path.with_name("history.json"))
    result = {"seed": seed, "checkpoint_sha256": sha(path), "control": checkpoints[control],
              "training_seconds_in_epochs": sum(row["seconds"] for row in history), "metrics": metrics,
              "queries": queries, "reference_colleague": reference, "furnished_schedule_sha256": schedule_sha,
              "vision_checkpoint_sha256": vision_sha}
    if cycle == "26b":
        result["floorplan_lite19"] = floorplan_lite(model, control, seed)
    save_npz_atomic(PARTS / f"{cycle}_s{seed}_hits.npz", **evaluated)
    return result


def sample_sd(values):
    return float(np.std(values, ddof=1))


def classify_cycle(cycle, seeds):
    if cycle == "26":
        decision, grade = classify(seeds)
        return decision, grade, {}
    if cycle == "26b":
        deltas = [row["furnished_lite_delta_vs_cycle26"] for row in seeds]
        passes = all(delta >= -.01 and row["floorplan_lite19"]["r1"] >= .408
                     for delta, row in zip(deltas, seeds, strict=True))
        grade = (2 if np.mean(deltas) > sample_sd(deltas) else 1) if passes else 0
        return ("Go" if passes else "Pivot"), grade, {"furnished_seed_sd": sample_sd(deltas)}
    means = [float(np.mean(row["r2"])) for row in seeds]
    mean = float(np.mean(means))
    baseline = max(float(np.mean(seeds[0][name])) for name in ("train_mean_r2", "depth_ridge_r2"))
    gains = np.array(means) - baseline
    decision = "Go" if mean >= .4 else ("Kill" if mean < .15 else "Pivot")
    grade = (2 if gains.mean() > sample_sd(gains) else 1) if decision == "Go" else 0
    return decision, grade, {"mean_r2": mean, "seed_sd_r2": sample_sd(means),
                             "strongest_baseline_mean_r2": baseline,
                             "mean_r2_per_dimension": dict(zip(seeds[0]["targets"], np.mean([r["r2"] for r in seeds], axis=0)))}


def report_lines(cycle, seeds):
    if cycle == "28":
        columns = ["| Seed | Mean R² | Train-mean R² | Depth ridge R² |", "|---|---:|---:|---:|"]
        for row in seeds:
            columns.append(f"| {row['seed']} | {np.mean(row['r2']):.4f} | {np.mean(row['train_mean_r2']):.4f} | {np.mean(row['depth_ridge_r2']):.4f} |")
        if seeds:
            columns.extend(["", "| Dimension | " + " | ".join(f"Seed {r['seed']}" for r in seeds) + " |",
                            "|---|" + "---:|" * len(seeds)])
            for i, name in enumerate(seeds[0]["targets"]):
                columns.append(f"| {name} | " + " | ".join(f"{r['r2'][i]:.4f}" for r in seeds) + " |")
        return columns

    columns = ["| Seed | Lite furnished % | Lite floorplan pilot % | Full floorplan % | Full furnished % | Full furnished fused w=.15 % |" +
               (" Floorplan lite19 macro % | Δ vs Cycle 26 furnished pt |" if cycle == "26b" else ""),
               "|---|---:|---:|---:|---:|---:|" + ("---:|---:|" if cycle == "26b" else "")]
    for row in seeds:
        values = row["metrics"]
        keys = ("lite_furnished_acoustic", "lite_fp_acoustic", "full_fp_acoustic",
                "full_furnished_acoustic", "full_furnished_fused_w015")
        line = f"| {row['seed']} | " + " | ".join(f"{100 * values[key]['r1']:.2f}" for key in keys) + " |"
        if cycle == "26b":
            delta = row.get("furnished_lite_delta_vs_cycle26")
            line += f" {100 * row['floorplan_lite19']['r1']:.2f} | " + ("대기" if delta is None else f"{100 * delta:+.2f}") + " |"
        columns.append(line)
    return columns


def update(cycle):
    seed_files = [PARTS / f"{cycle}_s{seed}.json" for seed in SEEDS]
    rows = [read_json(path) for path in seed_files if path.exists()]
    if not rows:
        return
    if cycle == "26b":
        for row in rows:
            seed = row["seed"]
            modes = (PARTS / f"{c}_s{seed}_hits.npz" for c in ("26", "26b"))
            furnished, combined = modes
            if furnished.exists() and combined.exists():
                with np.load(furnished) as a, np.load(combined) as b:
                    source = a["lite_furnished_acoustic"]
                    actual = b["lite_furnished_acoustic"]
                    row["furnished_lite_delta_vs_cycle26"] = float(actual.mean() - source.mean())
                    row["furnished_lite_ci95_vs_cycle26"] = paired_ci(actual, source)
    ready = len(rows) == 3 and (cycle != "26b" or all("furnished_lite_delta_vs_cycle26" in row for row in rows))
    decision, grade, details = classify_cycle(cycle, rows) if ready else ("Pending", 0, {})
    result = {"cycle": cycle, "split": "val", "seeds": rows, "decision": decision, "win_grade": grade, **details}
    filename = FILENAMES[cycle]
    write_json(OUT / filename, result)
    canonical = CYCLES / f"{CYCLE_PREFIX}_{TIMES[cycle]}.md"
    archive = MIRROR / "cycles" / canonical.name
    summary = f"Cycle {cycle} {decision} ({len(rows)}/3 seed 평가)"
    if cycle == "28" and ready:
        summary += f" | mean R² {details['mean_r2']:.4f}"
    title = f"WIN: {grade} | {summary} | src: outputs/hssd_research/{filename}\n"
    marker = "\n## 캠페인 평가 결과\n"
    original = canonical.read_text().partition(marker)[0].partition("\n")[2].rstrip()
    lines = report_lines(cycle, rows)
    if ready:
        conclusion = {
            "26": "furnished 단독 학습의 관측 이득과 floorplan 손실을 최초 등록 기준으로 판정했다. Furnished 평가는 한 val 장면의 oracle bank에 한정된다.",
            "26b": "두 bank의 동시 성능 보존 여부를 평가했다. Furnished 비교는 한 val 장면, floorplan 비교는 19개 장면 macro 평균이다.",
            "28": "세 seed와 19개 val 장면을 평가했다. 이 결과의 depth40은 정렬된 GT proxy다.",
        }
        lines.extend(["", f"판정은 **{decision} / WIN {grade}**이다. {conclusion[cycle]}"])
    else:
        lines.extend(["", "사전등록 판정에 필요한 평가가 아직 남아 있다."])
    document = (title + original + "\n" + marker + "\n" + "\n".join(lines) + "\n").encode()
    write_verified(canonical, document)
    write_verified(archive, document)
    stored = MIRROR / "results" / filename
    write_verified(stored, (OUT / filename).read_bytes())
    paths = [str(path.relative_to(REPO)) for path in (archive, stored)]
    if git(REPO, "diff", "--", *paths, capture_output=True).stdout or not git(
        REPO, "ls-files", "--", paths[1], capture_output=True
    ).stdout:
        git(REPO, "add", "--", *paths)
        git(REPO, "-c", "user.name=Kang-ChangWoo", "-c", "user.email=74455692+Kang-ChangWoo@users.noreply.github.com",
            "commit", "--only", "-m", f"ju_geom: record Cycle {cycle} {decision} ({len(rows)}/3)", "--", *paths)
    print(title.strip(), flush=True)
    if ready:
        from gpu_campaign_publish import publish
        publish(cycle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "update"))
    parser.add_argument("cycle", choices=tuple(TIMES))
    parser.add_argument("seed", nargs="?", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.action == "score":
        if args.seed is None:
            parser.error("score requires a seed")
        PARTS.mkdir(exist_ok=True)
        part = PARTS / f"{args.cycle}_s{args.seed}.json"
        if not part.exists():
            value = (read_json(OUT / "descriptor_cycle28" / f"seed{args.seed}.json")
                     if args.cycle == "28" else score_acoustic(args.cycle, args.seed))
            write_json(part, value)
    with locked("reports"):
        update(args.cycle)
        if args.cycle == "26":
            update("26b")


if __name__ == "__main__":
    main()
