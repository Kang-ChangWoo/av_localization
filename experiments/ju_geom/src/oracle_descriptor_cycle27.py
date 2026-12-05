#!/usr/bin/env python3
"""Cycle 27. Learn a residual furnished-bank embedding from oracle AABB summaries."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import cache
import json
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve
import torch
from torch import nn
from torch.nn import functional as F
import trimesh

from build_box_scene import furnished_instances, render_asset, transform_vertices
from common import OUT, ROOT, paired_ci, save_npz_atomic, scene_ids
from eval_colleague_ckpt import enc, get_model, rolled
from finish_hssd_followup import MIRROR, close_report, interval, signed, write_verified
from furnished_bank_eval import checked_paths
from render_furnished_bank import SCENE, SOURCE, read_json, sha

SCENES = (SCENE, "102344457", "105515448_173104512")
ARMS = ("descriptor", "no_descriptor", "shuffled")
CLASSES = ("bed", "sofa", "table", "cabinet", "other")
MATCHES = (
    r"\b(?:bed|beds|bunk|bunks)\b", r"\b(?:sofa|sofas|couch|couches|loveseat|settee)\b",
    r"\b(?:table|tables|desk|desks)\b",
    r"\b(?:cabinet|cabinets|wardrobe|dresser|shelf|shelves|shelving|cupboard|bookcase|closet)\b",
)
RADII = (1.5, 3.0)
N_DESC, EPOCHS, BATCH, SEED = 35, 16, 512, 0
LOCAL = Path("/root/local1/changwoo/av_localization_ju/oracle_descriptor_cycle27")
FILENAME = "oracle_descriptor_cycle27.json"
REF = MIRROR / "results/furnished_bank_cycle19.json"


def category(text):
    text = re.sub(r"[_-]", " ", text.lower())
    return next((i for i, pattern in enumerate(MATCHES) if re.search(pattern, text)), 4)


@cache
def label_table():
    with (SOURCE / "semantics/objects.csv").open(newline="") as src:
        return {
            row["id"]: " ".join(row[key] or "" for key in ("main_category", "wnsynsetkey", "name"))
            for row in csv.DictReader(src)
        }


@cache
def asset_corners(template):
    asset = render_asset(template)
    bounds = trimesh.load_scene(asset, skip_materials=True).bounds
    if bounds is None or not np.isfinite(bounds).all():
        raise ValueError(f"Missing finite mesh bounds in {asset}")
    return trimesh.bounds.corners(bounds)


class SceneDescriptor:
    def __init__(self, scene):
        registry_path = ROOT / "RIR/Geometry" / scene / "furnished.scene_dataset_config.json"
        registry = read_json(registry_path)
        templates = registry["objects"]["paths"][".json"]
        registry["objects"]["paths"][".json"] = [str(registry_path.parent / item) for item in templates]
        instance = SOURCE / "scenes" / f"{scene}.scene_instance.json"
        placed, openings = furnished_instances(instance, registry)
        labels = label_table()
        boxes, classes, unknown = [], [], 0
        for _, name, obj, template in placed:
            label = labels.get(name.split("_part_")[0])
            unknown += label is None
            points = transform_vertices(asset_corners(template.resolve()), obj)
            boxes.append([points.min(axis=0), points.max(axis=0)])
            classes.append(category(label or ""))
        self.boxes = np.asarray(boxes).reshape(-1, 2, 3)
        self.classes = np.asarray(classes, dtype=int)
        self.stats = {
            "objects": len(placed), "openings_excluded": openings, "unlabeled_as_other": unknown,
            "class_counts": dict(zip(CLASSES, np.bincount(self.classes, minlength=len(CLASSES)).tolist())),
        }

        directory = ROOT / "2DFP" / scene
        meta = read_json(directory / "floorplan_metadata.json")
        if meta["map_spacing_m"] != 0.01 or meta["map_png_polarity"] != "255=free,0=blocked":
            raise ValueError(f"Unexpected floor raster in {directory}")
        bounds = meta["world_bounds_m"]
        self.origin = np.array([bounds["x_min"], bounds["z_min"]])
        with Image.open(directory / "map.png") as image:
            free = np.asarray(image.convert("L"))[::10, ::10] == 255
        occluded = np.zeros_like(free)
        for box in self.boxes:
            low = np.ceil((box[0, [0, 2]] - self.origin) * 10).astype(int)
            high = np.floor((box[1, [0, 2]] - self.origin) * 10).astype(int) + 1
            x0, z0 = np.clip(low, 0, free.shape[::-1])
            x1, z1 = np.clip(high, 0, free.shape[::-1])
            occluded[z0:z1, x0:x1] = True
        self.free_fraction = []
        for radius in RADII:
            width = round(radius * 10)
            axis = np.arange(-width, width + 1)
            disk = axis[:, None] ** 2 + axis[None, :] ** 2 <= width ** 2
            structural = np.rint(fftconvolve(free, disk, mode="same"))
            unoccupied = np.rint(fftconvolve(free & ~occluded, disk, mode="same"))
            self.free_fraction.append(np.divide(unoccupied, structural, out=np.zeros_like(structural),
                                                where=structural > 0))

    def at(self, xyz, yaw):
        xy = xyz[:, [0, 2]]
        cols, rows = np.rint((xy - self.origin) * 10).astype(int).T
        shape = self.free_fraction[0].shape
        if np.any((cols < 0) | (cols >= shape[1]) | (rows < 0) | (rows >= shape[0])):
            raise ValueError("Descriptor poses fall outside the registered floor raster")
        low, high = self.boxes[:, 0, :], self.boxes[:, 1, :]
        delta = np.maximum(low[None, :, [0, 2]] - xy[:, None], xy[:, None] - high[None, :, [0, 2]])
        distance = np.linalg.norm(np.maximum(delta, 0), axis=2)
        widths = high - low
        area, height = widths[:, 0] * widths[:, 2], widths[:, 1]
        parts = []
        for radius in RADII:
            for label in range(len(CLASSES)):
                keep = self.classes == label
                within = distance[:, keep] <= radius
                count = within.sum(axis=1)
                mean_height = (within * height[keep]).sum(axis=1) / np.maximum(count, 1)
                parts.extend([count, (within * area[keep]).sum(axis=1), mean_height])
        nearest = np.zeros((len(xyz), 3))
        if len(low):
            index = distance.argmin(axis=1)
            dx, dz = ((low + high)[index][:, [0, 2]] * 0.5 - xy).T
            # Positive-pairs manifest contract is +X at yaw zero, positive toward +Z.
            bearing = np.arctan2(dz, dx) - np.deg2rad(yaw)
            nearest = np.column_stack([distance[np.arange(len(xy)), index], np.sin(bearing), np.cos(bearing)])
        else:
            nearest[:, 0] = np.linalg.norm(shape) * 0.1
        result = np.column_stack([*parts, nearest, *(free[rows, cols] for free in self.free_fraction)])
        if result.shape != (len(xyz), N_DESC) or not np.isfinite(result).all():
            raise ValueError("Invalid descriptor array")
        return result.astype(np.float32)


def permute_rows(values, rng):
    # Permute by pose, preserving the full heading group in a lite bank.
    order = rng.permutation(len(values))
    return values[order]


def fit_input(teacher, cache_dir):
    scenes = sorted(scene_ids("train"))
    input_dir = OUT / "twin_pairs_feat/train_all"
    if len(scenes) != 116 or set(scenes) != {path.stem for path in input_dir.glob("*.npz")}:
        raise ValueError("Expected an exact match with the 116 train scenes")
    xs, ys, ds, ss = [], [], [], []
    counts = Counter()
    totals = Counter()
    rng = np.random.default_rng(1)
    start = time.monotonic()
    for i, scene in enumerate(scenes, start=1):
        cached = cache_dir / f"{scene}.npz"
        if not cached.is_file():
            geometry = SceneDescriptor(scene)
            with np.load(input_dir / f"{scene}.npz") as data:
                d = geometry.at(data["xyz"], data["yaw"])
                x, y = (enc(teacher, *(data[f"{key}_{role}"] for key in ("E", "C", "N")), bs=BATCH)
                        for role in ("t", "o"))
            save_npz_atomic(cached, x=x, y=y, d=d, stats=json.dumps(geometry.stats))
        with np.load(cached) as data:
            x, y, d = data["x"], data["y"], data["d"]
            stats = json.loads(str(data["stats"].item()))
        if x.shape != y.shape or len(x) != len(d):
            raise ValueError(f"Unpaired embeddings for scene {scene}")
        counts.update(stats["class_counts"])
        totals.update({key: stats[key] for key in ("objects", "openings_excluded", "unlabeled_as_other")})
        xs.append(x)
        ys.append(y)
        ds.append(d)
        ss.append(permute_rows(d, rng))
        if i % 5 == 0 or i in (1, len(scenes)):
            print(f"train cache {i}/{len(scenes)} {scene} elapsed={time.monotonic()-start:.0f}s", flush=True)
    d = np.concatenate(ds)
    summary = dict(totals, class_counts=dict(counts), scenes=len(scenes), **descriptor_stats(d))
    return np.concatenate(xs), np.concatenate(ys), d, np.concatenate(ss), summary


def descriptor_stats(d):
    grouped = d[..., :30].reshape(-1, len(RADII), len(CLASSES), 3)
    count_per_radius = grouped[..., 0].sum(axis=-1)
    return {
        "rows": int(np.prod(d.shape[:-1])), "dimensions": int(d.shape[-1]),
        "mean_nearby_objects": count_per_radius.mean(axis=0).tolist(),
        "median_nearest_distance_m": float(np.median(d[..., 30])),
        "mean_free_floor_fraction": d[..., -2:].reshape(-1, 2).mean(axis=0).tolist(),
    }


class Adapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width + N_DESC, 128), nn.GELU(), nn.Linear(128, width))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, d):
        return F.normalize(x + self.net(torch.cat((x, d), dim=-1)), dim=-1)


def fit(x, teacher, descriptors, arm):
    torch.manual_seed(SEED)
    model = Adapter(x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(SEED)
    x, teacher, descriptors = (torch.from_numpy(array) for array in (x, teacher, descriptors))
    curve = [float((1 - F.cosine_similarity(x, teacher)).mean())]
    for epoch in range(1, EPOCHS + 1):
        total = torch.zeros(())
        for row in np.array_split(rng.permutation(len(x)), np.arange(BATCH, len(x), BATCH)):
            predicted = model(x[row], descriptors[row])
            loss = (1 - (predicted * teacher[row]).sum(-1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(row)
        curve.append(float(total / len(x)))
        print(f"{arm} epoch={epoch:02d} loss={curve[-1]:.6f}", flush=True)
    return model.eval(), curve


def hits(bank, queries, xyz, truth):
    result = []
    for q, qxyz in zip(np.array_split(queries, 8), np.array_split(truth, 8)):
        score = np.einsum("chd,qd->qch", bank, q).reshape(len(q), -1)
        # Cycle 19 uses the w=1 point of the z-scored fusion grid.
        score = (score - score.mean(1, keepdims=True)) / (score.std(1, keepdims=True) + 1e-6)
        best = score.argmax(axis=1) // bank.shape[1]
        result.append(np.linalg.norm(xyz[best][:, [0, 2]] - qxyz[:, [0, 2]], axis=1) <= 1.0)
    return np.concatenate(result)


def stats(hit, floorplan, furnished):
    gain = float(hit.mean() - floorplan.mean())
    ceiling = float(furnished.mean() - floorplan.mean())
    return {"R1m": float(hit.mean()), "delta": gain, "paired_query_ci95": paired_ci(hit, floorplan),
            "fraction_recovered": gain / ceiling}


def eval_scene(scene, teacher, adapters, mean, scale, reference):
    checked_paths(scene)
    lite = OUT / "lite_val"
    furnished = OUT / "furnished_bank" / scene / "bank_features.npz"
    with (np.load(lite / f"{scene}.npz") as old, np.load(lite / f"{scene}_env.npz") as env,
          np.load(furnished) as new):
        xyz, truth = old["xyz"], old["q_xyz"]
        np.testing.assert_array_equal(xyz, new["xyz"])
        np.testing.assert_equal(new["valid"], np.ones(len(xyz), bool))
        q = enc(teacher, old["q_energy"], old["q_coherence"], env["q_envelope"], bs=BATCH)
        fp = (old["energy"], old["coherence"], env["envelope"])
        furn = tuple(new[key] for key in ("energy", "coherence", "envelope"))
    floorbank, ceilingbank = (
        np.stack([enc(teacher, *rolled(*values, roll), bs=BATCH) for roll in range(6)], axis=1)
        for values in (fp, furn)
    )
    floor, ceiling = (hits(bank, q, xyz, truth) for bank in (floorbank, ceilingbank))
    np.testing.assert_allclose([floor.mean(), ceiling.mean()], [reference["floorplan"], reference["furnished"]],
                               rtol=0, atol=1e-12, err_msg=f"Cycle 19 baseline disagreement in {scene}")
    geometry = SceneDescriptor(scene)
    # Positive rolls correspond to positive world yaw in the production heading recipe.
    d = np.stack([geometry.at(xyz, np.full(len(xyz), 60 * roll)) for roll in range(6)], axis=1)
    rng = np.random.default_rng(2)
    normalized = (d - mean) / scale
    inputs = (normalized, np.zeros_like(normalized), permute_rows(normalized, rng))
    arm_hits = {}
    with torch.inference_mode():
        for arm, desc in zip(ARMS, inputs):
            pred = adapters[arm](torch.from_numpy(floorbank), torch.from_numpy(desc)).numpy()
            arm_hits[arm] = hits(pred, q, xyz, truth)
    arm_rows = {arm: stats(hit, floor, ceiling) for arm, hit in arm_hits.items()}
    desc_hit = arm_hits["descriptor"]
    comparisons = {name: {"delta": float(desc_hit.mean() - hit.mean()), "paired_query_ci95": paired_ci(desc_hit, hit)}
                   for name, hit in arm_hits.items() if name != "descriptor"}
    return {
        "queries": len(q), "cells": len(xyz), "floorplan": float(floor.mean()), "furnished": stats(ceiling, floor, ceiling),
        "arms": arm_rows, "descriptor_vs_controls": comparisons,
        "descriptor_stats": {**geometry.stats, **descriptor_stats(d)}, "bank_features_sha256": sha(furnished),
    }


def close(result, data):
    table = [
        "| 장면 | FP % | Furn. % | Descriptor % | Δ vs FP [CI] pt | 회복률 | No-desc % | Shuffled % | Δ vs No-desc [CI] pt |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, row in data["per_scene"].items():
        arm = row["arms"]["descriptor"]
        comp = row["descriptor_vs_controls"]["no_descriptor"]
        table.append(
            f"| {scene} | {100*row['floorplan']:.2f} | {100*row['furnished']['R1m']:.2f} | {100*arm['R1m']:.2f} | "
            f"{signed(arm['delta'])} {interval(arm['paired_query_ci95'])} | {100*arm['fraction_recovered']:.1f}% | "
            f"{100*row['arms']['no_descriptor']['R1m']:.2f} | {100*row['arms']['shuffled']['R1m']:.2f} | "
            f"{signed(comp['delta'])} {interval(comp['paired_query_ci95'])} |"
        )
    decision, macro = data["decision"], data["macro_fraction_recovered"]
    train = data["train_descriptor_stats"]
    body = "\n".join(table) + "\n\n"
    body += (f"학습은 장면 {train['scenes']}개, 쌍 {train['rows']:,}개, 기술자 {train['dimensions']}차원이다. "
             "세 장면의 두 baseline은 Cycle 19와 일치했다. CI는 같은 query를 재표집한 값이다.\n\n"
             "| Arm | 초기 loss | 마지막 학습 epoch 평균 loss |\n|---|---:|---:|\n")
    for arm, curve in data["train_loss"].items():
        body += f"| {arm} | {curve[0]:.5f} | {curve[-1]:.5f} |\n"
    body += f"\n장면 평균 회복률은 **{100*macro:+.1f}%**이며 판정은 **{decision}**이다. "
    if decision == "Kill":
        body += ("가설 실패다. 이 AABB 요약과 잔차 MLP는 furnished bank를 대체할 만큼 검색 성능을 회복하지 못했다. "
                 "학습 loss는 하락했고 baseline 검증을 통과했다. 다른 모델이나 더 풍부한 단서가 가능한지는 미정이다. "
                 "이 기술자의 RGB 예측에는 투자하지 않는다.")
    elif decision == "Go":
        body += "등록 기준을 충족했다. RGB/depth40로 이 단서를 예측하는 검증을 진행한다. 주지표와 seed 재현은 남아 있다."
    else:
        body += "등록 Go에 미달했다. 가구 단서의 추가 이득과 전이의 재현 여부가 미정이다. 이 기술자의 RGB 예측에는 아직 투자하지 않는다."
    body += f"\n\n원본 결과는 `{result}`에 있다."
    grade = int(decision == "Go")
    close_report("cycle27", grade, f"Cycle 27 가구 기술자 평균 회복률 {100*macro:+.1f}%, {decision}",
                 body, [(result, FILENAME)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=LOCAL)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    result = args.output_dir / FILENAME
    if result.is_file():
        raise FileExistsError(result)
    started = time.monotonic()
    cache_dir = args.output_dir / "embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)
    teacher = get_model("colleague")
    x, y, d, shuffled, summary = fit_input(teacher, cache_dir)
    np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1, atol=1e-5)
    mean, scale = d.mean(axis=0), d.std(axis=0)
    scale[scale < 1e-6] = 1
    adapters, losses = {}, {}
    print("descriptor_train", json.dumps(summary), flush=True)
    for arm, values in zip(ARMS, ((d - mean) / scale, np.zeros_like(d), (shuffled - mean) / scale)):
        adapters[arm], losses[arm] = fit(x, y, values, arm)
    reference = read_json(REF)["encoders"]["colleague"]["per_scene"]
    per_scene = {}
    for scene in SCENES:
        row = eval_scene(scene, teacher, adapters, mean, scale, reference[scene]["acoustic"])
        per_scene[scene] = row
        print(scene, json.dumps(row), flush=True)
    fractions = [row["arms"]["descriptor"]["fraction_recovered"] for row in per_scene.values()]
    advantage = [row["descriptor_vs_controls"]["no_descriptor"]["delta"] for row in per_scene.values()]
    macro = float(np.mean(fractions))
    go = min(fractions) >= 0.40 and min(advantage) >= 0.10
    decision = "Go" if go else "Kill" if macro < 0.10 else "Unknown"
    data = {"decision": decision, "macro_fraction_recovered": macro, "per_scene": per_scene,
            "train_descriptor_stats": summary, "train_loss": losses, "training_seed": SEED,
            "reference_json": str(REF), "reference_sha256": sha(REF), "elapsed_seconds": time.monotonic() - started}
    write_verified(result, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(f"cycle27 {decision} recovery={macro:.6f} result={result}", flush=True)
    if args.finalize:
        close(result, data)


if __name__ == "__main__":
    main()
