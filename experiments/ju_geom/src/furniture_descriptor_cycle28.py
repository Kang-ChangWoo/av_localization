#!/usr/bin/env python3
"""Predict Cycle 27's 35 targets from one furnished RGB frame and depth40."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image
from torch import nn

from common import OUT, ROOT, scene_ids
from finish_hssd_followup import write_verified

CACHE = OUT / "descriptor_cycle28"
FRAMES = ROOT / "UnLoc/frame_adapter_v4_furnished_qa/frames"
DIMENSIONS = [
    f"{label}_{stat}_{radius}m"
    for radius in (1.5, 3.0)
    for label in ("bed", "sofa", "table", "cabinet", "other")
    for stat in ("count", "area", "mean_height")
] + ["nearest_distance", "nearest_bearing_sin", "nearest_bearing_cos",
     "free_floor_1.5m", "free_floor_3.0m"]


def prepare_scene(scene):
    from oracle_descriptor_cycle27 import SceneDescriptor

    source = FRAMES / scene
    rows = [json.loads(line) for line in (source / "sample_metadata.jsonl").read_text().splitlines()]
    depth = np.load(source / "depth40.npy")
    ids = np.array([row["sample_index"] for row in rows])
    poses = np.array([row["pose_xzyaw"] for row in rows])
    if (depth.shape != (len(rows), 40) or not np.isfinite(depth).all()
            or len(np.unique(ids)) != len(rows) or not np.isfinite(poses).all()
            or any(row["scene_id"] != scene for row in rows)):
        raise ValueError(f"Misaligned frame adapter data for {scene}")
    xyz = np.column_stack([poses[:, 0], np.zeros(len(rows)), poses[:, 1]])
    targets = SceneDescriptor(scene).at(xyz, poses[:, 2])
    images = np.empty((len(rows), 48, 64, 3), np.uint8)
    for i, row in enumerate(rows):
        relative = Path(row["image_path"])
        allowed = {Path("UnLoc/RGB") / scene / directory / f"{ids[i]:05d}.png"
                   for directory in ("rgb", "rgb_nohit_replacements")}
        if relative not in allowed:
            raise ValueError(f"Unexpected image for sample {ids[i]}: {relative}")
        with Image.open(ROOT / relative) as image:
            if image.size != (640, 480):
                raise ValueError(f"Expected 640×480 RGB at {relative}")
            thumbnail = image.convert("RGB").resize((64, 48), Image.Resampling.BOX)
            images[i] = np.asarray(thumbnail)
    output = CACHE / f"{scene}.npz"
    temp = output.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez(handle, rgb=images, depth=depth, targets=targets, sample_index=ids)
    temp.replace(output)
    print(f"{scene}: {len(rows)} matched frames", flush=True)


def prepare(workers):
    CACHE.mkdir(parents=True, exist_ok=True)
    train, val = scene_ids("train"), scene_ids("val")
    if len(train) != 116 or len(val) != 19 or len(set(train + val)) != 135:
        raise ValueError("Expected fixed 116/19 scene-disjoint split")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(prepare_scene, (s for s in train + val if not (CACHE / f"{s}.npz").exists())))
    write_verified(CACHE / "ready.json", (json.dumps({"train": train, "val": val}) + "\n").encode())


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(48 * 3 * 4 + 40, 128), nn.ReLU(), nn.Linear(128, len(DIMENSIONS)))

    def forward(self, rgb, depth):
        return self.head(torch.cat((self.rgb(rgb.float() / 255.0), depth), dim=1))


def r2(target, prediction):
    residual = np.square(target - prediction).sum(axis=0, dtype=np.float64)
    total = np.square(target - target.mean(axis=0, dtype=np.float64)).sum(axis=0)
    return np.divide(total - residual, total, out=(residual == 0).astype(float), where=total > 0)


def load_split(scenes):
    pieces = {"rgb": [], "depth": [], "targets": [], "sample_index": []}
    counts = {}
    for scene in scenes:
        with np.load(CACHE / f"{scene}.npz") as arrays:
            for key in pieces:
                pieces[key].append(arrays[key])
            counts[scene] = len(arrays["targets"])
    rgb, depth, targets, ids = (np.concatenate(arrays) for arrays in pieces.values())
    depth = depth.astype(np.float32)
    return rgb.transpose(0, 3, 1, 2), depth, targets, ids, counts


def train(seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    manifest = json.loads((CACHE / "ready.json").read_text())
    rgb, depth, target, _, train_counts = load_split(manifest["train"])
    val_rgb, val_depth, val_target, ids, val_counts = load_split(manifest["val"])
    depth_mean, depth_std = depth.mean(axis=0), depth.std(axis=0).clip(1e-6)
    target_mean, target_std = target.mean(axis=0), target.std(axis=0).clip(1e-6)
    depth = (depth - depth_mean) / depth_std
    val_depth = (val_depth - depth_mean) / depth_std
    standardized = (target - target_mean) / target_std
    gram = depth.T @ depth
    weights = np.linalg.solve(gram + np.eye(40), depth.T @ standardized)
    ridge = (val_depth @ weights) * target_std + target_mean
    model = Predictor().to("cuda", memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    # Keep the 64×48 images as uint8 on the device until each forward pass.
    train_rgb, train_depth, train_targets = (torch.as_tensor(array, device="cuda") for array in (rgb, depth, standardized))
    start = time.monotonic()
    for epoch in range(1, 13):
        loss_sum = 0.0
        for rows in np.array_split(rng.permutation(len(rgb)), (len(rgb) + 255) // 256):
            optimizer.zero_grad()
            prediction = model(train_rgb[rows].contiguous(memory_format=torch.channels_last), train_depth[rows])
            loss = nn.functional.mse_loss(prediction, train_targets[rows])
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().item() * len(rows)
        print(f"seed {seed} epoch {epoch}: MSE {loss_sum / len(rgb):.4f}, {time.monotonic() - start:.1f}s elapsed", flush=True)
    model.eval()
    with torch.inference_mode():
        predictions = [
            model(torch.as_tensor(val_rgb[i:i + 256], device="cuda").contiguous(memory_format=torch.channels_last),
                  torch.as_tensor(val_depth[i:i + 256], device="cuda")).cpu().numpy()
            for i in range(0, len(val_rgb), 256)
        ]
    prediction = np.concatenate(predictions) * target_std + target_mean
    np.savez(CACHE / f"val_predictions_s{seed}.npz", prediction=prediction, target=val_target,
             sample_index=ids, scenes=np.repeat(list(val_counts), list(val_counts.values())))
    torch.save({"model": model.state_dict(), "depth_mean": depth_mean, "depth_std": depth_std,
                "target_mean": target_mean, "target_std": target_std}, CACHE / f"predictor_s{seed}.pt")
    result = {"seed": seed, "targets": DIMENSIONS, "train_counts": train_counts, "val_counts": val_counts,
              "r2": r2(val_target, prediction).tolist(), "train_mean_r2": r2(val_target, target_mean).tolist(),
              "depth_ridge_r2": r2(val_target, ridge).tolist()}
    write_verified(CACHE / f"seed{seed}.json", (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.workers)
    else:
        if args.seed is None:
            parser.error("train requires --seed")
        train(args.seed)


if __name__ == "__main__":
    main()
