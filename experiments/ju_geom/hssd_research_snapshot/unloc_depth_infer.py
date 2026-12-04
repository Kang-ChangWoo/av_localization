#!/usr/bin/env python3
"""Reproduce and gate the frozen UnLoc pilot before exporting 19-scene val predictions."""
from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from common import OUT, ROOT, V1, save_npz_atomic

UNLOC = ROOT / "UnLoc"
FRAMES = UNLOC / "frame_adapter_v4_furnished_qa" / "frames"
PILOT = V1 / "vision" / "val"
TOLERANCE = 1e-3
OUTPUT = OUT / "vision_pred" / "val"


class FrameDataset:
    def __init__(self, frames):
        self.frames = frames

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        path = ROOT / self.frames[index]["image_path"]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape != (480, 640, 3):
            raise ValueError(f"Expected a 640×480 HSSD RGB frame at {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
        image = (image - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        return image.transpose(2, 0, 1).astype(np.float32), np.ones(image.shape[:2], np.uint8)


def init_worker(_):
    cv2.setNumThreads(0)


def load_model(source, checkpoint, backbone, device="cuda"):
    sys.path.insert(0, str(source.resolve()))
    from modules.depth_net_pl import UnLocDepthModule

    # The upstream constructor resolves the backbone relative to its current directory.
    # Use a private directory to supply the HSSD weights.
    original_dir = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="hssd-unloc-") as workdir:
        target = Path(workdir) / "depth_anything_v2" / "checkpoints" / backbone.name
        target.parent.mkdir(parents=True)
        target.symlink_to(backbone.resolve())
        os.chdir(workdir)
        try:
            model = UnLocDepthModule.load_from_checkpoint(str(checkpoint.resolve()), map_location="cpu", strict=True)
        finally:
            os.chdir(original_dir)
    return model.to(device).eval()


def scene_rows(scene, indices=None):
    metadata = [json.loads(line) for line in (FRAMES / scene / "sample_metadata.jsonl").read_text().splitlines()]
    by_id = {row["sample_index"]: row for row in metadata}
    if len(by_id) != len(metadata):
        raise ValueError(f"Duplicate frame IDs for {scene}")
    return metadata if indices is None else [by_id[int(index)] for index in indices]


@torch.inference_mode()
def predict(model, rows):
    loader = DataLoader(FrameDataset(rows), batch_size=4, num_workers=8, pin_memory=True, worker_init_fn=init_worker)
    locations, scales = [], []
    for image, mask in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            location, scale, _, _ = model.encoder(image.cuda(non_blocking=True), mask.cuda(non_blocking=True))
        locations.append(location.float().cpu().numpy())
        scales.append(scale.float().cpu().numpy())
    location, scale = np.concatenate(locations), np.concatenate(scales)
    if location.shape != (len(rows), 40) or scale.shape != location.shape:
        raise ValueError("Unexpected UnLoc prediction shape")
    if not np.isfinite(location).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid UnLoc location or scale")
    return {"location": location, "scale": scale, "sample_indices": np.array([row["sample_index"] for row in rows])}


def record_gate(path, summary):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    if json.loads(temporary.read_text()) != summary:
        raise OSError(f"Could not verify {temporary}")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/root/storage/implementation/shared_audio/av_localization/UnLoc"))
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    scenes = sorted(json.loads((ROOT / "manifests/scene_splits_v1.json").read_text())["val"])
    pilot_paths = sorted(PILOT.glob("*.npz"))
    if len(scenes) != 19 or len(pilot_paths) != 3 or not set(p.stem for p in pilot_paths) <= set(scenes):
        raise ValueError("Expected three pilot scenes within the 19-scene val split")
    checkpoint = UNLOC / "evaluation_checkpoints" / "epoch020" / "model.ckpt"
    backbone = UNLOC / "pretrained" / "depth_anything_v2_metric_hypersim_vitl.pth"
    hasher = sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    if any(json.loads(p.with_suffix(".json").read_text())["checkpoint_sha256"] != digest for p in pilot_paths):
        raise ValueError("STOP: the checkpoint SHA-256 differs from the pilots")

    torch.set_num_threads(8)
    model = load_model(args.source, checkpoint, backbone)
    run = partial(predict, model)
    validated, metrics = {}, {}
    for path in pilot_paths:
        tic = time.monotonic()
        with np.load(path) as reference:
            rows = scene_rows(path.stem, reference["sample_indices"])
            pred = run(rows)
            np.testing.assert_array_equal(pred["sample_indices"], reference["sample_indices"])
            error = {key: float(np.abs(pred[key] - reference[key]).max()) for key in ("location", "scale")}
        metrics[path.stem] = error
        validated[path.stem] = pred
        print(f"pilot {path.stem}: {len(rows)} frames, {error}, {time.monotonic() - tic:.1f}s", flush=True)
    passed = all(value <= TOLERANCE for error in metrics.values() for value in error.values())
    record_gate(OUTPUT.parent / "pilot_gate.json", {
        "decision": "Go" if passed else "Stop",
        "atol": TOLERANCE, "checkpoint_sha256": digest, "max_abs_error": metrics,
    })
    if not passed:
        print("STOP: UnLoc location or scale exceeded the pilot tolerance", flush=True)
        raise SystemExit(3)
    if args.pilot_only:
        return
    for scene in scenes:
        tic = time.monotonic()
        rows = scene_rows(scene)
        pred = validated.get(scene)
        if pred is None or not np.array_equal(pred["sample_indices"], [row["sample_index"] for row in rows]):
            pred = run(rows)
        save_npz_atomic(OUTPUT / f"{scene}.npz", **pred)
        print(f"vision_ready {scene}: {len(rows)} frames, {time.monotonic() - tic:.1f}s", flush=True)


if __name__ == "__main__":
    main()
