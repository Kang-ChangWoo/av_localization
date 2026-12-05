#!/usr/bin/env python3
"""Build the Cycle 21b geometry arms from immutable HSSD source assets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from finish_hssd_followup import write_verified
from render_furnished_bank import OUT, ROOT, SCENE, SOURCE, SCHEDULE_NAME, plan, read_json, sha

BOX_DIR = OUT / "box_bank" / SCENE
LOCAL = Path("/root/local1/changwoo/av_localization_ju/box_bank")
MAT = np.array([0, 2])
ARMS = ("A", "B", "C")
SEED = 0
STAGE_NAME = "box_scene.y_up.stage_config.json"
STAGE = (json.dumps({"render_asset": "box_scene.glb", "up": [0, 1, 0], "front": [0, 0, -1],
                     "units_to_meters": 1.0}, indent=2) + "\n").encode()


def furnished_instances(instance_path, registry):
    instance = read_json(instance_path)
    if instance["translation_origin"] != "asset_local":
        raise ValueError("Box transforms require asset-local object origins")
    templates = {Path(p).name.removesuffix(".object_config.json"): Path(p)
                 for p in registry["objects"]["paths"][".json"]}
    placed = []
    openings = 0
    for index, obj in enumerate(instance["object_instances"]):
        name = obj["template_name"]
        template = templates[name]
        if template.parent.name == "openings":
            openings += 1
            continue
        placed.append((index, name, obj, template))
    return placed, openings


def render_asset(template):
    config = read_json(template)
    if config["up"] != [0, 1, 0] or config["front"] != [0, 0, -1] or config.get("scale", [1, 1, 1]) != [1, 1, 1]:
        raise ValueError(f"Unexpected template axes or scale: {template}")
    return (template.parent / config["render_asset"]).resolve(strict=True)


def transform_vertices(vertices, obj):
    rotation = trimesh.transformations.quaternion_matrix(obj["rotation"])[:3, :3]
    return (vertices * obj["non_uniform_scale"]) @ rotation.T + obj["translation"]


def boxes_from_instances(instance_path, registry):
    model_bounds, asset_hashes, placed = {}, {}, []
    instances, openings = furnished_instances(instance_path, registry)
    for index, name, obj, template in instances:
        if name not in model_bounds:
            asset = render_asset(template)
            local_bounds = trimesh.load_scene(asset, skip_materials=True).bounds
            model_bounds[name] = trimesh.bounds.corners(local_bounds)
            asset_hashes[name] = {"template_sha256": sha(template), "mesh_sha256": sha(asset)}
        transformed = transform_vertices(model_bounds[name], obj)
        bounds = np.vstack((transformed.min(0), transformed.max(0)))
        if not np.isfinite(bounds).all() or not (np.diff(bounds, axis=0) > 0).all():
            raise ValueError(f"Invalid instance bounds: {index} {name}")
        placed.append((index, name, bounds))
    return placed, openings, asset_hashes


def probe_overlaps(bounds, poses):
    # Source is at the centre, and all physical receiver headings lie within the 5 cm ring.
    combined_lo = bounds[:, 0] - [0.05, 0, 0.05]
    combined_hi = bounds[:, 1] + [0.05, 0, 0.05]
    overlap = ((poses[:, None] > combined_lo) & (poses[:, None] < combined_hi)).all(axis=2)
    return int(overlap.any(axis=1).sum()), int(overlap.any(axis=0).sum())


def random_boxes(bounds, raster_path, map_metadata):
    free = np.asarray(Image.open(raster_path).convert("L")) == 255
    spacing = map_metadata["map_spacing_m"]
    world = map_metadata["world_bounds_m"]
    origin = np.array([world["x_min"], world["z_min"]])
    row, col = np.where(free)
    integral = np.pad((~free).cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32), ((1, 0), (1, 0)))
    rng = np.random.default_rng(SEED)
    randomized = bounds.copy()
    for box in randomized:
        extent = box[1] - box[0]
        halfx, halfz = np.ceil(extent[MAT] / (2 * spacing)).astype(int)
        for _ in range(100_000):
            i = rng.integers(len(col))
            x, z = col[i], row[i]
            l, r, t, b = x - halfx, x + halfx + 1, z - halfz, z + halfz + 1
            if l < 0 or t < 0 or r > free.shape[1] or b > free.shape[0]:
                continue
            if integral[b, r] - integral[t, r] - integral[b, l] + integral[t, l]:
                continue
            centre = origin + spacing * np.array([x, z])
            box[:, MAT] = centre + np.array([-0.5, 0.5])[:, None] * extent[MAT]
            break
        else:
            raise ValueError(f"No free random location for box size {extent.tolist()}")
    return randomized


def build(arm):
    schedule, scene_path, registry, _ = plan()
    candidate = ROOT / "ReliabilityFusion/pilots/v1/candidate_schedules/val" / f"{SCENE}.json"
    floorplan = read_json(candidate)
    floor_mesh = ROOT / floorplan["geometry_path"]
    height = floorplan["height_contract"]
    map_path = ROOT / height["map_path"]
    metadata = map_path.with_name("floorplan_metadata.json")
    if (sha(floor_mesh) != floorplan["geometry_sha256"] or sha(map_path) != height["map_sha256"]
            or sha(metadata) != height["metadata_sha256"]):
        raise ValueError("Pilot floorplan asset hashes changed")
    objects, openings, asset_hashes = boxes_from_instances(scene_path, registry)
    bounds = np.stack([positions for _, _, positions in objects])
    floor_y = height["floor_y_m"]
    true_heights = bounds[:, 1, 1] - bounds[:, 0, 1]
    bounds[:, 0, 1] = floor_y
    bounds[:, 1, 1] = floor_y + (np.median(true_heights) if arm == "B" else true_heights)
    poses = np.array([pose["centre_xyz_m"] for pose in schedule["positions"]])
    if arm == "C":
        bounds = random_boxes(bounds, map_path, read_json(metadata))
    hits, hit_boxes = probe_overlaps(bounds, poses)
    base = trimesh.load_mesh(floor_mesh, process=False, skip_materials=True)
    boxes = [trimesh.creation.box(hi - lo, transform=trimesh.transformations.translation_matrix((hi + lo) / 2))
             for lo, hi in bounds]
    combined = trimesh.util.concatenate([base, *boxes])
    glb = combined.export(file_type="glb")
    digest = hashlib.sha256(glb).hexdigest()
    extents = bounds[:, 1] - bounds[:, 0]
    stats = {"scene": SCENE, "arm": arm, "instance_sha256": sha(scene_path), "objects": len(objects) + openings,
             "structural_opening_instances_excluded": openings, "box_count": len(boxes), "asset_hashes": asset_hashes,
             "extent_xyz_m": {label: row.tolist() for label, row in zip(("min", "median", "max"),
                                np.percentile(extents, [0, 50, 100], axis=0))},
             "box_bounds": [{"index": i, "template": name, "bounds_xyz_m": value.tolist()}
                            for (i, name, _), value in zip(objects, bounds)],
             "random_seed": SEED if arm == "C" else None, "candidate_rings_intersecting_box_bounds": hits,
             "boxes_intersecting_candidate_ring_bounds": hit_boxes, "mesh_vertices": len(combined.vertices),
             "mesh_triangles": len(combined.faces), "glb_sha256": digest, "floorplan_sha256": sha(floor_mesh),
             "mesh_bounds_xyz_m": combined.bounds.tolist(), "stage_sha256": hashlib.sha256(STAGE).hexdigest()}
    schedule.update(version=f"cycle21b_box_{arm}_v1", geometry_path=STAGE_NAME, geometry_sha256=stats["stage_sha256"],
                    box_arm=arm, box_mesh_sha256=digest, floorplan_source_sha256=stats["floorplan_sha256"])
    return glb, schedule, stats


def arm_dir(arm):
    dest = (BOX_DIR / arm).resolve()
    if dest != LOCAL / SCENE / arm:
        raise ValueError(f"Box arm directory must resolve to {LOCAL / SCENE / arm}")
    return dest


def write_scene_assets(dest, glb, schedule, stats):
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("box_scene.glb", glb), (STAGE_NAME, STAGE),
                       (SCHEDULE_NAME, (json.dumps(schedule, indent=2) + "\n").encode()),
                       ("box_scene.json", (json.dumps(stats, indent=2) + "\n").encode())):
        path = dest / name
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Geometry build differs from existing immutable asset: {path}")
        else:
            write_verified(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print in-memory build statistics without writing")
    mode.add_argument("--write", action="store_true", help="Write the GLB and immutable contracts without rendering")
    args = parser.parse_args()
    glb, schedule, stats = build(args.arm)
    if args.write:
        write_scene_assets(arm_dir(args.arm), glb, schedule, stats)
    print(json.dumps({key: value for key, value in stats.items() if key not in ("asset_hashes", "box_bounds")},
                     indent=2))


if __name__ == "__main__":
    main()
