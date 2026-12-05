#!/usr/bin/env python3
"""Build preregistered furniture meshes without rendering RIRs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import trimesh

from build_box_scene import STAGE, STAGE_NAME, furnished_instances, probe_overlaps, render_asset, transform_vertices, write_scene_assets
from render_furnished_bank import OUT, ROOT, SCENE, plan, read_json, scene_paths, sha

LADDER_ARMS = ("L1", "L2", "L3", "L4")
ANNOTATION_ARMS = ("M1", "M2", "M3", "M4")
EXACT_REPEATS = ("M1_r1", "M1_r2")
REPLICATION_ARMS = (*EXACT_REPEATS, "J10_s1", "J10_s2")
GEOMETRY_ARMS = (*LADDER_ARMS, *ANNOTATION_ARMS, *REPLICATION_ARMS)
DEST = OUT / "fidelity_ladder" / SCENE
LOCAL = Path("/root/local1/changwoo/av_localization_ju/fidelity_ladder")
ANNOTATION_DEST = OUT / "annotation_spec" / SCENE
ANNOTATION_LOCAL = LOCAL.with_name("annotation_spec")
REPLICATION_DEST = OUT / "placement_replication" / SCENE
REPLICATION_LOCAL = LOCAL.with_name("placement_replication")
SEED = 0
JITTER_SD_M = {"L3": .30, "M2": .10, "M3": .10, "J10_s1": .10, "J10_s2": .10}
ARM_SEED = {"J10_s1": 1, "J10_s2": 2}
LARGE_ONLY = ("L1", "M1", "M3", "M4", *REPLICATION_ARMS)
HULLS = ("L2", "M1", "M3", "M4", *REPLICATION_ARMS)
DROPOUT = ("L4", "M4")


def arm_dir(arm):
    dest, local = DEST, LOCAL
    if arm in ANNOTATION_ARMS:
        dest, local = ANNOTATION_DEST, ANNOTATION_LOCAL
    elif arm in REPLICATION_ARMS:
        dest, local = REPLICATION_DEST, REPLICATION_LOCAL
    path = (dest / arm).resolve()
    if arm not in GEOMETRY_ARMS or path != local / SCENE / arm:
        raise ValueError(f"Unsafe furniture geometry output: {path}")
    return path


def load_objects(scene_path, registry):
    instances, openings = furnished_instances(scene_path, registry)
    models, hashes, placed = {}, {}, []
    for index, name, obj, template in instances:
        if name not in models:
            asset = render_asset(template)
            models[name] = trimesh.load_mesh(asset, process=False, skip_materials=True)
            hashes[name] = {"template_sha256": sha(template), "asset_sha256": sha(asset)}
        mesh = models[name]
        vertices = transform_vertices(mesh.vertices, obj)
        if not len(mesh.faces) or not np.isfinite(vertices).all():
            raise ValueError(f"Unusable mesh for instance {index} / {name}")
        placed.append((index, name, obj, vertices, mesh.faces))
    return models, hashes, placed, openings


def arm_meshes(arm, models, placed, areas, large):
    rng = np.random.default_rng(ARM_SEED.get(arm, SEED))
    keep = np.ones(len(placed), dtype=bool)
    offsets = np.zeros((len(placed), 3))
    if arm in LARGE_ONLY:
        keep = large.copy()
    if arm in JITTER_SD_M:
        offsets[:, [0, 2]] = rng.normal(0., JITTER_SD_M[arm], (len(placed), 2))
    if arm in DROPOUT:
        candidates = np.flatnonzero(keep)
        keep[rng.choice(candidates, size=round(.30 * len(candidates)), replace=False)] = False
    hulls = {}
    for i in np.flatnonzero(keep):
        index, name, obj, vertices, faces = placed[i]
        if arm in HULLS:
            if name not in hulls:
                hulls[name] = models[name].convex_hull
            hull = hulls[name]
            vertices, faces = transform_vertices(hull.vertices, obj), hull.faces
        mesh = trimesh.Trimesh(vertices=vertices + offsets[i], faces=faces, process=False)
        if not len(mesh.faces):
            raise ValueError(f"Empty {arm} mesh for furnished instance {index}")
        yield index, mesh, float(areas[i]), offsets[i]


def build(arms, write):
    schedule, instance, registry, _ = plan()
    baseline = read_json(scene_paths(SCENE).bank)
    floor = ROOT / baseline["geometry_path"]
    if sha(floor) != baseline["geometry_sha256"]:
        raise ValueError("Canonical floorplan GLB checksum changed")
    base = trimesh.load_mesh(floor, process=False, skip_materials=True)
    models, hashes, placed, openings = load_objects(instance, registry)
    areas = np.array([np.prod(np.ptp(vertices[:, [0, 2]], axis=0)) for _, _, _, vertices, _ in placed])
    if not len(areas) or not np.isfinite(areas).all() or not (areas > 0).all():
        raise ValueError("Each furniture instance needs a finite XZ footprint")
    origins = np.array([p["centre_xyz_m"] for p in schedule["positions"]])
    large = np.zeros(len(placed), dtype=bool)
    large[np.argsort(-areas, kind="stable")[:math.ceil(.30 * len(placed))]] = True
    if any(arm in (*ANNOTATION_ARMS, *REPLICATION_ARMS) for arm in arms):
        prior = read_json(arm_dir("L1") / "box_scene.json")
        if (prior["instance_sha256"] != sha(instance) or prior["source_assets"] != hashes
                or {p[0] for p, chosen in zip(placed, large) if chosen} != {r["index"] for r in prior["instances"]}):
            raise ValueError("Annotation arms must reproduce the exact Cycle 22 L1 objects and assets")
        prior_jitter = read_json(arm_dir("L3") / "box_scene.json")
        if [p[0] for p in placed] != [r["index"] for r in prior_jitter["instances"]]:
            raise ValueError("Cycle 23 jitter needs the original Cycle 22 L3 instance order")
        large_jitter = np.asarray([r["jitter_xyz_m"] for r in prior_jitter["instances"]])
        expected = np.random.default_rng(SEED).normal(0., JITTER_SD_M["M2"], (len(placed), 2))
        np.testing.assert_allclose(expected, large_jitter[:, [0, 2]] / 3, atol=1e-15, rtol=0)
    for arm in arms:
        records = list(arm_meshes(arm, models, placed, areas, large))
        meshes = [mesh for _, mesh, _, _ in records]
        hits, _ = probe_overlaps(np.stack([mesh.bounds for mesh in meshes]), origins)
        combined = trimesh.util.concatenate([base, *meshes])
        glb = combined.export(file_type="glb")
        digest = hashlib.sha256(glb).hexdigest()
        if arm in EXACT_REPEATS and digest != sha(arm_dir("M1") / "box_scene.glb"):
            raise ValueError("Exact-placement repeat must use the byte-identical Cycle 23 M1 GLB")
        stage_digest = hashlib.sha256(STAGE).hexdigest()
        stats = {
            "scene": SCENE, "arm": arm, "instance_sha256": sha(instance), "floorplan_sha256": sha(floor),
            "source_objects": len(placed), "structural_openings_excluded": openings, "objects": len(meshes),
            "mesh_vertices": len(combined.vertices), "mesh_triangles": len(combined.faces), "glb_bytes": len(glb),
            "mesh_bounds_xyz_m": combined.bounds.tolist(), "candidate_rings_intersecting_object_bounds": hits,
            "smallest_retained_footprint_m2": min(area for _, _, area, _ in records),
            "random_seed": ARM_SEED.get(arm, SEED) if arm in JITTER_SD_M or arm in DROPOUT else None,
            "glb_sha256": digest, "stage_sha256": stage_digest,
            "source_assets": hashes,
            "instances": [{"index": index, "footprint_m2": area, "jitter_xyz_m": offset.tolist()}
                          for index, _, area, offset in records],
        }
        cycle = 24 if arm in REPLICATION_ARMS else 23 if arm in ANNOTATION_ARMS else 22
        contract = dict(schedule, version=f"cycle{cycle}_fidelity_{arm}_v1", geometry_arm=arm,
                        geometry_path=STAGE_NAME, geometry_sha256=stage_digest, box_mesh_sha256=digest,
                        floorplan_source_sha256=stats["floorplan_sha256"])
        if write:
            write_scene_assets(arm_dir(arm), glb, contract, stats)
        print(json.dumps({key: value for key, value in stats.items() if key not in ("source_assets", "instances")}),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs="+", choices=GEOMETRY_ARMS, default=LADDER_ARMS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print mesh receipts without writing")
    mode.add_argument("--write", action="store_true", help="Write checksummed GLBs and print mesh receipts, without rendering")
    args = parser.parse_args()
    build(args.arm, args.write)


if __name__ == "__main__":
    main()
