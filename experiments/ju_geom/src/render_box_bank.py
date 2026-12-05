#!/usr/bin/env python3
"""Verify or render the fixed Cycle 21b box bank through the production FP route."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys
import time

import numpy as np

from build_box_scene import ARMS, STAGE_NAME, arm_dir
from build_fidelity_ladder import GEOMETRY_ARMS, arm_dir as ladder_dir
from finish_hssd_followup import write_verified
from render_furnished_bank import CHUNK, OUT, PILOT_CELLS, RUNTIME, SCENE, SCHEDULE_NAME, SOURCE, SPLITS, THREADS, TOOLS
from render_furnished_bank import read_json, runtime_env, scene_paths, sha

EXPECTED = PILOT_CELLS[SCENE]
PRIOR = scene_paths(SCENE, full=True).dest


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def cycle20_completed():
    if pid_alive(int((PRIOR / "render.pid").read_text())):
        return False
    terminal = PRIOR / "eval.exit"
    if not terminal.is_file():
        if not pid_alive(int((PRIOR / "waiter.pid").read_text())):
            raise RuntimeError("Cycle 20 waiter exited before writing eval.exit")
        return False
    if (int(terminal.read_text()) != 0 or int((PRIOR / "render.exit").read_text()) != 0
            or not (OUT / "furnished_bank_full_cycle20.json").is_file()):
        raise RuntimeError("Cycle 20 render and evaluation must complete successfully before Cycle 21b")
    return not pid_alive(int((PRIOR / "eval.pid").read_text()))


def task_plan(arm):
    dest = ladder_dir(arm) if arm in GEOMETRY_ARMS else arm_dir(arm)
    schedule = read_json(dest / SCHEDULE_NAME)
    stats = read_json(dest / "box_scene.json")
    bank_path = scene_paths(SCENE).bank
    pilot = read_json(bank_path)
    poses = [dict(p, base_headings=[0]) for p in pilot["positions"]]
    stage = dest / schedule["geometry_path"]
    asset = dest / "box_scene.glb"
    if (stage != dest / STAGE_NAME or sha(stage) != schedule["geometry_sha256"]
            or read_json(stage)["render_asset"] != asset.name or sha(asset) != schedule["box_mesh_sha256"]
            or schedule["box_mesh_sha256"] != stats["glb_sha256"] or schedule.get("geometry_arm", schedule.get("box_arm")) != arm
            or schedule["scene_id"] != SCENE or schedule["split"] != "val"
            or schedule["positions"] != poses or len(poses) != EXPECTED
            or schedule["physical_records_per_role"] != EXPECTED
            or sha(bank_path) != schedule["bank_source_sha256"] or sha(SPLITS) != schedule["split_sha256"]):
        raise ValueError(f"Box arm {arm} differs from the fixed scene contract")
    entry = {"scene_id": SCENE, "split": "val", "schedule_path": SCHEDULE_NAME}
    ids = [p["pose_id"] for p in poses]
    tasks = [(str(dest), str(SOURCE.resolve()), str(TOOLS.resolve()), entry, "FP", ids[i:i + CHUNK], THREADS)
             for i in range(0, len(ids), CHUNK)]
    return dest, schedule, stage, stats, tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(*ARMS, *GEOMETRY_ARMS))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--wait-for-cycle20", action="store_true")
    args = parser.parse_args()
    if args.wait_for_cycle20:
        while not cycle20_completed():
            time.sleep(30)
        print("Cycle 20 render and evaluation receipts are complete; no Cycle 20 PID is active", flush=True)
        return
    if args.arm is None:
        parser.error("--arm is required for rendering or the geometry dry-run")
    settings = runtime_env()
    if (Path(sys.executable).resolve() != RUNTIME.resolve()
            or any(os.environ.get(key) != value for key, value in settings.items())):
        os.execve(str(RUNTIME), [str(RUNTIME), "-u", str(Path(__file__).resolve()), *sys.argv[1:]], settings)
    sys.path.insert(0, str(TOOLS.resolve()))
    from hssd_positive_pairs import make_geometry_simulator
    from hssd_rir_supervisor import record_paths, supervise_tasks

    dest, schedule, stage, stats, tasks = task_plan(args.arm)
    if args.execute and args.arm in ARMS:
        if not cycle20_completed():
            raise RuntimeError("Cycle 20 render or evaluation is still active")
        if args.arm == "B" and read_json(OUT / "box_bank_cycle21b.json")["decision"] != "Go":
            raise RuntimeError("Arm B requires preregistered arm A Go")
    split_copy = dest / "manifests/scene_splits_v1.json"
    split_copy.parent.mkdir(parents=True, exist_ok=True)
    if not split_copy.exists():
        write_verified(split_copy, SPLITS.read_bytes())
    if args.dry_run:
        verified_paths = [row for task in tasks for row in record_paths(task)]
        if len(verified_paths) != EXPECTED:
            raise ValueError("Production supervisor generated the wrong number of paths")
        sim = make_geometry_simulator(stage, None)
        try:
            if sim.get_rigid_object_manager().get_num_objects() != 0:
                raise ValueError("FP custom stage unexpectedly loaded furniture object instances")
            loaded = sim.get_active_scene_graph().get_root_node().cumulative_bb
            bounds = np.array([np.asarray(loaded.min), np.asarray(loaded.max)])
            np.testing.assert_allclose(bounds, stats["mesh_bounds_xyz_m"], rtol=0, atol=1e-4)
            centres = np.array([p["centre_xyz_m"] for p in schedule["positions"]])
            ring = np.array([.05, 0., .05])
            if not ((centres - ring > bounds[0]).all() and (centres + ring < bounds[1]).all()):
                raise ValueError("Candidate source or receiver ring falls outside the staged mesh bounds")
            print(f"{args.arm}: Habitat FP custom GLB accepted, Y-up loaded bounds {bounds.tolist()}", flush=True)
        finally:
            sim.close()
        print(f"geometry_path={schedule['geometry_path']} GLB sha256={stats['glb_sha256']} "
              f"chunks={len(tasks)} RIRs={len(verified_paths)} first={verified_paths[0][0]}", flush=True)
        return
    with (dest / "render.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(f"{args.arm} rendering {EXPECTED} RIRs with 8 CPU workers", flush=True)
        supervise_tasks(tasks, dest / "run", 8, expected_records=EXPECTED)


if __name__ == "__main__":
    main()
