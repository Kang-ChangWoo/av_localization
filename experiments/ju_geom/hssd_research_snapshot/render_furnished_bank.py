#!/usr/bin/env python3
"""Plan cycle 18. Use --execute only after Changwoo approves CPU rendering."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import numpy as np

from common import JU, OUT, ROOT, V1

SCENE = "108736737_177263406"
LITE = OUT / "lite_val" / f"{SCENE}.npz"
DEST = OUT / "furnished_bank" / SCENE
TOOLS = ROOT / "RIR/tools/positive_pairs_v1"
SOURCE = ROOT / "source/hssd-hab"
SPLITS = ROOT / "manifests/scene_splits_v1.json"
OBS_SCHEDULE = ROOT / "RIR/manifests/positive_pairs_v1/schedules/val" / f"{SCENE}.json"
BANK_SCHEDULE = V1 / "candidate_schedules/val" / f"{SCENE}.json"
REGISTRY = ROOT / "RIR/Geometry" / SCENE / "furnished.scene_dataset_config.json"
SCHEDULE_NAME = "schedule.json"
WORKERS, CHUNK, THREADS = 8, 64, 2
RUNTIME = Path("/root/local1/changwoo/web2echo/ops/standby_n1/envhome/miniconda3/envs/ss_v2/bin/python")
LIBSTDCXX = Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def record_path(root, pose_id):
    return root / "RIR/Observed/val" / SCENE / "records" / f"p{pose_id:05d}" / "base_acoustic_yaw_000.npy"


def absolute_registry(path):
    registry = read_json(path)
    for category in ("stages", "objects", "scene_instances"):
        paths = registry[category]["paths"]
        paths[".json"] = [str((path.parent / value).resolve(strict=True)) for value in paths[".json"]]
    refs = registry.get("semantic_scene_descriptor_instances", {})
    for name, value in refs.items():
        refs[name] = str((path.parent / value).resolve(strict=True))
    return registry


def plan():
    if not DEST.resolve().is_relative_to(OUT.resolve()) or DEST.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError(f"Unsafe furnished-bank destination: {DEST}")
    observed, bank = read_json(OBS_SCHEDULE), read_json(BANK_SCHEDULE)
    if SCENE not in read_json(SPLITS)["val"]:
        raise ValueError("Expected the fixed pilot validation scene")
    for key in ("scene_id", "split", "split_sha256", "scene_path", "scene_sha256", "acoustics", "microphone_angles_rad"):
        if observed[key] != bank[key]:
            raise ValueError(f"Observed and bank schedules differ on {key}")
    geometry = SOURCE / observed["scene_path"]
    if observed["split_sha256"] != sha(SPLITS) or observed["scene_sha256"] != sha(geometry):
        raise ValueError("Observed source geometry or split hash changed")
    example = ROOT / observed["queries"][0]["observed_rir_path"]
    if not example.is_file():
        raise FileNotFoundError(example)
    metadata = read_json(example.with_suffix(".json"))
    if (metadata["geometry_kind"] != "furnished_native_scene"
            or metadata["geometry_sha256"] != observed["scene_sha256"]
            or metadata["schedule_sha256"] != sha(OBS_SCHEDULE)
            or metadata["acoustics"] != observed["acoustics"] or metadata["acoustic_threads"] != THREADS):
        raise ValueError("Observed receipt disagrees with the furnished source or recipe")

    resolved_registry = absolute_registry(REGISTRY)
    if resolved_registry["scene_instances"]["paths"][".json"] != [str(geometry.resolve())]:
        raise ValueError("Furnished registry points to a different scene instance")
    stage_cfg, = map(Path, resolved_registry["stages"]["paths"][".json"])
    mesh = (stage_cfg.parent / read_json(stage_cfg)["render_asset"]).resolve(strict=True)
    for relative in resolved_registry["objects"]["paths"][".json"]:
        config = Path(relative)
        template = read_json(config)
        for key in ("render_asset", "collision_asset"):
            if template.get(key):
                (config.parent / template[key]).resolve(strict=True)

    positions = bank["positions"]
    centres = np.asarray([p["centre_xyz_m"] for p in positions], dtype=np.float32)
    with np.load(LITE) as lite:
        if not np.array_equal(lite["xyz"], centres):
            raise ValueError("Pilot positions do not match the lite grid and order")
    if len(positions) != 3961 or len({p["pose_id"] for p in positions}) != len(positions):
        raise ValueError("Unexpected pilot cell count or duplicate pose IDs")
    if any(0 not in p["base_headings"] for p in positions):
        raise ValueError("A pilot cell lacks heading 000")

    schedule = {key: observed[key] for key in (
        "scene_id", "split", "split_sha256", "scene_path", "scene_sha256",
        "acoustics", "microphone_angles_rad", "heading_contract", "centre_contract",
    )}
    schedule.update(
        version="cycle18_furnished_bank_v1", positions=[dict(p, base_headings=[0]) for p in positions],
        position_count=len(positions), physical_records_per_role=len(positions), query_count=0,
        bank_source_sha256=sha(BANK_SCHEDULE), observed_schedule_sha256=sha(OBS_SCHEDULE),
        observed_registry_sha256=sha(REGISTRY), stage_mesh=str(mesh),
    )
    return schedule, geometry.resolve(), resolved_registry, example


def runtime_env():
    RUNTIME.resolve(strict=True)
    LIBSTDCXX.resolve(strict=True)
    return dict(
        os.environ, CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="void", EGL_PLATFORM="surfaceless",
        LIBGL_ALWAYS_SOFTWARE="1", HABITAT_SIM_LOG="quiet", MAGNUM_LOG="quiet",
        LD_PRELOAD=str(LIBSTDCXX), LD_LIBRARY_PATH=str(RUNTIME.parent.parent / "lib"),
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", LP_NUM_THREADS="1",
        MESA_GLTHREAD="false", MESA_SHADER_CACHE_DISABLE="true", PYTHONDONTWRITEBYTECODE="1",
    )


def render(schedule, registry, workers):
    # The production supervisor uses sys.executable for its isolated worker processes.
    sys.path.insert(0, str(TOOLS.resolve(strict=True)))
    from hssd_positive_pairs import furnished_registry, immutable_json
    from hssd_rir_supervisor import supervise_tasks

    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "render.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        immutable_json(DEST / SCHEDULE_NAME, schedule)
        copy = DEST / "manifests/scene_splits_v1.json"
        copy.parent.mkdir(parents=True, exist_ok=True)
        if not copy.exists():
            shutil.copyfile(SPLITS, copy)
        if sha(copy) != schedule["split_sha256"]:
            raise ValueError("Private split-manifest copy does not match the schedule")
        local_registry, _ = furnished_registry(DEST, SOURCE.resolve(), SCENE)
        if absolute_registry(local_registry) != registry:
            raise ValueError("Private furnished registry differs from the Observed registry")
        poses = [p["pose_id"] for p in schedule["positions"]]
        entry = {"scene_id": SCENE, "split": "val", "schedule_path": SCHEDULE_NAME}
        tasks = [(str(DEST), str(SOURCE.resolve()), str(TOOLS.resolve()), entry, "Observed",
                  poses[i:i + CHUNK], THREADS) for i in range(0, len(poses), CHUNK)]
        supervise_tasks(tasks, DEST / "run", workers, expected_records=len(poses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Verify paths and print the launch plan (default).")
    mode.add_argument("--execute", action="store_true", help="Start the approved CPU render.")
    parser.add_argument("--workers", default=WORKERS, type=int)
    args = parser.parse_args()
    if not 1 <= args.workers <= 38 or args.workers * THREADS > len(os.sched_getaffinity(0)):
        parser.error("Require 1–38 workers and two available CPU slots per worker.")
    for name in ("hssd_positive_pairs.py", "hssd_rir_supervisor.py", "render_hssd_exp4_ring_rirs.py",
                 "render_hssd_paired_rirs.py", "hssd_cpu_rir_contract.py"):
        (TOOLS / name).resolve(strict=True)
    if shutil.which("taskset") is None:
        parser.error("The production supervisor requires taskset.")
    settings = runtime_env()
    # Start the launcher under the same runtime and library settings as its production children.
    if args.execute and Path(sys.executable).resolve() != RUNTIME.resolve():
        os.execve(str(RUNTIME), [str(RUNTIME), "-u", str(Path(__file__).resolve()), *sys.argv[1:]], settings)

    schedule, geometry, registry, example = plan()
    probe = subprocess.run(
        [str(RUNTIME), "-c", "import numpy, PIL, habitat_sim; "
         "assert hasattr(habitat_sim, 'AudioSensorSpec'); print(habitat_sim.__version__)"],
        env=settings, check=True, text=True, capture_output=True,
    )
    if args.execute:
        os.environ.update(settings)
        render(schedule, registry, args.workers)
        return
    print(f"DRY RUN | scene={SCENE} | cells={schedule['position_count']} | physical heading=000")
    print(f"Workers={args.workers} | acoustic threads/worker={THREADS} | chunk={CHUNK} | CPU only")
    print(f"Observed scene={geometry}")
    print(f"Observed SHA-256={schedule['scene_sha256']} | receipt={example.with_suffix('.json')}")
    print(f"Registry={REGISTRY.resolve()} | mesh={schedule['stage_mesh']}")
    print(f"Output={DEST} | first RIR={record_path(DEST, schedule['positions'][0]['pose_id'])}")
    print(f"Runtime={RUNTIME} | Habitat-Sim={probe.stdout.strip()} | AudioSensorSpec verified")
    print(f"Production supervisor={(TOOLS / 'hssd_rir_supervisor.py').resolve()}")
    command = [sys.executable, str(Path(__file__).relative_to(JU)), "--execute", "--workers", str(args.workers)]
    print("After approval from the project directory: " + shlex.join(command))


if __name__ == "__main__":
    main()
