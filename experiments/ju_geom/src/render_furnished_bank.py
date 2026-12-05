#!/usr/bin/env python3
"""Plan or execute the furnished-bank render for a fixed pilot validation scene."""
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
from dataclasses import dataclass

import numpy as np

from common import JU, OUT, ROOT, V1

SCENE = "108736737_177263406"
PILOT_CELLS = {"102344457": 4017, "105515448_173104512": 6385, SCENE: 3961}
TOOLS = ROOT / "RIR/tools/positive_pairs_v1"
SOURCE = ROOT / "source/hssd-hab"
SPLITS = ROOT / "manifests/scene_splits_v1.json"
SCHEDULE_NAME = "schedule.json"
WORKERS, CHUNK, THREADS = 8, 64, 2
FULL_BASES = tuple(range(0, 60, 10))
FULL_CHUNK = 16
FULL_BANK_LOCAL = Path("/root/local1/changwoo/av_localization_ju/furnished_bank_full")
RUNTIME = Path("/root/local1/changwoo/web2echo/ops/standby_n1/envhome/miniconda3/envs/ss_v2/bin/python")
LIBSTDCXX = Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6")


@dataclass(frozen=True)
class ScenePaths:
    lite: Path
    dest: Path
    observed: Path
    bank: Path
    registry: Path


def scene_paths(scene, *, full=False):
    if scene not in PILOT_CELLS:
        raise ValueError(f"Expected a pilot validation scene, got {scene}")
    return ScenePaths(
        OUT / "lite_val" / f"{scene}.npz",
        OUT / ("furnished_bank_full" if full else "furnished_bank") / scene,
        ROOT / "RIR/manifests/positive_pairs_v1/schedules/val" / f"{scene}.json",
        V1 / "candidate_schedules/val" / f"{scene}.json",
        ROOT / "RIR/Geometry" / scene / "furnished.scene_dataset_config.json",
    )


_DEFAULT = scene_paths(SCENE)
LITE, DEST, OBS_SCHEDULE, BANK_SCHEDULE, REGISTRY = (
    _DEFAULT.lite, _DEFAULT.dest, _DEFAULT.observed, _DEFAULT.bank, _DEFAULT.registry,
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def record_path(root, pose_id, scene=SCENE, base=0, *, role="Observed"):
    return root / "RIR" / role / "val" / scene / "records" / f"p{pose_id:05d}" / f"base_acoustic_yaw_{base:03d}.npy"


def absolute_registry(path):
    registry = read_json(path)
    for category in ("stages", "objects", "scene_instances"):
        paths = registry[category]["paths"]
        paths[".json"] = [str((path.parent / value).resolve(strict=True)) for value in paths[".json"]]
    refs = registry.get("semantic_scene_descriptor_instances", {})
    for name, value in refs.items():
        refs[name] = str((path.parent / value).resolve(strict=True))
    return registry


def plan(scene=SCENE, *, full=False):
    paths = scene_paths(scene, full=full)
    allowed = (OUT.resolve(), FULL_BANK_LOCAL) if full else (OUT.resolve(),)
    destination = paths.dest.resolve()
    if not any(destination.is_relative_to(root) for root in allowed) or destination.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Unsafe furnished-bank destination: {paths.dest}")
    observed, bank = read_json(paths.observed), read_json(paths.bank)
    if scene not in read_json(SPLITS)["val"] or observed["scene_id"] != scene or observed["split"] != "val":
        raise ValueError("Expected the requested pilot validation scene")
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
            or metadata["schedule_sha256"] != sha(paths.observed)
            or metadata["acoustics"] != observed["acoustics"] or metadata["acoustic_threads"] != THREADS):
        raise ValueError("Observed receipt disagrees with the furnished source or recipe")

    resolved_registry = absolute_registry(paths.registry)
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
    with np.load(paths.lite) as lite:
        if not np.array_equal(lite["xyz"], centres):
            raise ValueError("Pilot positions do not match the lite grid and order")
    if len(positions) != PILOT_CELLS[scene] or len({p["pose_id"] for p in positions}) != len(positions):
        raise ValueError("Unexpected pilot cell count or duplicate pose IDs")
    bases = list(FULL_BASES) if full else [0]
    if any(not set(bases).issubset(p["base_headings"]) for p in positions):
        raise ValueError("A pilot cell lacks one or more required physical headings")
    if full and any(p["base_headings"] != bases for p in positions):
        raise ValueError("The full pilot schedule must list exactly the six physical headings in order")

    schedule = {key: observed[key] for key in (
        "scene_id", "split", "split_sha256", "scene_path", "scene_sha256",
        "acoustics", "microphone_angles_rad", "heading_contract", "centre_contract",
    )}
    version = 20 if full else 18 if scene == SCENE else 19
    schedule.update(
        version=f"cycle{version}_furnished_bank_v1",
        positions=[dict(p, base_headings=bases) for p in positions],
        position_count=len(positions), physical_records_per_role=len(positions) * len(bases), query_count=0,
        bank_source_sha256=sha(paths.bank), observed_schedule_sha256=sha(paths.observed),
        observed_registry_sha256=sha(paths.registry), stage_mesh=str(mesh),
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


def render(schedule, registry, workers, *, full=False):
    # The production supervisor uses sys.executable for its isolated worker processes.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(TOOLS.resolve(strict=True)))
    from hssd_positive_pairs import furnished_registry, immutable_json
    from hssd_rir_supervisor import supervise_tasks

    scene = schedule["scene_id"]
    dest = scene_paths(scene, full=full).dest.resolve()
    chunk = FULL_CHUNK if full else CHUNK
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "render.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        immutable_json(dest / SCHEDULE_NAME, schedule)
        copy = dest / "manifests/scene_splits_v1.json"
        copy.parent.mkdir(parents=True, exist_ok=True)
        if not copy.exists():
            shutil.copyfile(SPLITS, copy)
        if sha(copy) != schedule["split_sha256"]:
            raise ValueError("Private split-manifest copy does not match the schedule")
        local_registry, _ = furnished_registry(dest, SOURCE.resolve(), scene)
        if absolute_registry(local_registry) != registry:
            raise ValueError("Private furnished registry differs from the Observed registry")
        poses = [p["pose_id"] for p in schedule["positions"]]
        entry = {"scene_id": scene, "split": "val", "schedule_path": SCHEDULE_NAME}
        tasks = [(str(dest), str(SOURCE.resolve()), str(TOOLS.resolve()), entry, "Observed",
                  poses[i:i + chunk], THREADS) for i in range(0, len(poses), chunk)]
        supervise_tasks(tasks, dest / "run", workers, expected_records=schedule["physical_records_per_role"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Verify paths and print the launch plan (default).")
    mode.add_argument("--execute", action="store_true", help="Start the approved CPU render.")
    parser.add_argument("--workers", default=WORKERS, type=int)
    parser.add_argument("--scene", choices=PILOT_CELLS, default=SCENE)
    parser.add_argument("--full-bank", action="store_true", help="Render all six base headings into furnished_bank_full.")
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
    if args.execute and (Path(sys.executable).resolve() != RUNTIME.resolve()
                         or any(os.environ.get(key) != value for key, value in settings.items())):
        os.execve(str(RUNTIME), [str(RUNTIME), "-u", str(Path(__file__).resolve()), *sys.argv[1:]], settings)

    paths = scene_paths(args.scene, full=args.full_bank)
    schedule, geometry, registry, example = plan(args.scene, full=args.full_bank)
    probe = subprocess.run(
        [str(RUNTIME), "-c", "import numpy, PIL, habitat_sim; "
         "assert hasattr(habitat_sim, 'AudioSensorSpec'); print(habitat_sim.__version__)"],
        env=settings, check=True, text=True, capture_output=True,
    )
    if args.execute:
        os.environ.update(settings)
        render(schedule, registry, args.workers, full=args.full_bank)
        return
    headings = ",".join(f"{base:03d}" for base in schedule["positions"][0]["base_headings"])
    chunk = FULL_CHUNK if args.full_bank else CHUNK
    print(f"DRY RUN | scene={args.scene} | cells={schedule['position_count']} | physical headings={headings} | RIRs={schedule['physical_records_per_role']}")
    print(f"Workers={args.workers} | acoustic threads/worker={THREADS} | chunk={chunk} | CPU only")
    print(f"Observed scene={geometry}")
    print(f"Observed SHA-256={schedule['scene_sha256']} | receipt={example.with_suffix('.json')}")
    print(f"Registry={paths.registry.resolve()} | mesh={schedule['stage_mesh']}")
    print(f"Output={paths.dest} | first RIR={record_path(paths.dest, schedule['positions'][0]['pose_id'], args.scene)}")
    print(f"Runtime={RUNTIME} | Habitat-Sim={probe.stdout.strip()} | AudioSensorSpec verified")
    print(f"Production supervisor={(TOOLS / 'hssd_rir_supervisor.py').resolve()}")
    command = [sys.executable, os.path.relpath(Path(__file__).resolve(), JU), "--execute", "--workers", str(args.workers),
               "--scene", args.scene]
    if args.full_bank:
        command.append("--full-bank")
    print("After approval from the project directory: " + shlex.join(command))


if __name__ == "__main__":
    main()
