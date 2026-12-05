#!/usr/bin/env python3
"""Publish only campaign source, cycle reports and results on the project branch."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from common import JU
from finish_hssd_followup import MIRROR, REPO, git

BRANCH = "ju/geom-acoustic"
REMOTE_REF = f"refs/heads/{BRANCH}"
SOURCE = (
    "finetune_twin_align.py", "furniture_descriptor_cycle28.py", "gpu_campaign_results.py",
    "gpu_campaign_publish.py", "run_gpu_campaign_job.sh", "run_gpu_campaign_queue.sh",
    "furnished_encoder_cycle26.py", "oracle_descriptor_cycle27.py", "box_bank_cycle21b.py",
    "build_box_scene.py", "build_fidelity_ladder.py", "render_box_bank.py", "furnished_bank_cycle20.py",
    "furnished_bank_cycle19.py", "furnished_bank_eval.py", "lite_fused_eval.py",
    "render_furnished_bank.py", "finish_hssd_followup.py",
)
CYCLES = tuple(f"av_localization_ju_hssd_20261205_{stamp}.md" for stamp in ("1210", "1400", "1410"))
RESULTS = ("furnished_encoder_cycle26.json", "furnished_encoder_cycle26b.json",
           "furniture_descriptor_cycle28.json", "MANIFEST_hssd_gpu_campaign_20261205.md")


def publish(cycle=None):
    # Support evaluators started before per-cycle publication was introduced.
    if cycle is None and Path(sys.argv[0]).name == "gpu_campaign_results.py":
        cycle = sys.argv[2]
    if cycle is None:
        requested = (("src", SOURCE), ("cycles", CYCLES), ("results", RESULTS))
    else:
        index = ("26", "26b", "28").index(cycle)
        requested = (("cycles", (CYCLES[index],)), ("results", (RESULTS[index],)),
                     ("src", ("gpu_campaign_publish.py", "gpu_campaign_results.py")))
    files = [MIRROR / kind / name for kind, names in requested for name in names]
    files = [file for file in files if file.exists()]
    relative = [file.relative_to(REPO) for file in files]
    if any(file.stat().st_size > 5_000_000 for file in files):
        raise ValueError("Campaign publication includes an artifact larger than 5 MB")
    for attempt in range(3):
        git(REPO, "fetch", "origin", REMOTE_REF)
        with tempfile.TemporaryDirectory(dir=JU, prefix="publish-") as work:
            checkout = Path(work) / "checkout"
            git(REPO, "worktree", "add", "--quiet", "--detach", str(checkout), "FETCH_HEAD")
            try:
                for src, path in zip(files, relative, strict=True):
                    (checkout / path).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, checkout / path)
                git(checkout, "add", "--", *relative)
                if not git(checkout, "diff", "--cached", "--name-only", capture_output=True).stdout:
                    return
                git(checkout, "diff", "--cached", "--check")
                git(checkout, "-c", "user.name=Kang-ChangWoo", "-c", "user.email=74455692+Kang-ChangWoo@users.noreply.github.com",
                    "commit", "-m", "ju_geom: publish furnished matching campaign")
                try:
                    git(checkout, "push", "origin", f"HEAD:{REMOTE_REF}")
                    return
                except subprocess.CalledProcessError:
                    if attempt == 2:
                        raise
            finally:
                git(REPO, "worktree", "remove", str(checkout))
        time.sleep(2)


if __name__ == "__main__":
    publish()
