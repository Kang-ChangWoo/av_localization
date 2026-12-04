"""Locate the live HSSD workspace for either the working scripts or their snapshot."""
import os
from pathlib import Path


def workspace():
    override = os.environ.get("HSSD_WORKSPACE")
    candidates = [Path(override).expanduser().resolve()] if override else Path(__file__).resolve().parents
    for root in candidates:
        if (root / "workspace" / "hssd_root").is_dir() and (root / "code" / "acoustic_branch").is_dir():
            return root
    raise FileNotFoundError("Set HSSD_WORKSPACE to the HSSD project workspace containing workspace/hssd_root and code/acoustic_branch")


JU = workspace()
