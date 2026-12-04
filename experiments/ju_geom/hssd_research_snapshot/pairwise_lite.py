#!/usr/bin/env python3
"""Paired scene-cluster CIs for lite fused per-scene ok-grids."""
import argparse
import json
from pathlib import Path

import numpy as np

from common import ROOT


def ci(delta, rng):
    boot = delta[rng.integers(0, len(delta), (20000, len(delta)))].mean(1)
    return np.quantile(boot, [.025, .975]).tolist()


def compare(path_a, path_b, expected_scenes=None):
    with np.load(path_a) as a, np.load(path_b) as b:
        if set(a.files) != set(b.files):
            raise ValueError(f"Different scene sets in {path_a} and {path_b}")
        scenes = sorted(a.files)
        if expected_scenes is not None and scenes != expected_scenes:
            raise ValueError(f"Expected all val scenes in both {path_a} and {path_b}")
        if not scenes or any(a[s].shape != b[s].shape for s in scenes):
            raise ValueError(f"Unaligned scene grids in {path_a} and {path_b}")
        j = int(np.argmax(np.mean([b[s].mean(0) for s in scenes], 0)))
        acoustic = np.array([a[s][:, -1].mean() - b[s][:, -1].mean() for s in scenes])
        fused = np.array([a[s][:, j].mean() - b[s][:, j].mean() for s in scenes])
    rng = np.random.default_rng(0)
    ac_ci, fused_ci = ci(acoustic, rng), ci(fused, rng)
    w = np.round(np.arange(0, 1.0001, 0.05), 2)[j]
    print(f"scenes {len(scenes)} | acoustic Δ {acoustic.mean()*100:+.2f} "
          f"[{ac_ci[0]*100:+.2f},{ac_ci[1]*100:+.2f}] improved {(acoustic>0).sum()}/{len(scenes)} "
          f"| fused@B-best-w={w} Δ {fused.mean()*100:+.2f} [{fused_ci[0]*100:+.2f},{fused_ci[1]*100:+.2f}]")
    return acoustic, {"acoustic_delta": float(acoustic.mean()), "scene_ci": ac_ci, "n_scenes": len(scenes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="Ordered A B pairs. Each comparison reports A − B.")
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--protocol", choices=("cycle13", "scratch40"))
    args = parser.parse_args()
    if args.protocol is None:
        if len(args.paths) != 2 or args.summary:
            parser.error("Supply A B, or use --protocol and --summary for multiple seed pairs.")
        compare(*args.paths)
        return
    count = 5 if args.protocol == "cycle13" else 2
    if len(args.paths) != 2 * count or args.summary is None:
        parser.error(f"{args.protocol} requires {count} A B pairs and --summary.")
    scenes = sorted(json.loads((ROOT / "manifests/scene_splits_v1.json").read_text())["val"])
    deltas, rows = zip(*(compare(a, b, scenes) for a, b in zip(args.paths[::2], args.paths[1::2])))
    seed_means = np.array([row["acoustic_delta"] for row in rows])
    mean, seed_std = float(seed_means.mean()), float(seed_means.std(ddof=1))
    scene_ci = ci(np.mean(deltas, axis=0), np.random.default_rng(0))
    if args.protocol == "cycle13":
        decision = "Go (auxiliary only)" if mean > seed_std and scene_ci[0] > 0 else "Stop"
    else:
        decision = "Go" if all(row["acoustic_delta"] >= .02 and row["scene_ci"][0] > 0 for row in rows) else "Kill"
    result = {"decision": decision, "seeds": rows, "mean_acoustic_delta": mean,
              "sample_seed_std": seed_std, "scene_ci_on_seed_average": scene_ci}
    payload = json.dumps(result, indent=2) + "\n"
    args.summary.write_text(payload)
    if args.summary.read_text() != payload:
        raise OSError(f"Could not verify {args.summary}")
    print(payload, end="")


if __name__ == "__main__":
    main()
