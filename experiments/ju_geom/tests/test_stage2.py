"""CPU geometry checks runnable with shared_audio Python and -B."""
import sys
from pathlib import Path

import numpy as np
import torch

project = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(project / "src"), str(project / "archive/hssd")]
from recover_rays import fit_query                     # noqa: E402
from stage2_features import build_query, wrap_bins     # noqa: E402


def synthetic_bank(n_cells=400, seed=0):
    rng = np.random.default_rng(seed)
    # DESDF-like windows: positive ranges, 11 neighbouring bearings per (cell, yaw)
    base = rng.uniform(0.5, 8.0, size=(n_cells, 36))
    W = np.stack([np.roll(base, -(k - 5), axis=1) for k in range(11)], axis=2)   # (cells, 36, 11)
    return W


def test_ray_recovery_is_exact_on_noise_free_scores():
    W = synthetic_bank()
    rng = np.random.default_rng(1)
    r_true = rng.uniform(1.0, 6.0, 11); s_true = rng.uniform(0.1, 0.5, 11)
    v = -(np.abs(W - r_true) / s_true).sum(-1) / 40
    z = ((v - v.mean()) / v.std()).reshape(-1)
    r, beta, rmse = fit_query(z, W.reshape(-1, 11), torch.device("cpu"), n_sub=len(z))
    assert rmse < 1e-3
    assert np.abs(r - r_true).max() < 0.02
    ratio = (1 / beta) / (1 / beta).mean(); true_ratio = s_true / s_true.mean()
    assert np.abs(ratio - true_ratio).max() < 0.05


def test_first_candidate_is_fixed_fusion_argmax():
    rng = np.random.default_rng(2)
    n = 300
    xy = rng.uniform(0, 10, size=(n, 2)); zv = rng.normal(size=(n, 36)); za = rng.normal(size=(n, 36))
    W = synthetic_bank(n)
    for w0 in (0.0, 0.1, 0.5, 1.0):
        cells, y, F = build_query(zv, za, xy, W, np.full(11, 2.0), np.ones(11), w0, M=20)
        f0 = (1 - w0) * zv + w0 * za
        c, yy = np.unravel_index(f0.argmax(), f0.shape)
        assert cells[0] == c and y[0] == yy
        assert np.isclose(F[0, 2], f0[c, yy])          # F0 column 2 is the raw f0


def test_heading_relative_ranges_and_yaw_wrap():
    assert wrap_bins(35, 0) == 1 and wrap_bins(0, 18) == 18 and wrap_bins(3, 33) == 6
    rng = np.random.default_rng(3)
    n = 50
    xy = np.stack([np.arange(n) * 3.0, np.zeros(n)], 1)
    W = synthetic_bank(n)
    zv = np.full((n, 36), -5.0); zv[7, 12] = 5.0          # one dominant candidate at yaw bin 12
    za = np.zeros((n, 36))
    cells, y, F = build_query(zv, za, xy, W, np.full(11, 2.0), np.ones(11), 0.0, M=5)
    assert cells[0] == 7 and y[0] == 12
    fov = np.r_[np.arange(0, 6), np.arange(31, 36)]
    rel = np.roll(W[7, :, 5], -12)
    assert np.isclose(F[0, 17], rel[fov].mean())           # F3 in-FoV mean range at the heading


def test_reflection_timing_and_visible_suppression():
    from stage2_features import template, local_minima, reflection_features, NB
    # co-located source/receiver: a wall 1.715 m away returns at 2d/c = 10 ms -> bin (10 - 2) / 0.5 = 16
    assert int(template([1.715]).argmax()) == 16
    # only interior minima of the predicted fan count as visible first-order feet
    assert list(local_minima(np.array([1.0, 2, 3, 4, 5]), circular=False)) == []
    rays = np.array([3, 2.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6.0])     # visible wall foot at 2 m
    rel = np.full((1, 36), 6.0); rel[0, 0] = 2.0; rel[0, 18] = 3.0     # candidate: wall 2 m ahead, 3 m behind
    env = template([2.0]) + template([3.0])
    F = reflection_features(env / env.max(), rel, rays)
    # the complementary envelope keeps the 3 m (out-of-view) arrival and drops the visible 2 m one
    assert F[0, 3] > F[0, 2]


if __name__ == "__main__":
    for test in (test_ray_recovery_is_exact_on_noise_free_scores,
                 test_first_candidate_is_fixed_fusion_argmax,
                 test_heading_relative_ranges_and_yaw_wrap,
                 test_reflection_timing_and_visible_suppression):
        test()
        print(test.__name__, "passed")
