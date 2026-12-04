"""CPU regression checks. Run with shared_audio Python and -B."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

project = Path(__file__).resolve().parents[1]
default_source = project / "src"
if not default_source.exists():
    default_source = project / "hssd_research_snapshot"
sys.path[:0] = [os.environ.get("HSSD_AUDIT_SOURCE", str(default_source)), str(project / "archive/hssd")]

import eval_colleague_ckpt as ckpt
import finetune_twin_align as finetune
import lite_eval
import pairwise_lite
import stage3_adapt
import stage4_bidir
from acoustic_branch.features import roll_features
from colleague_encoder_eval import assemble
from common import paired_ci, paired_scene_ci, query_pose_indices, require_query_order, require_scenes
from furnished_bank_cycle19 import passed, win_grade
from furnished_bank_eval import verify_record
from fusion_rules import rules, select_gate


def expect_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} should reject these inputs")


def test_roll_and_lite_validity():
    e = np.arange(2 * 6 * 2).reshape(2, 6, 1, 2)
    c = np.arange(2 * 2 * 6 * 2).reshape(2, 2, 6, 2, 1)
    n = np.arange(12).reshape(2, 6, 1)
    for shift in range(6):
        er, cr, nr = ckpt.rolled(e, c, n, shift)
        for i in range(len(e)):
            se, sc = roll_features(e[i], c[i], shift)
            np.testing.assert_array_equal(er[i], se)
            np.testing.assert_array_equal(cr[i], sc)
            np.testing.assert_array_equal(nr[i], np.roll(n[i], shift, axis=0))
    cache = dict(energy=e, coherence=c, xyz=np.array([[0., 0., 0.], [2., 0., 0.]]),
                 valid=np.array([False, True]), q_valid=np.array([True, False]),
                 q_xyz=np.array([[.1, 0., 0.], [2., 0., 0.]]), q_energy=e, q_coherence=c)
    with patch.object(lite_eval, "embed", side_effect=lambda _, E, C: np.ones((len(E), 1))):
        err, rank = lite_eval.evaluate(None, cache)
    np.testing.assert_allclose(err, [1.9])
    np.testing.assert_array_equal(rank, [1])


def test_mask_is_bound_to_model():
    class Encoder(torch.nn.Module):
        def forward(self, e, c, n):
            return n.flatten(1)

    with (patch.object(ckpt, "load_model", side_effect=Encoder),
          patch.object(torch, "load", return_value={"model": {}, "mask": "drop_N"})):
        masked, bank = ckpt.get_pair("masked.pt:bank")
        e = np.ones((2, 6, 1, 2), dtype=np.float32)
        c = np.ones((2, 2, 6, 2, 1), dtype=np.float32)
        n = np.ones((2, 6, 1), dtype=np.float32)
        np.testing.assert_array_equal(ckpt.enc(masked, e, c, n), 0)
        np.testing.assert_array_equal(ckpt.enc(bank, e, c, n), 1)


def test_split_and_row_contracts():
    truth = np.array([[0., 0., 0.], [2., 1., 90.], [5., 3., 180.]])
    xyz = np.array([[5., 0., 3.], [0., 0., 0.]])
    np.testing.assert_array_equal(query_pose_indices(truth, xyz, [-180, 360]), [2, 0])
    expect_value_error(require_query_order, truth, xyz, [-180, 360])
    expect_value_error(require_scenes, "train", ["outside-train"])
    with tempfile.TemporaryDirectory() as directory:
        unexpected = Path(directory) / "outside-train.npz"
        unexpected.write_bytes(b"must reject scene before loading")
        with patch.object(finetune, "FEAT", Path(directory)):
            expect_value_error(finetune.load_scenes)
        grid = np.ones((2, 21), dtype=bool)
        a, b = Path(directory) / "a.npz", Path(directory) / "b.npz"
        np.savez(a, one=grid, two=grid)
        np.savez(b, one=grid)
        expect_value_error(pairwise_lite.compare, a, b)
    shard = np.zeros((6, 6, 128), dtype=np.float32)
    assert assemble([(0, shard)], 1).shape == (1, 36, 128)
    expect_value_error(assemble, [(0, shard[:5])], 1)
    expect_value_error(assemble, [(0, shard), (0, shard)], 1)


def test_fusion_gate_and_ci():
    vision = np.ones((2, 36))
    acoustic = vision.copy()
    acoustic[1, 0] = 2
    score, threshold, confident, unsure = select_gate(
        [(acoustic, vision, np.array([3., 0.]))], rules()["linear"][1])
    assert score == 1 and threshold == 0 and confident == unsure
    base = np.r_[np.zeros(40), np.ones(40)]
    delta = 1 - base
    scenes = np.repeat(["a", "b"], 40)
    assert paired_scene_ci(delta, base, scenes, scenes) == [-1., 1.]
    assert paired_ci(delta, base)[0] > -1.
    expect_value_error(paired_scene_ci, delta, base, scenes, scenes[::-1])


def test_render_receipt_and_win_grade():
    schedule = dict(scene_id="val-scene", split="val", scene_sha256="geo", acoustics={},
                    microphone_angles_rad=[])
    pose = dict(pose_id=1, centre_xyz_m=[1., 2., 3.])
    meta = schedule | pose | dict(role="Observed", geometry_kind="furnished_native_scene",
                                  geometry_sha256="geo", schedule_sha256="schedule",
                                  base_acoustic_yaw_deg=0, acoustic_threads=2, cpu_only=True)
    verify_record("record", meta, pose, schedule, "schedule")
    expect_value_error(verify_record, "record", meta | {"acoustic_threads": 1}, pose, schedule, "schedule")
    gate = dict(acoustic_scenes_at_least_10pt=3, fused_positive_scenes=3,
                fused_macro_positive=True, reverse_control_negative_on_every_scene=True)
    assert passed(gate) and win_grade(gate) == 1


def test_stage_initialization_and_shuffle():
    first = stage3_adapt.seeded_model(7, stage3_adapt.Fusion, .1, audio=True)
    saved = torch.get_rng_state().clone()
    stage4_bidir.set_scene_permutations([SimpleNamespace(n=31)], True, 9)
    assert torch.equal(saved, torch.get_rng_state())
    torch.rand(5)
    second = stage3_adapt.seeded_model(7, stage3_adapt.Fusion, .1, audio=True)
    assert torch.equal(first.pq.V, second.pq.V)
    assert not torch.equal(first.pq.V, stage3_adapt.seeded_model(8, stage3_adapt.Fusion, .1, audio=True).pq.V)


if __name__ == "__main__":
    for test in (test_roll_and_lite_validity, test_mask_is_bound_to_model,
                 test_split_and_row_contracts, test_fusion_gate_and_ci,
                 test_render_receipt_and_win_grade, test_stage_initialization_and_shuffle):
        test()
        print(test.__name__, "passed")
