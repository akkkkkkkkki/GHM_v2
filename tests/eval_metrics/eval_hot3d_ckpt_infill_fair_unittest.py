from __future__ import annotations

import unittest

import torch

from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (
    aggregate,
    audit_controlled_sample,
    ddim_original_timesteps,
    gap_bin,
    interpolation_params,
    mask_sha256,
    nearest_observation,
    row_observed_mask,
    row_target_mask,
    score_one,
    selected_manifest,
    sequence_segments,
)
from script.eval_metrics.run_hot3d_diffusion_inpaint_model import (
    build_representation_fair_known_motion_mask,
    resolve_ddim_start,
)


class _Endecoder:
    motion_dim_per_hand = 8
    indices_per_hand = {"delta_global_orient_prev_r6d": torch.arange(2, 4)}


class _DiffusionGrid:
    num_timesteps = 20
    original_num_steps = 1000
    timestep_map = [round(index * 999 / 19) for index in range(20)]


class FairInfillTests(unittest.TestCase):
    def test_ddim_schedule_is_auditable_and_one_step_is_t0(self):
        self.assertEqual(ddim_original_timesteps(1), [0])
        self.assertEqual(ddim_original_timesteps(2), [999, 0])
        self.assertEqual(ddim_original_timesteps(5), [999, 749, 500, 250, 0])

    def test_equal_gap_macro_does_not_weight_longer_gap_more(self):
        pred = torch.zeros(4, 2, 21, 3)
        gt = torch.zeros_like(pred)
        pred[0, 1, :, 0] = 1.0
        requested = torch.zeros(4, 2, dtype=torch.bool)
        requested[:, 1] = True
        observed = torch.zeros_like(requested)
        row = {
            "segments": [
                {"start": 0, "end_exclusive": 1, "side_index": 1},
                {"start": 1, "end_exclusive": 4, "side_index": 1},
            ]
        }

        result = score_one(pred, gt, requested, observed, row)

        self.assertAlmostEqual(result["mpjpe_abs_mm"], 250.0, places=4)
        self.assertAlmostEqual(result["gap_macro_mpjpe_abs_mm"], 500.0, places=4)
        self.assertEqual(result["requested_gaps"], 2)
        self.assertEqual(result["valid_gaps"], 2)

        other = dict(result)
        other["gap_macro_mpjpe_abs_mm"] = 200.0
        other["requested_gaps"] = 1
        other["valid_gaps"] = 1
        combined = aggregate([result, other])
        self.assertAlmostEqual(
            combined["gap_macro_mpjpe_abs_mm"], (500.0 * 2 + 200.0) / 3, places=4
        )

    def test_regression_warm_start_resolves_to_nearest_grid_timestep(self):
        start = resolve_ddim_start(
            _DiffusionGrid(),
            init_mode="regression",
            warm_start_timestep=100,
        )
        self.assertEqual(start["actual_original_timestep"], 105)
        self.assertEqual(start["active_start_index"], 2)
        self.assertEqual(start["skip_timesteps"], 17)
        self.assertEqual(start["effective_denoise_steps"], 3)

    def test_noise_init_uses_whole_grid_and_rejects_warm_start(self):
        start = resolve_ddim_start(
            _DiffusionGrid(), init_mode="noise", warm_start_timestep=None
        )
        self.assertEqual(start["actual_original_timestep"], 999)
        self.assertEqual(start["effective_denoise_steps"], 20)
        with self.assertRaisesRegex(ValueError, "only valid"):
            resolve_ddim_start(
                _DiffusionGrid(), init_mode="noise", warm_start_timestep=100
            )

    def test_target_segments_and_nearest_actual_observation(self):
        target = torch.zeros(8, 2, dtype=torch.bool)
        target[2:4, 1] = True
        self.assertEqual(sequence_segments(target), [(2, 4, 1)])
        observed = torch.zeros_like(target)
        observed[0, 1] = True
        observed[6, 1] = True
        self.assertEqual(
            nearest_observation(observed, 2, 4, 1),
            (0, 6, "two_sided"),
        )

    def test_length_bins_do_not_drop_long_gaps(self):
        self.assertEqual(gap_bin(1), "short_1_15")
        self.assertEqual(gap_bin(16), "medium_16_30")
        self.assertEqual(gap_bin(31), "long_31_60")
        self.assertEqual(gap_bin(61), "extra_long_61_plus")

    def test_delta_clamp_requires_both_observed_endpoints(self):
        observed = torch.tensor(
            [[[True, False], [False, True], [True, True], [True, False]]]
        )
        mask = build_representation_fair_known_motion_mask(
            observed, _Endecoder(), "cam0_prev_go_abs_transl"
        )
        # Ordinary per-frame fields follow the current observation.
        self.assertTrue(mask[0, 2, 0])
        self.assertTrue(mask[0, 1, 8])
        # Delta fields require t and t-1 observations for the same hand.
        self.assertFalse(mask[0, 2, 2])
        self.assertTrue(mask[0, 3, 2])
        self.assertFalse(mask[0, 1, 10])
        self.assertTrue(mask[0, 2, 10])

    def test_absolute_encoding_uses_per_frame_observation(self):
        observed = torch.tensor([[[True, False], [False, True]]])
        mask = build_representation_fair_known_motion_mask(
            observed, _Endecoder(), "cam0_abs_go_abs_transl"
        )
        self.assertTrue(mask[0, 0, :8].all())
        self.assertFalse(mask[0, 0, 8:].any())
        self.assertTrue(mask[0, 1, 8:].all())

    def test_interpolation_and_one_sided_hold(self):
        length = 6
        target = torch.zeros(length, 2, dtype=torch.bool)
        target[2:4, 1] = True
        direct = {
            "hand_pose": torch.zeros(length, 2, 45),
            "betas": torch.zeros(length, 2, 10),
            "global_orient_c0": torch.zeros(length, 2, 3),
            "transl_c0": torch.zeros(length, 2, 3),
        }
        direct["transl_c0"][1, 1, 0] = 1
        direct["transl_c0"][4, 1, 0] = 4
        row = {
            "length": length,
            "target_indices": {"left": [], "right": [2, 3]},
            "target_mask_sha256": mask_sha256(target),
            "segments": [
                {
                    "start": 2,
                    "end_exclusive": 4,
                    "side_index": 1,
                    "left_observation": 1,
                    "right_observation": 4,
                }
            ],
        }
        self.assertTrue(torch.equal(row_target_mask(row), target))
        values, valid = interpolation_params(direct, row, target)
        torch.testing.assert_close(
            values["transl_c0"][2:4, 1, 0], torch.tensor([2.0, 3.0])
        )
        self.assertTrue(valid[2:4, 1].all())

    def test_controlled_input_audit_rejects_target_leakage(self):
        length = 3
        target = torch.tensor([[False, False], [True, False], [False, False]])
        observed = torch.tensor([[True, True], [False, True], [True, True]])
        row = {
            "seq": "1",
            "length": length,
            "target_indices": {"left": [1], "right": []},
            "observed_indices": {"left": [0, 2], "right": [0, 1, 2]},
            "target_mask_sha256": mask_sha256(target),
            "observed_mask_sha256": mask_sha256(observed),
        }
        sample = {
            "length": length,
            "bbx_xys": torch.zeros(length, 2, 3),
            "f_imgseq": torch.zeros(length, 2, 4),
            "kp2d": torch.zeros(length, 2, 21, 3),
            "wrist": torch.full((length, 2, 2), float("nan")),
            "mano_params_c": {"pose": torch.zeros(length, 2, 45)},
            "mano_params_w": {"pose": torch.zeros(length, 2, 45)},
            "joints_3d_c": torch.zeros(length, 2, 21, 3),
            "mask": {
                "has_bbx_mask": observed.clone(),
                "has_f_imgseq_mask": observed.clone(),
                "has_wrist_mask": torch.zeros(length, 2, dtype=torch.bool),
                "has_mano": False,
                "has_mano0_mask": torch.zeros(2, dtype=torch.bool),
                "mano0_valid_mask": torch.zeros(2, dtype=torch.bool),
            },
        }
        torch.testing.assert_close(row_observed_mask(row), observed)
        audit_controlled_sample(sample, row)
        sample["f_imgseq"][1, 0, 0] = 1
        with self.assertRaisesRegex(RuntimeError, "Target crop feature leaked"):
            audit_controlled_sample(sample, row)

    def test_all_test_population_and_common70_subset(self):
        rows = [
            {
                "seq": "11",
                "in_common70": True,
                "target_frames": 1,
                "segments": [{}],
                "target_mask_sha256": "target-11",
                "observed_mask_sha256": "observed-11",
            },
            {
                "seq": "340",
                "in_common70": False,
                "target_frames": 2,
                "segments": [{}, {}],
                "target_mask_sha256": "target-340",
                "observed_mask_sha256": "observed-340",
            },
        ]
        manifest = {
            "selection_sha256": "all-test",
            "common70_selection_sha256": "common70",
            "sequences": rows,
        }
        all_test = selected_manifest(manifest, None, None, "all_test")
        common70 = selected_manifest(manifest, None, None, "common70")
        self.assertEqual(
            [row["seq"] for row in all_test["sequences"]], ["11", "340"]
        )
        self.assertEqual([row["seq"] for row in common70["sequences"]], ["11"])
        self.assertNotEqual(all_test["subset_sha256"], common70["subset_sha256"])


if __name__ == "__main__":
    unittest.main()
