from __future__ import annotations

import unittest
from pathlib import Path

import torch

from model.utils.rotation_conversions import axis_angle_to_matrix
from script.eval_metrics.build_hot3d_c0_infill_bidirectional import (
    blend_c0_trajectories,
    one_sided_extrapolation_mode,
    resolve_run_paths,
    rollout_from_right_no_post,
    temporal_blend_weights,
)
from script.eval_metrics.compare_hot3d_c0_infill_segment_w_wa import (
    segment_outcomes,
)
from script.eval_metrics.hot3d_bidirectional import (
    build_all_anchor_metric_manifest_payload,
    build_visualization_manifest_payload,
)


class C0InfillBidirectionalTest(unittest.TestCase):
    def test_segment_outcomes_separate_joint_and_mixed_changes(self) -> None:
        rows = [
            {
                "candidate_minus_baseline": {
                    "w_mpjpe_mm": -1.0,
                    "wa_mpjpe_mm": -2.0,
                }
            },
            {
                "candidate_minus_baseline": {
                    "w_mpjpe_mm": 1.0,
                    "wa_mpjpe_mm": 2.0,
                }
            },
            {
                "candidate_minus_baseline": {
                    "w_mpjpe_mm": -1.0,
                    "wa_mpjpe_mm": 2.0,
                }
            },
        ]

        outcomes = segment_outcomes(rows)

        self.assertEqual(outcomes["w_improved"], 2)
        self.assertEqual(outcomes["wa_improved"], 1)
        self.assertEqual(outcomes["both_improved"], 1)
        self.assertEqual(outcomes["both_worsened"], 1)
        self.assertEqual(outcomes["mixed_or_unchanged"], 1)

    def test_standard_run_root_layout(self) -> None:
        source, no_post, output = resolve_run_paths(
            run_root=Path("experiment"),
            source_run=None,
            no_post_run=None,
            output_run=None,
        )

        self.assertEqual(source, Path("experiment/diffusion_inpaint_source/run"))
        self.assertEqual(no_post, Path("experiment/c0_missing_only/run"))
        self.assertEqual(output, Path("experiment/c0_bidirectional_anchored/run"))

    def test_explicit_run_path_overrides_standard_layout(self) -> None:
        source, no_post, output = resolve_run_paths(
            run_root=Path("experiment"),
            source_run=Path("custom/source"),
            no_post_run=None,
            output_run=None,
        )

        self.assertEqual(source, Path("custom/source"))
        self.assertEqual(no_post, Path("experiment/c0_missing_only/run"))
        self.assertEqual(output, Path("experiment/c0_bidirectional_anchored/run"))

    def test_run_paths_are_required_without_run_root(self) -> None:
        with self.assertRaisesRegex(ValueError, "--source-run"):
            resolve_run_paths(
                run_root=None,
                source_run=None,
                no_post_run=None,
                output_run=None,
            )

    def test_smoothstep_keeps_first_forward_and_last_backward(self) -> None:
        weights = temporal_blend_weights(5, curve="smoothstep")

        torch.testing.assert_close(
            weights,
            torch.tensor([0.0, 0.15625, 0.5, 0.84375, 1.0]),
        )

    def test_single_frame_gap_uses_equal_blend(self) -> None:
        torch.testing.assert_close(
            temporal_blend_weights(1),
            torch.tensor([0.5]),
        )

    def test_translation_and_rotation_follow_two_anchor_weights(self) -> None:
        forward_go = torch.zeros(3, 3)
        backward_go = torch.zeros(3, 3)
        backward_go[:, 2] = torch.pi / 2
        forward_transl = torch.zeros(3, 3)
        backward_transl = torch.tensor(
            [[2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [6.0, 0.0, 0.0]]
        )

        blended_go, blended_transl, weights = blend_c0_trajectories(
            forward_go,
            forward_transl,
            backward_go,
            backward_transl,
        )

        torch.testing.assert_close(weights, torch.tensor([0.0, 0.5, 1.0]))
        torch.testing.assert_close(
            blended_transl,
            torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [6.0, 0.0, 0.0]]),
        )
        expected_go = torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, torch.pi / 4], [0.0, 0.0, torch.pi / 2]]
        )
        torch.testing.assert_close(
            axis_angle_to_matrix(blended_go),
            axis_angle_to_matrix(expected_go),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_one_sided_extrapolation_modes_match_temporal_edges(self) -> None:
        self.assertEqual(
            one_sided_extrapolation_mode(4, None),
            ("forward_extrapolation_from_left", "left"),
        )
        self.assertEqual(
            one_sided_extrapolation_mode(None, 4),
            ("backward_extrapolation_from_right", "right"),
        )
        self.assertIsNone(one_sided_extrapolation_mode(None, None))
        self.assertIsNone(one_sided_extrapolation_mode(3, 4))

    def test_legacy_c0_vel_rollout_from_right(self) -> None:
        orientation = torch.zeros(5, 2, 3)
        orientation[:, 0, 2] = torch.tensor([0.0, 0.1, 0.2, 0.3, 0.4])
        velocity = torch.zeros(5, 2, 3)
        velocity[1:, 0, 0] = 1.0

        go, transl = rollout_from_right_no_post(
            "cam0_rel_c0_vel",
            orientation,
            velocity,
            anchor_index=4,
            start=1,
            end=4,
            side_index=0,
            anchor_global_orient_c0=torch.tensor([0.0, 0.0, 1.0]),
            anchor_transl_c0=torch.tensor([10.0, 0.0, 0.0]),
        )

        torch.testing.assert_close(
            transl,
            torch.tensor([[7.0, 0.0, 0.0], [8.0, 0.0, 0.0], [9.0, 0.0, 0.0]]),
        )
        torch.testing.assert_close(
            axis_angle_to_matrix(go),
            axis_angle_to_matrix(
                torch.tensor([[0.0, 0.0, 0.7], [0.0, 0.0, 0.8], [0.0, 0.0, 0.9]])
            ),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_previous_go_absolute_translation_rollout_from_right(self) -> None:
        orientation = torch.zeros(5, 2, 3)
        orientation[2:5, 0, 2] = torch.tensor([0.1, 0.2, 0.3])
        translation = torch.arange(30, dtype=torch.float32).reshape(5, 2, 3)

        go, transl = rollout_from_right_no_post(
            "cam0_prev_go_abs_transl",
            orientation,
            translation,
            anchor_index=4,
            start=1,
            end=4,
            side_index=0,
            anchor_global_orient_c0=torch.tensor([0.0, 0.0, 1.0]),
            anchor_transl_c0=torch.tensor([100.0, 100.0, 100.0]),
        )

        torch.testing.assert_close(transl, translation[1:4, 0])
        expected = torch.tensor([[0.0, 0.0, 0.4], [0.0, 0.0, 0.5], [0.0, 0.0, 0.7]])
        torch.testing.assert_close(
            axis_angle_to_matrix(go),
            axis_angle_to_matrix(expected),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_visualization_manifest_adds_only_one_sided_edge_gaps(self) -> None:
        anchored = {
            "sequence_count": 1,
            "selected_frames": 2,
            "processed_root": "/processed",
            "protocol": {"max_length": 60},
            "sequences": [
                {
                    "seq": "10",
                    "length": 6,
                    "segments": [
                        {
                            "start": 2,
                            "end_exclusive": 4,
                            "length": 2,
                            "side": "left",
                            "side_index": 0,
                            "left_anchor": 1,
                            "right_anchor": 4,
                        }
                    ],
                }
            ],
        }
        missing = {
            "processed_root": "/processed",
            "sequences": [
                {
                    "seq": "10",
                    "length": 6,
                    "frames": [{"large": "field is intentionally dropped"}],
                    "segments": [
                        {
                            "start": 0,
                            "end_exclusive": 1,
                            "length": 1,
                            "side": "right",
                            "side_index": 1,
                        }
                    ],
                },
                {
                    "seq": "20",
                    "length": 100,
                    "frames": [],
                    "segments": [
                        {
                            "start": 1,
                            "end_exclusive": 100,
                            "length": 99,
                            "side": "left",
                            "side_index": 0,
                        }
                    ],
                },
                {
                    "seq": "30",
                    "length": 6,
                    "frames": [],
                    "segments": [
                        {
                            "start": 0,
                            "end_exclusive": 6,
                            "length": 6,
                            "side": "left",
                            "side_index": 0,
                        },
                        {
                            "start": 1,
                            "end_exclusive": 5,
                            "length": 4,
                            "side": "right",
                            "side_index": 1,
                        },
                    ],
                },
            ],
        }

        payload = build_visualization_manifest_payload(anchored, missing)
        rows = {str(row["seq"]): row for row in payload["sequences"]}

        self.assertEqual(set(rows), {"10", "20"})
        self.assertEqual(payload["edge_extrapolation_segments"], 2)
        self.assertEqual(payload["edge_extrapolation_frames"], 100)
        seq10_edge = next(
            segment
            for segment in rows["10"]["segments"]
            if segment.get("extrapolation_mode") is not None
        )
        self.assertEqual(seq10_edge["right_anchor"], 1)
        self.assertEqual(seq10_edge["extrapolation_mode"], "backward_from_right")
        seq20_edge = rows["20"]["segments"][0]
        self.assertEqual(seq20_edge["left_anchor"], 0)
        self.assertEqual(seq20_edge["extrapolation_mode"], "forward_from_left")
        self.assertNotIn("frames", rows["20"])

    def test_all_anchor_metric_manifest_combines_and_splits_scopes(self) -> None:
        anchored = {
            "sequence_count": 1,
            "selected_segments": 1,
            "selected_frames": 2,
            "processed_root": "/processed",
            "protocol": {"max_length": 60},
            "sequences": [
                {
                    "seq": "10",
                    "length": 6,
                    "segments": [
                        {
                            "start": 2,
                            "end_exclusive": 4,
                            "length": 2,
                            "side": "left",
                            "side_index": 0,
                            "left_anchor": 1,
                            "right_anchor": 4,
                        }
                    ],
                }
            ],
        }
        missing = {
            "processed_root": "/processed",
            "sequences": [
                {
                    "seq": "10",
                    "length": 6,
                    "segments": [
                        {
                            "start": 0,
                            "end_exclusive": 1,
                            "length": 1,
                            "side": "right",
                            "side_index": 1,
                        }
                    ],
                },
                {
                    "seq": "20",
                    "length": 10,
                    "segments": [
                        {
                            "start": 5,
                            "end_exclusive": 10,
                            "length": 5,
                            "side": "left",
                            "side_index": 0,
                        }
                    ],
                },
                {
                    "seq": "30",
                    "length": 100,
                    "segments": [
                        {
                            "start": 1,
                            "end_exclusive": 100,
                            "length": 99,
                            "side": "left",
                            "side_index": 0,
                        }
                    ],
                },
                {
                    "seq": "40",
                    "length": 6,
                    "segments": [
                        {
                            "start": 0,
                            "end_exclusive": 6,
                            "length": 6,
                            "side": "right",
                            "side_index": 1,
                        }
                    ],
                },
            ],
        }

        payload = build_all_anchor_metric_manifest_payload(
            anchored,
            missing,
            max_length=60,
        )
        rows = {str(row["seq"]): row for row in payload["sequences"]}

        self.assertEqual(set(rows), {"10", "20"})
        self.assertEqual(payload["selected_segments"], 3)
        self.assertEqual(payload["selected_frames"], 8)
        self.assertEqual(
            payload["by_anchor_type"],
            {
                "two_sided": {"segments": 1, "hand_frames": 2},
                "left_only": {"segments": 1, "hand_frames": 5},
                "right_only": {"segments": 1, "hand_frames": 1},
            },
        )
        segments = [segment for row in rows.values() for segment in row["segments"]]
        self.assertEqual(
            {segment["anchor_type"] for segment in segments},
            {"two_sided", "left_only", "right_only"},
        )
        self.assertTrue(all(segment["bin"] == "short_1_15" for segment in segments))

    def test_rejects_mismatched_trajectory_shapes(self) -> None:
        with self.assertRaises(ValueError):
            blend_c0_trajectories(
                torch.zeros(2, 3),
                torch.zeros(2, 3),
                torch.zeros(3, 3),
                torch.zeros(2, 3),
            )


if __name__ == "__main__":
    unittest.main()
