from __future__ import annotations

import unittest

import torch

from model.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle
from script.eval_metrics.build_hot3d_abs_anchor_manifests import build_scope_payload
from script.eval_metrics.build_hot3d_c0_abs_single_anchor import (
    blend_global_orient_c0,
    compose_orientation_from_anchor,
    offset_aware_c0_to_world,
    select_segment_direction,
)
from script.eval_metrics.probe_hot3d_invisible_masks import (
    ANCHORED_REPORT_MASKS,
    build_anchored_masks,
)


class FakeManoRuntime:
    def geometry(
        self,
        _side: str,
        global_orient: torch.Tensor,
        _hand_pose: torch.Tensor,
        _betas: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rotation = axis_angle_to_matrix(global_orient)
        root = torch.einsum(
            "fij,j->fi",
            rotation,
            torch.tensor([0.08, -0.03, 0.02], dtype=rotation.dtype),
        )
        joints = root[:, None].expand(-1, 21, -1).clone()
        verts = root[:, None].expand(-1, 778, -1).clone()
        return joints, verts


class SingleAnchorOrientationTest(unittest.TestCase):
    def setUp(self) -> None:
        absolute = torch.tensor(
            [
                [0.03, -0.01, 0.00],
                [0.08, 0.02, -0.03],
                [0.12, -0.04, 0.02],
                [0.18, 0.01, 0.05],
                [0.21, 0.06, -0.02],
                [0.25, -0.02, 0.04],
            ],
            dtype=torch.float32,
        )
        rotation = axis_angle_to_matrix(absolute)
        delta_rotation = torch.eye(3).repeat(len(absolute), 1, 1)
        delta_rotation[1:] = rotation[:-1].transpose(-1, -2) @ rotation[1:]
        self.absolute = absolute
        self.delta = torch.zeros(len(absolute), 2, 3)
        self.delta[:, 0] = matrix_to_axis_angle(delta_rotation)

    def assert_same_rotation(
        self, actual: torch.Tensor, expected: torch.Tensor
    ) -> None:
        torch.testing.assert_close(
            axis_angle_to_matrix(actual),
            axis_angle_to_matrix(expected),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_left_forward_uses_only_preceding_anchor(self) -> None:
        actual = compose_orientation_from_anchor(
            self.delta,
            anchor_global_orient_c0=self.absolute[1],
            anchor_index=1,
            start=2,
            end=5,
            side_index=0,
            direction="left_forward",
        )
        self.assert_same_rotation(actual, self.absolute[2:5])

    def test_right_backward_inverts_adjacent_deltas(self) -> None:
        actual = compose_orientation_from_anchor(
            self.delta,
            anchor_global_orient_c0=self.absolute[5],
            anchor_index=5,
            start=2,
            end=5,
            side_index=0,
            direction="right_backward",
        )
        self.assert_same_rotation(actual, self.absolute[2:5])

    def test_direction_rejects_opposite_boundary(self) -> None:
        with self.assertRaises(IndexError):
            compose_orientation_from_anchor(
                self.delta,
                anchor_global_orient_c0=self.absolute[5],
                anchor_index=5,
                start=2,
                end=5,
                side_index=0,
                direction="left_forward",
            )

    def test_bidirectional_go_blend_uses_forward_then_backward_endpoints(self) -> None:
        forward = self.absolute[2:5]
        backward = self.absolute[2:5] + torch.tensor([0.1, -0.05, 0.03])
        blended, weights = blend_global_orient_c0(forward, backward)
        self.assert_same_rotation(blended[0], forward[0])
        self.assert_same_rotation(blended[-1], backward[-1])
        torch.testing.assert_close(weights, torch.tensor([0.0, 0.5, 1.0]))


class AbsoluteTranslationTest(unittest.TestCase):
    def test_offset_aware_c0_translation_preserves_physical_wrist(self) -> None:
        runtime = FakeManoRuntime()
        go_c0 = torch.tensor([[0.20, -0.10, 0.05], [-0.08, 0.12, 0.03]])
        transl_c0 = torch.tensor([[0.30, -0.12, 0.80], [0.25, 0.04, 0.72]])
        pose = torch.zeros(2, 45)
        betas = torch.zeros(2, 10)
        t_w2c0 = torch.eye(4)
        t_w2c0[:3, :3] = axis_angle_to_matrix(torch.tensor([0.0, 0.2, -0.1]))
        t_w2c0[:3, 3] = torch.tensor([0.3, -0.2, 0.1])

        go_w, transl_w = offset_aware_c0_to_world(
            runtime,
            side="left",
            global_orient_c0=go_c0,
            transl_c0=transl_c0,
            hand_pose=pose,
            betas=betas,
            t_w2c0=t_w2c0,
        )
        joints_c0, _ = runtime.geometry("left", go_c0, pose, betas)
        joints_w, _ = runtime.geometry("left", go_w, pose, betas)
        expected_wrist_w = (
            torch.einsum(
                "ij,fj->fi",
                torch.linalg.inv(t_w2c0)[:3, :3],
                joints_c0[:, 0] + transl_c0,
            )
            + torch.linalg.inv(t_w2c0)[:3, 3]
        )
        torch.testing.assert_close(joints_w[:, 0] + transl_w, expected_wrist_w)


class ManifestScopeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.missing = {
            "protocol": "synthetic",
            "sequences": [
                {
                    "seq": "1",
                    "length": 10,
                    "segments": [
                        {
                            "side": "left",
                            "side_index": 0,
                            "start": 0,
                            "end_exclusive": 2,
                        },
                        {
                            "side": "left",
                            "side_index": 0,
                            "start": 3,
                            "end_exclusive": 5,
                        },
                        {
                            "side": "right",
                            "side_index": 1,
                            "start": 8,
                            "end_exclusive": 10,
                        },
                    ],
                },
                {
                    "seq": "2",
                    "length": 100,
                    "segments": [
                        {
                            "side": "right",
                            "side_index": 1,
                            "start": 0,
                            "end_exclusive": 100,
                        }
                    ],
                },
                {
                    "seq": "3",
                    "length": 100,
                    "segments": [
                        {
                            "side": "right",
                            "side_index": 1,
                            "start": 5,
                            "end_exclusive": 75,
                        }
                    ],
                },
            ],
        }

    def selected(self, scope: str) -> int:
        return int(
            build_scope_payload(self.missing, scope=scope, max_gap=60)[
                "selected_segments"
            ]
        )

    def test_disjoint_and_available_scopes(self) -> None:
        self.assertEqual(self.selected("all_predictable"), 3)
        self.assertEqual(self.selected("two_sided"), 1)
        self.assertEqual(self.selected("left_available"), 2)
        self.assertEqual(self.selected("right_available"), 2)
        self.assertEqual(self.selected("left_edge_only"), 1)
        self.assertEqual(self.selected("right_edge_only"), 1)

    def test_all_predictable_prefers_left_and_falls_back_to_right(self) -> None:
        self.assertEqual(
            select_segment_direction(
                "all_predictable", {"left_anchor": 2, "right_anchor": 5}
            ),
            "left_forward",
        )
        self.assertEqual(
            select_segment_direction(
                "all_predictable", {"left_anchor": None, "right_anchor": 5}
            ),
            "right_backward",
        )
        self.assertIsNone(
            select_segment_direction(
                "all_predictable", {"left_anchor": None, "right_anchor": None}
            )
        )

    def test_no_gap_limit_keeps_over_60_but_still_rejects_no_anchor(self) -> None:
        payload = build_scope_payload(
            self.missing,
            scope="all_predictable",
            max_gap=None,
        )
        selected = [
            segment
            for row in payload["sequences"]
            for segment in row["segments"]
        ]
        self.assertEqual(len(selected), 4)
        self.assertEqual(
            [segment["length"] for segment in selected if segment["bin"] == "over_60"],
            [70],
        )

    def test_over_60_mask_is_in_all_but_not_le60(self) -> None:
        masks = build_anchored_masks(
            torch.ones(100, 2, dtype=torch.bool),
            {
                "segments": [
                    {
                        "start": 5,
                        "end_exclusive": 75,
                        "side_index": 1,
                        "bin": "over_60",
                        "anchor_type": "two_sided",
                    }
                ]
            },
            report_only=True,
        )
        self.assertEqual(int(masks["anchored_over_60"].sum()), 70)
        self.assertEqual(int(masks["anchored_anchor_all"].sum()), 70)
        self.assertEqual(int(masks["anchored_le60"].sum()), 0)

    def test_report_only_masks_preserve_ranges_and_skip_diagnostics(self) -> None:
        selected = {
            "segments": [
                {
                    "start": 1,
                    "end_exclusive": 4,
                    "side_index": 0,
                    "bin": "short_1_15",
                    "anchor_type": "two_sided",
                },
                {
                    "start": 5,
                    "end_exclusive": 21,
                    "side_index": 1,
                    "bin": "medium_16_30",
                    "anchor_type": "left_only",
                },
            ]
        }
        masks = build_anchored_masks(
            torch.ones(25, 2, dtype=torch.bool),
            selected,
            report_only=True,
        )
        self.assertEqual(tuple(masks), ANCHORED_REPORT_MASKS)
        self.assertTrue(
            torch.equal(
                masks["anchored_short_1_15"],
                masks["anchored_le15"],
            )
        )
        self.assertTrue(
            torch.equal(
                masks["anchored_anchor_all"],
                masks["anchored_le60"],
            )
        )
        self.assertNotIn("anchored_anchor_two_sided", masks)


if __name__ == "__main__":
    unittest.main()
