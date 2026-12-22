from __future__ import annotations

import unittest
import torch

from model.conditioning.target_extractor import resolve_multi_object_coord_xyz
from model.hand_denoiser import HandDenoiser
from model.network.cfg_sampler import ClassifierFreeSampleModel


class MultiObjectXYZInjectionTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def _build_small_denoiser(self, injection_backend: str = "legacy") -> HandDenoiser:
        return HandDenoiser(
            output_dim=230,
            xt_dim=230,
            max_len=16,
            latent_dim=64,
            num_layers=2,
            num_heads=4,
            scene_token_dim=64,
            num_scene_tokens=16,
            encoded_text_dim=64,
            max_text_len=12,
            context_ca_strategy="split",
            text_ca_mode="all",
            scene_ca_mode="all",
            text_ca_use_rope=False,
            scene_ca_use_rope=False,
            context_ca_use_rope=False,
            allow_empty_context_mask=True,
            mask_null_coord_token=True,
            coord_token_mode="append_text_xyz",
            max_coord_slots=8,
            coord_xyz_bands=6,
            injection_backend=injection_backend,
            scene_prompt_fusion_layers=(1 if injection_backend == "sinkfree_gated" else 0),
            sinkfree_use_residual_gates=False,
            pred_cam_parameterization="direct",
            pred_cam_stats_path=None,
        ).eval()

    def test_resolve_xyz_respects_valid_hw_and_recovers_depth_holes(self) -> None:
        # Mixed-aspect batch: sample 0 is 10x10 padded to 10x20; sample 1 is full 10x20
        xyz_map = torch.zeros(2, 3, 10, 20, dtype=torch.float32)
        # Put object A of sample 0 at unpadded u=0.8 -> x_px = round(0.8 * 9) = 7 (NOT 0.8 * 19 = 15!)
        xyz_map[0, :, 4:7, 6:9] = torch.tensor([0.12, -0.05, 0.45]).view(3, 1, 1)
        # Put a depth hole (0,0,0) right at exact center (5, 7) and background (2.5m) at corner (4, 6)
        xyz_map[0, :, 5, 7] = 0.0
        xyz_map[0, :, 4, 6] = torch.tensor([0.8, 0.8, 2.50])

        # Sample 1 has 2 objects at (y=2, x=4) and (y=8, x=16)
        xyz_map[1, :, 1:4, 3:6] = torch.tensor([-0.20, 0.10, 0.38]).view(3, 1, 1)
        xyz_map[1, :, 7:10, 15:18] = torch.tensor([0.25, 0.04, 0.52]).view(3, 1, 1)

        coord_ratio = torch.tensor(
            [
                [[7.0 / 9.0, 5.0 / 9.0], [0.0, 0.0]],
                [[4.0 / 19.0, 2.0 / 9.0], [16.0 / 19.0, 8.0 / 9.0]],
            ],
            dtype=torch.float32,
        )
        coord_mask = torch.tensor([[True, False], [True, True]], dtype=torch.bool)
        valid_hw = torch.tensor([[10, 10], [10, 20]], dtype=torch.long)

        resolved_xyz, valid = resolve_multi_object_coord_xyz(
            batch_size=2,
            device=torch.device("cpu"),
            coord_ratio=coord_ratio,
            coord_mask=coord_mask,
            scene_xyz_resized=xyz_map,
            scene_valid_hw=valid_hw,
            patch_radius=1,
        )
        self.assertEqual(tuple(resolved_xyz.shape), (2, 2, 3))
        self.assertTrue(torch.equal(valid, coord_mask))
        torch.testing.assert_close(
            resolved_xyz[0, 0],
            torch.tensor([0.12, -0.05, 0.45]),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            resolved_xyz[0, 1],
            torch.zeros(3),
            atol=1e-6,
            rtol=0.0,
        )
        torch.testing.assert_close(
            resolved_xyz[1, 0],
            torch.tensor([-0.20, 0.10, 0.38]),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            resolved_xyz[1, 1],
            torch.tensor([0.25, 0.04, 0.52]),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_explicit_multi_xyz_gradients_and_slot_order_sensitivity(self) -> None:
        for backend in ("legacy", "sinkfree_gated"):
            denoiser = self._build_small_denoiser(injection_backend=backend)
            # Ensure non-zero output head weights so gradients and slot differences propagate cleanly
            for p in denoiser.parameters():
                if p.ndim >= 2 and float(p.abs().max()) == 0.0:
                    torch.nn.init.normal_(p, mean=0.0, std=0.02)

            B, L = 2, 8
            x_t = torch.randn(B, L, 230)
            t = torch.tensor([100, 250], dtype=torch.long)
            coord_xyz = torch.tensor(
                [
                    [[-0.18, 0.05, 0.35], [0.22, -0.04, 0.48], [0.02, 0.15, 0.60]],
                    [[-0.10, 0.00, 0.40], [0.15, 0.08, 0.44], [0.99, 0.99, 0.99]],
                ],
                dtype=torch.float32,
                requires_grad=True,
            )
            coord_xyz_mask = torch.tensor(
                [[True, True, True], [True, True, False]],
                dtype=torch.bool,
            )
            span_mask = torch.zeros(B, 3, 12, dtype=torch.bool)
            span_mask[:, 0, 2:4] = True  # "object A"
            span_mask[:, 1, 6:8] = True  # "object B"
            span_mask[:, 2, 9:11] = True  # "object C"

            y = {
                "f_cond": torch.randn(B, L, 128),
                "encoded_text": torch.randn(B, 12, 64),
                "scene_tokens": torch.randn(B, 1, 16, 64),
                "has_text_sample": torch.ones(B, dtype=torch.bool),
                "has_scene_sample": torch.ones(B, dtype=torch.bool),
                "has_coord_sample": torch.ones(B, dtype=torch.bool),
                "coord_xyz": coord_xyz,
                "coord_xyz_mask": coord_xyz_mask,
                "target_token_span_mask": span_mask,
                "mask": torch.ones(B, L, dtype=torch.bool),
                "length": torch.full((B,), L, dtype=torch.long),
            }
            out = denoiser(x_t, t, y)
            loss = (out["pred_x_start"] ** 2).mean()
            loss.backward()

            self.assertIsNotNone(coord_xyz.grad)
            # Sample 0 slots 0,1,2 and Sample 1 slots 0,1 all receive active 3D gradient
            for s_idx in (0, 1, 2):
                self.assertGreater(float(coord_xyz.grad[0, s_idx].abs().sum()), 0.0)
            for s_idx in (0, 1):
                self.assertGreater(float(coord_xyz.grad[1, s_idx].abs().sum()), 0.0)
            # Masked-out slot (sample 1, slot 2) receives identically 0 gradient
            torch.testing.assert_close(
                coord_xyz.grad[1, 2],
                torch.zeros(3),
                atol=1e-12,
                rtol=0.0,
            )

            # Swapping Object A and Object B 3D coordinates must change output (not permutation-collapsed!)
            with torch.no_grad():
                swapped_xyz = coord_xyz.detach().clone()
                swapped_xyz[:, [0, 1]] = swapped_xyz[:, [1, 0]]
                y_swapped = dict(y, coord_xyz=swapped_xyz)
                out_swapped = denoiser(x_t, t, y_swapped)
                diff = float((out["pred_x_start"] - out_swapped["pred_x_start"]).abs().max())
                self.assertGreater(diff, 1e-5)

    def test_cfg_uncond_masks_out_multi_xyz_coordinates(self) -> None:
        denoiser = self._build_small_denoiser(injection_backend="sinkfree_gated")
        for p in denoiser.parameters():
            if p.ndim >= 2 and float(p.abs().max()) == 0.0:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)

        cfg_model = ClassifierFreeSampleModel(denoiser, strict_text_uncond=True)
        B, L = 1, 6
        x_t = torch.randn(B, L, 230)
        t = torch.tensor([200], dtype=torch.long)
        y_base = {
            "f_cond": torch.randn(B, L, 128),
            "f_uncond": torch.zeros(B, L, 128),
            "encoded_text": torch.randn(B, 12, 64),
            "scene_tokens": torch.randn(B, 1, 16, 64),
            "has_text_sample": torch.ones(B, dtype=torch.bool),
            "has_scene_sample": torch.ones(B, dtype=torch.bool),
            "has_coord_sample": torch.zeros(B, dtype=torch.bool),  # uncond state
            "coord_xyz": torch.tensor([[[-0.2, 0.1, 0.4], [0.2, -0.1, 0.5]]]),
            "coord_xyz_mask": torch.ones(B, 2, dtype=torch.bool),
            "mask": torch.ones(B, L, dtype=torch.bool),
            "length": torch.full((B,), L, dtype=torch.long),
        }
        with torch.no_grad():
            out_a = denoiser(x_t, t, y_base)["pred_x_start"]
            y_shifted = dict(
                y_base,
                coord_xyz=torch.tensor([[[0.9, -0.8, 1.5], [-0.7, 0.6, 2.2]]]),
            )
            out_b = denoiser(x_t, t, y_shifted)["pred_x_start"]
            torch.testing.assert_close(out_a, out_b, atol=1e-7, rtol=0.0)

            # With guidance scale > 1 and has_coord_sample=True, CFG runs end-to-end cleanly
            y_cfg = dict(y_base, has_coord_sample=torch.ones(B, dtype=torch.bool), scale=2.5)
            out_cfg = cfg_model(x_t, t, y_cfg)["pred_x_start"]
            self.assertEqual(tuple(out_cfg.shape), (B, L, 230))


if __name__ == "__main__":
    unittest.main()
