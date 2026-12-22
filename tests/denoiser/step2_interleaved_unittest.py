"""Unit tests for Step 2 Interleaved Visual+3D Targets, Route A (Sink-Free Gated Fusion),
and Route B (MMDiT Joint Attention)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

from dataset.runtime.batching import _pad_sequence_tensors
from dataset.runtime.sidecars import SlidingCoordinateStore, SlidingInterleavedPromptStore
from model.hand_denoiser import HandDenoiser
from script.train_minimal import build_cfg, parse_args


class Step2InterleavedTest(unittest.TestCase):
    def _make_dummy_inputs(self, B: int = 2, L: int = 16, N_scene: int = 64):
        torch.manual_seed(7)
        x_t = torch.randn(B, L, 230, requires_grad=True)
        timesteps = torch.tensor([10, 250][:B], dtype=torch.long)
        encoded_text = torch.randn(B, 77, 1024)
        encoded_text[:, 12:] = 0.0
        span_mask = torch.zeros(B, 2, 77, dtype=torch.bool)
        span_mask[0, 0, 4:6] = True
        span_mask[0, 1, 8:10] = True
        span_mask[1, 0, 3:5] = True

        # Foreground at z=0.45m in center, background wall at z=2.5m on corners
        xyz_resized = torch.full((B, 3, 112, 112), 2.5, dtype=torch.float32)
        xyz_resized[:, :2] = 0.1
        xyz_resized[:, 2, 35:75, 35:75] = 0.45

        y = {
            "f_cond": torch.randn(B, L, 1024),
            "encoded_text": encoded_text,
            "scene_tokens": torch.randn(B, 1, N_scene, 512),
            "scene_xyz_resized": xyz_resized,
            "scene_spatial_size": (112, 112),
            "has_text_sample": torch.tensor([True, True][:B]),
            "has_scene_sample": torch.tensor([True, True][:B]),
            "coord_ratio": torch.tensor(
                [[[0.50, 0.50], [0.55, 0.48]], [[0.52, 0.51], [0.0, 0.0]]][:B],
                dtype=torch.float32,
            ),
            "coord_mask": torch.tensor([[True, True], [True, False]][:B], dtype=torch.bool),
            "has_coord_sample": torch.tensor([True, True][:B], dtype=torch.bool),
            "target_token_span_mask": span_mask,
            "mano0_tokens": torch.randn(B, 2, 1024),
            "mask": torch.ones(B, L, dtype=torch.bool),
            "length": torch.full((B,), L, dtype=torch.long),
        }
        return x_t, timesteps, y

    def test_route_a_sinkfree_gated_forward_backward_and_cfg_uncond(self):
        denoiser = HandDenoiser(
            num_layers=4,
            context_ca_strategy="split",
            coord_token_mode="none",
            mano0_token_mode="append_scene",
            pred_cam_parameterization="direct",
            pred_cam_stats_path=None,
            allow_empty_context_mask=True,
            interleaved_target_mode="visual_3d",
            scene_prompt_fusion_layers=2,
            injection_backend="sinkfree_gated",
            text_ca_use_rope=False,
            scene_ca_use_rope=False,
        )
        # Non-zero gates so gradients flow through every new branch in 1 step
        with torch.no_grad():
            for p in denoiser.parameters():
                if p.ndim == 3 and p.shape[:2] == (1, 1) and float(p.abs().max()) == 0.0:
                    p.fill_(0.05)

        x_t, timesteps, y = self._make_dummy_inputs()
        # Also test explicit bbox input on sample 0
        y["target_bbox"] = torch.tensor(
            [[[0.35, 0.35, 0.65, 0.65], [0.45, 0.40, 0.65, 0.60]], [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
            dtype=torch.float32,
        )
        y["target_bbox_mask"] = torch.tensor([[True, True], [False, False]], dtype=torch.bool)

        out = denoiser(x_t, timesteps, y)
        loss = out["pred_x_start"].pow(2).mean() + out["pred_cam"].pow(2).mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(denoiser.target_extractor.q_proj.weight.grad)
        self.assertTrue(torch.isfinite(denoiser.target_extractor.q_proj.weight.grad).all())
        self.assertIsNotNone(denoiser.scene_prompt_fusion.layers[0].prompt_from_scene_ca.q_proj.weight.grad)

        # CFG unconditional branch (`has_text_sample=False`, `has_coord_sample=False`) must be completely invariant to text/coords
        denoiser.eval()
        y_u1 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in y.items()}
        y_u2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in y.items()}
        for yu in (y_u1, y_u2):
            yu["encoded_text"] = torch.zeros_like(yu["encoded_text"])
            yu["has_text_sample"] = torch.zeros_like(yu["has_text_sample"])
            yu["has_coord_sample"] = torch.zeros_like(yu["has_coord_sample"])
        y_u2["coord_ratio"] = torch.rand_like(y_u2["coord_ratio"])
        with torch.no_grad():
            o1 = denoiser(x_t.detach(), timesteps, y_u1)["pred_x_start"]
            o2 = denoiser(x_t.detach(), timesteps, y_u2)["pred_x_start"]
        self.assertEqual(float((o1 - o2).abs().max()), 0.0)

    def test_route_b_mmdit_joint_forward_backward_and_cfg_uncond(self):
        denoiser = HandDenoiser(
            num_layers=4,
            coord_token_mode="none",
            mano0_token_mode="append_scene",
            pred_cam_parameterization="direct",
            pred_cam_stats_path=None,
            allow_empty_context_mask=True,
            interleaved_target_mode="visual_3d",
            scene_prompt_fusion_layers=0,
            injection_backend="mmdit_joint",
            mmdit_ca_mode="every_2",
        )
        with torch.no_grad():
            for name, p in denoiser.named_parameters():
                if "m_adaLN" in name and p.ndim == 2:
                    p.normal_(mean=0.0, std=0.02)
                elif p.ndim == 3 and p.shape[:2] == (1, 1) and float(p.abs().max()) == 0.0:
                    p.fill_(0.05)

        x_t, timesteps, y = self._make_dummy_inputs()
        out = denoiser(x_t, timesteps, y)
        loss = out["pred_x_start"].pow(2).mean() + out["pred_cam"].pow(2).mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(denoiser.mmdit_layers["0"].m_qkv.weight.grad)
        self.assertTrue(torch.isfinite(denoiser.mmdit_layers["0"].m_qkv.weight.grad).all())

        denoiser.eval()
        y_u1 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in y.items()}
        y_u2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in y.items()}
        for yu in (y_u1, y_u2):
            yu["encoded_text"] = torch.zeros_like(yu["encoded_text"])
            yu["has_text_sample"] = torch.zeros_like(yu["has_text_sample"])
            yu["has_coord_sample"] = torch.zeros_like(yu["has_coord_sample"])
        y_u2["coord_ratio"] = torch.rand_like(y_u2["coord_ratio"])
        with torch.no_grad():
            o1 = denoiser(x_t.detach(), timesteps, y_u1)["pred_x_start"]
            o2 = denoiser(x_t.detach(), timesteps, y_u2)["pred_x_start"]
        self.assertEqual(float((o1 - o2).abs().max()), 0.0)

    def test_offline_interleaved_sidecar_and_configs(self):
        sidecar_root = Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_interleaved_prompt_v1")
        coord_root = Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v1")
        if sidecar_root.is_dir() and coord_root.is_dir():
            c_store = SlidingCoordinateStore(coord_root, "taco", "train")
            p_store = SlidingInterleavedPromptStore(
                sidecar_root, "taco", "train", deictic_prob=1.0, aligned_prob=0.0
            )
            stem = next(iter(p_store.index.keys()))
            with __import__("numpy").load(c_store.index[stem], allow_pickle=False) as cd:
                src_len = int(cd["source_frame_ids"].shape[0])
            sample = {
                "text_option_index": 0,
                "text_embeds": torch.zeros(2, 77, 1024),
                "text_options": ["opt0", "opt1"],
                "_coordinate_text_all_states": ["with_coord", "without_coord"],
            }
            c_store.attach_window(sample, f"{stem}.h5", window_start=0, window_end=min(120, src_len), source_length=src_len)
            ok = p_store.attach_window(sample, f"{stem}.h5", window_start=0)
            self.assertTrue(ok)
            self.assertIn("object A", sample["caption"])
            self.assertEqual(sample["text_embed"].shape, (77, 1024))
            self.assertTrue(bool(sample["target_token_span_mask"].any().item()))

        for exp in ("pilot_step2a_sinkfree_interleaved", "pilot_step2b_mmdit_interleaved"):
            with patch.object(sys, "argv", ["train_minimal.py", "--exp", exp, "--no-load-llm", "--devices", "8"]):
                args = parse_args()
                cfg = build_cfg(args)
            self.assertEqual(str(cfg.data.train_coordinate_text_mode), "interleaved_3state")


if __name__ == "__main__":
    unittest.main()
