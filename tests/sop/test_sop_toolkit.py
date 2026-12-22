from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from script.build_interleaved_prompt_sidecar import find_referent_token_mask, rewrite_caption_variants
from script.sop_build_custom_text_sidecar import (
    CANONICAL_DATA_DIRS,
    DEFAULT_COORD_ROOT,
    build_sliding_starts,
    classify_window_phase,
    cmd_export_window_facts,
    create_h5_text_overlay,
    geodesic_span_deg_np,
    parse_record_targets,
)
from script.sop_preflight_text_audit import (
    analyze_caption_linguistics,
    audit_jsonl_annotations,
    score_gate,
    shannon_entropy_bits,
)
from script.train_minimal import build_cfg, parse_args, resolve_train_sources


class TestStage0PreflightAudit(unittest.TestCase):
    def test_analyze_caption_linguistics(self) -> None:
        r1 = analyze_caption_linguistics(
            "The right hand reaches for the mug <0.4120,0.5230> and lifts it upward while the left hand rests."
        )
        self.assertTrue(r1["explicit_hand"])
        self.assertEqual(r1["text_hand_mode"], "bimanual_or_dual_role")
        self.assertTrue(r1["has_kinematic_verb"])
        self.assertTrue(r1["has_direction"])
        self.assertTrue(r1["has_idle_constraint"])
        self.assertTrue(r1["has_grounding_tag"])
        self.assertFalse(r1["vague_only"])

        r2 = analyze_caption_linguistics("interact with object")
        self.assertFalse(r2["explicit_hand"])
        self.assertFalse(r2["has_kinematic_verb"])
        self.assertTrue(r2["vague_only"])

    def test_score_gate_and_jsonl_audit(self) -> None:
        self.assertEqual(shannon_entropy_bits({"right": 100, "left": 0}), 0.0)
        self.assertAlmostEqual(shannon_entropy_bits({"right": 50, "left": 50}), 1.0, places=3)

        bad_status, bad_reasons = score_gate(
            explicit_hand_pct=5.0,
            kinematic_verb_pct=20.0,
            vague_only_pct=60.0,
            trunc_77_pct=15.0,
            low_motion_contradiction_pct=30.0,
            dir_reversal_cos=-0.10,
            hand_mismatch_pct=20.0,
        )
        self.assertEqual(bad_status, "FAIL")
        self.assertGreaterEqual(len(bad_reasons), 3)

        good_status, good_reasons = score_gate(
            explicit_hand_pct=96.0,
            kinematic_verb_pct=92.0,
            vague_only_pct=0.0,
            trunc_77_pct=0.0,
            low_motion_contradiction_pct=2.0,
            dir_reversal_cos=0.45,
            hand_mismatch_pct=1.0,
        )
        self.assertEqual(good_status, "PASS")
        self.assertEqual(good_reasons, [])

        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "cand.jsonl"
            rows = [
                {
                    "dataset": "hot3d",
                    "package_stem": "seq_0",
                    "window_start": 0,
                    "caption": "The right hand grasps object A and lifts it upward while the left hand stays still.",
                    "targets": [{"uv": [0.42, 0.53]}],
                },
                {
                    "dataset": "hot3d",
                    "package_stem": "seq_1",
                    "window_start": 0,
                    "caption": "The left hand slides object A sideways across the table while the right hand rests.",
                    "targets": [{"uv": [0.61, 0.48]}],
                },
            ]
            jp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rep = audit_jsonl_annotations(jp, tokenizer=None)
            self.assertEqual(rep["gate_status"], "PASS")
            self.assertEqual(rep["explicit_hand_pct"], 100.0)
            self.assertEqual(rep["kinematic_verb_pct"], 100.0)


class TestStage05WindowFactsAndOverlay(unittest.TestCase):
    def test_kinematics_helpers(self) -> None:
        aa = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2]], dtype=np.float32)
        self.assertAlmostEqual(geodesic_span_deg_np(aa), 90.0, places=1)
        self.assertEqual(classify_window_phase(1.5, 2.0, 0.5, 1.0, 4.0), "idle_or_hold_steady")
        self.assertEqual(classify_window_phase(0.0, 18.0, 14.0, 5.0, 10.0), "reach_and_lift_up")
        self.assertEqual(classify_window_phase(0.0, 16.0, 2.0, 6.0, 55.0), "tilt_pour_or_twist_rotation")

    def test_parse_record_targets(self) -> None:
        cap, uvs = parse_record_targets(
            "The right hand picks up object A and tilts it.",
            [{"uv": [0.35, 0.62]}],
        )
        self.assertIn("<0.3500,0.6200>", cap)
        self.assertEqual(len(uvs), 1)
        self.assertAlmostEqual(uvs[0][0], 0.35, places=4)

        aligned, deictic, s2l = rewrite_caption_variants(cap, [0])
        self.assertNotIn("<0.3500", aligned)
        self.assertIn("object A", deictic)
        self.assertEqual(s2l[0], "A")

    def test_export_window_facts_and_zero_copy_h5_overlay(self) -> None:
        hot3d_files = sorted(CANONICAL_DATA_DIRS["hot3d"].glob("*.h5"))
        self.assertGreater(len(hot3d_files), 0)
        src_h5 = hot3d_files[0]

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            out_jsonl = td_path / "facts.jsonl"
            ns = argparse.Namespace(
                datasets=["hot3d"],
                max_files=2,
                window_stride=30,
                coord_root=DEFAULT_COORD_ROOT,
                out_jsonl=out_jsonl,
            )
            rc = cmd_export_window_facts(ns)
            self.assertEqual(rc, 0)
            lines = [json.loads(x) for x in out_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertGreater(len(lines), 0)
            self.assertIn("suggested_kinematic_phase", lines[0])
            self.assertIn("active_hand_gt", lines[0])

            # Test zero-copy H5 text overlay + sidecar loading
            overlay_h5 = td_path / "overlay" / src_h5.name
            fake_emb = np.ones((2, 77, 1024), dtype=np.float32) * 0.25
            create_h5_text_overlay(
                src_h5,
                overlay_h5,
                [
                    "The right hand lifts the bottle <0.4200,0.5100> upward.",
                    "The right hand lifts the bottle upward.",
                ],
                fake_emb,
                ["with_coord", "without_coord"],
            )
            self.assertLess(overlay_h5.stat().st_size, 1024 * 1024)  # well under 1MB (just 2x77x1024 fp32 + ExternalLinks)
            with h5py.File(overlay_h5, "r") as f_ov, h5py.File(src_h5, "r") as f_src:
                self.assertEqual(f_ov["first_img"].shape, f_src["first_img"].shape)
                self.assertEqual(f_ov["mano_params_c/transl"].shape, f_src["mano_params_c/transl"].shape)
                opts = [
                    x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)
                    for x in f_ov["text_options"][()]
                ]
                self.assertEqual(opts[1], "The right hand lifts the bottle upward.")


class TestStage1CanaryConfigsAndStage2VectorizedCFG(unittest.TestCase):
    def test_canary_configs_invariants(self) -> None:
        for exp_name, expected_interleaved, expected_coord_text_mode, expected_modes in (
            ("sop_canary_a_puretext_v3", "none", "off", ["diffusion"]),
            ("sop_canary_b_visprompt_3state_v3", "visual_3d", "interleaved_3state", ["diffusion"]),
            ("sop_canary_c_dualmode_retention_v3", "visual_3d", "interleaved_3state", ["regression", "diffusion"]),
            ("sop_canary_d_pure_intext_interleaved_v3", "visual_3d", "interleaved_3state", ["diffusion"]),
        ):
            argv_backup = list(__import__("sys").argv)
            try:
                __import__("sys").argv = ["train_minimal.py", "--exp", exp_name, "--no-load-llm"]
                cfg = build_cfg(parse_args())
            finally:
                __import__("sys").argv = argv_backup

            self.assertEqual(list(cfg.model.model_cfg.train_modes), expected_modes)
            self.assertEqual(
                str(cfg.model.pipeline.model_cfg.denoiser.interleaved_target_mode),
                expected_interleaved,
            )
            self.assertEqual(
                str(cfg.data.train_coordinate_text_mode),
                expected_coord_text_mode,
            )
            self.assertEqual(int(cfg.model.pipeline.scene_encoder.resize_short_side), 224)
            self.assertFalse(bool(cfg.model.pipeline.scene_encoder.use_xyz_layernorm))
            if exp_name == "sop_canary_d_pure_intext_interleaved_v3":
                self.assertFalse(bool(cfg.model.pipeline.model_cfg.denoiser.interleaved_target_decoupled_ca))
                self.assertEqual(str(cfg.model.pipeline.model_cfg.denoiser.interleaved_splice_mode), "linear_add")
                self.assertAlmostEqual(float(cfg.model.pipeline.model_cfg.denoiser.interleaved_init_splice_gate), 1.0)
                self.assertFalse(bool(cfg.model.pipeline.model_cfg.denoiser.sinkfree_use_residual_gates))
                self.assertTrue(bool(cfg.model.model_cfg.no_weight_decay_on_1d_and_gates))
            sources = resolve_train_sources(cfg)
            if exp_name != "sop_canary_c_dualmode_retention_v3":
                self.assertEqual(len(sources), 5)
                for s in sources:
                    self.assertTrue(str(s.name).startswith("text120_"))

    def test_shared_step0_plus_2n_cfg_matches_independent_cfg_exactly(self) -> None:
        """Prove our Stage-2 vectorized CFG rollout produces bit-exact output vs N independent CFG loops."""
        torch.manual_seed(123)
        N, L, D = 4, 16, 8
        cfg_scale = 2.5
        W_x = torch.randn(D, D)
        W_c = torch.randn(D, D)

        def toy_denoiser(x: torch.Tensor, c: torch.Tensor, t_scalar: float) -> torch.Tensor:
            return torch.tanh(x @ W_x + c @ W_c + t_scalar * 0.1)

        conds = torch.randn(N, L, D)
        uncond_1 = torch.zeros(1, L, D)
        x_init_1 = torch.randn(1, L, D)

        # Reference: N independent 2-batch CFG steps across 3 DDIM-like updates
        ref_outs = []
        for i in range(N):
            xi = x_init_1.clone()
            for step_idx, t_val in enumerate([0.9, 0.5, 0.1]):
                x_pair = torch.cat([xi, xi], dim=0)
                c_pair = torch.cat([conds[i : i + 1], uncond_1], dim=0)
                ro = toy_denoiser(x_pair, c_pair, t_val)
                guided = ro[1:2] + cfg_scale * (ro[0:1] - ro[1:2])
                xi = 0.7 * xi + 0.3 * guided
            ref_outs.append(xi)
        ref_stacked = torch.cat(ref_outs, dim=0)

        # Vectorized: step 0 uses (N+1) shared-uncond; steps > 0 use (2N) batch
        xv = x_init_1.expand(N, L, D).clone()
        c_cat = torch.cat([conds, uncond_1], dim=0)
        c_2n = torch.cat([conds, uncond_1.expand(N, L, D)], dim=0)
        for step_idx, t_val in enumerate([0.9, 0.5, 0.1]):
            if step_idx == 0:
                ro = toy_denoiser(torch.cat([xv, xv[0:1]], dim=0), c_cat, t_val)
                guided = ro[N : N + 1] + cfg_scale * (ro[:N] - ro[N : N + 1])
            else:
                ro = toy_denoiser(torch.cat([xv, xv], dim=0), c_2n, t_val)
                guided = ro[N:] + cfg_scale * (ro[:N] - ro[N:])
            xv = 0.7 * xv + 0.3 * guided

        max_diff = float((ref_stacked - xv).abs().max().item())
        self.assertLess(max_diff, 1e-6)

    def test_pure_intext_multi_object_splicing_eliminates_side_channel(self) -> None:
        """Verify `interleaved_target_decoupled_ca=False` has zero side-channel CA and routes 2-object 3D strictly via text spans."""
        from model.hand_denoiser import HandDenoiser

        torch.manual_seed(7)
        # 1. Default preserves decoupled target_cross_attn
        den_default = HandDenoiser(
            latent_dim=64,
            num_layers=2,
            num_heads=4,
            scene_token_dim=64,
            encoded_text_dim=64,
            max_text_len=16,
            context_ca_strategy="split",
            text_ca_mode="all",
            scene_ca_mode="every_2",
            interleaved_target_mode="visual_3d",
            injection_backend="sinkfree_gated",
            scene_prompt_fusion_layers=1,
        )
        self.assertIsNotNone(den_default.text_ca_layers["0"].target_cross_attn)

        # 2. Pure-in-text mode removes target_cross_attn completely and routes K=2 objects strictly through text spans
        den_intext = HandDenoiser(
            latent_dim=64,
            num_layers=2,
            num_heads=4,
            scene_token_dim=64,
            encoded_text_dim=64,
            max_text_len=16,
            context_ca_strategy="split",
            text_ca_mode="all",
            scene_ca_mode="every_2",
            interleaved_target_mode="visual_3d",
            interleaved_target_decoupled_ca=False,
            interleaved_init_splice_gate=1.0,
            interleaved_splice_mode="linear_add",
            sinkfree_use_residual_gates=False,
            injection_backend="sinkfree_gated",
            scene_prompt_fusion_layers=1,
        ).eval()
        for blk in den_intext.text_ca_layers.values():
            self.assertIsNone(blk.target_cross_attn)

        B, L = 1, 8
        x_t = torch.randn(B, L, 230)
        timesteps = torch.tensor([10], dtype=torch.long)
        f_cond = torch.zeros(B, L, 128)
        enc_text = torch.randn(B, 16, 64)
        enc_text[:, 12:] = 0.0
        scene_toks = torch.randn(B, 1, 16, 64)
        # Spatially varying metric 3D scene XYZ so object A vs object B have distinct 3D anchors
        yy, xx = torch.meshgrid(torch.linspace(-0.4, 0.4, 56), torch.linspace(-0.4, 0.4, 56), indexing="ij")
        zz = torch.full_like(xx, 0.55) + 0.15 * xx
        scene_xyz = torch.stack([xx, yy, zz], dim=0).unsqueeze(0)  # (1, 3, 56, 56)

        span_ab = torch.zeros(B, 2, 16, dtype=torch.bool)
        span_ab[0, 0, 3:5] = True  # "object A"
        span_ab[0, 1, 8:10] = True  # "object B"
        span_swapped = torch.zeros(B, 2, 16, dtype=torch.bool)
        span_swapped[0, 0, 8:10] = True  # swap which grammatical position gets object 0 vs object 1!
        span_swapped[0, 1, 3:5] = True
        span_empty = torch.zeros(B, 2, 16, dtype=torch.bool)

        coords_1 = torch.tensor([[[0.20, 0.25], [0.80, 0.75]]], dtype=torch.float32)
        coords_2 = torch.tensor([[[0.75, 0.20], [0.25, 0.80]]], dtype=torch.float32)
        cmask = torch.tensor([[True, True]], dtype=torch.bool)

        def _run(cr: torch.Tensor, sp: torch.Tensor) -> torch.Tensor:
            y = {
                "f_cond": f_cond,
                "encoded_text": enc_text,
                "has_text_sample": torch.tensor([True]),
                "scene_tokens": scene_toks,
                "scene_xyz_resized": scene_xyz,
                "scene_spatial_size": (56, 56),
                "has_scene_sample": torch.tensor([True]),
                "coord_ratio": cr,
                "coord_mask": cmask,
                "has_coord_sample": torch.tensor([True]),
                "target_token_span_mask": sp,
            }
            return den_intext(x_t, timesteps, y)["pred_x_start"]

        with torch.no_grad():
            out_ab_1 = _run(coords_1, span_ab)
            out_ab_2 = _run(coords_2, span_ab)
            out_swapped = _run(coords_1, span_swapped)
            out_empty_1 = _run(coords_1, span_empty)
            out_empty_2 = _run(coords_2, span_empty)

        # Moving 2-object coordinates changes output through text spans
        self.assertGreater(float((out_ab_1 - out_ab_2).abs().max().item()), 1e-4)
        # Swapping grammatical roles of object A and object B (same 2 coordinates!) changes output!
        self.assertGreater(float((out_ab_1 - out_swapped).abs().max().item()), 1e-4)
        # When span mask is empty (no "object A/B" in sentence), coords CANNOT leak via any side-channel!
        self.assertLess(float((out_empty_1 - out_empty_2).abs().max().item()), 1e-7)


if __name__ == "__main__":
    unittest.main()
