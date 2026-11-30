import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch.nn as nn


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.gen_hand import GENHAND, should_prepare_scene_tokens
from model.scene_encoder import SceneEncoder


class _SyntheticEndecoder:
    motion_dim_per_hand = 1

    @staticmethod
    def encode(batch):
        batch_size = int(batch["length"].shape[0])
        seq_len = int(batch["length"].max())
        return torch.zeros(batch_size, seq_len, 2)


class _RecordingSceneEncoder(nn.Module):
    resize_short_side = 14
    patch_size = 14

    def __init__(self, *, enabled=True):
        super().__init__()
        self.load_dinov2 = enabled
        self.calls = 0

    def forward(self, scene_input):
        self.calls += 1
        return scene_input.new_full((scene_input.shape[0], 1, 2, 4), 7.0)


class _NullSceneEncoder(_RecordingSceneEncoder):
    def forward(self, scene_input):
        self.calls += 1
        return None


def _make_model(*, scene_enabled=True):
    model = GENHAND.__new__(GENHAND)
    nn.Module.__init__(model)
    model.eval()
    model.timing = False
    model.model_cfg = {}
    model.pipeline = SimpleNamespace(
        args=SimpleNamespace(in_attr=["kp2d", "f_imgseq"])
    )
    model.endecoder = _SyntheticEndecoder()
    model.scene_encoder = _RecordingSceneEncoder(enabled=scene_enabled)
    model.camera_condition_mode = "adjacent_velocity"
    model.normalizer_stats = {}
    model.use_text_encoder = False
    model.test_mode = "reconstruction"
    model._maybe_refresh_online_hamer_features = lambda batch, mode: False
    model._maybe_refresh_full_image_features = lambda batch, mode: False
    model._maybe_refresh_online_da3_scene = lambda batch, mode: False
    model._apply_jointgt_target_overrides = lambda batch, target, mask: (target, mask)
    model._prepare_coordinate_fields = lambda batch: None
    model._prepare_mano0_condition = lambda batch: None
    model._prepare_kp2d_obs = lambda batch, train_like: None
    model._prepare_wrist_condition = lambda batch: None
    return model


def _make_batch():
    return {
        "length": torch.tensor([2]),
        "first_img": torch.zeros(1, 14, 28, 3, dtype=torch.uint8),
        "xyzmap": torch.zeros(1, 14, 28, 3),
        "mask": {
            "hand_valid_mask": torch.ones(1, 2, 2, dtype=torch.bool),
        },
    }


class SceneConditionCompatibilityTest(unittest.TestCase):
    def test_active_scene_logging_distinguishes_prepared_from_masked(self):
        model = _make_model()
        model.register_parameter("dummy", nn.Parameter(torch.ones(1)))
        model.log = Mock()
        model._scene_condition_status_announced = {"regression"}
        batch = {"B": 2, "_scene_condition_expected": True,
                 "_scene_condition_prepared": True,
                 "has_scene_sample": torch.tensor([True, False])}
        model._log_scene_condition_status(batch, "regression")
        logged = {call.args[0]: call.args[1] for call in model.log.call_args_list}
        self.assertEqual(float(logged["train/regression/scene_condition_prepared"]), 1.0)
        self.assertEqual(float(logged["train/regression/scene_condition_active_ratio"]), 0.5)

    def test_frozen_dino_remains_in_eval_mode(self):
        encoder = SceneEncoder.__new__(SceneEncoder)
        nn.Module.__init__(encoder)
        encoder.freeze_dinov2 = True
        encoder.rgb_encoder = nn.Dropout(p=0.5)

        encoder.train()

        self.assertTrue(encoder.training)
        self.assertFalse(encoder.rgb_encoder.training)

    def test_legacy_scene_does_not_require_scene_tokens_in_in_attr(self):
        model = _make_model()
        batch = _make_batch()

        self.assertNotIn("scene_tokens", model.pipeline.args.in_attr)
        model.prepare_batch(batch, mode="regression")

        self.assertEqual(model.scene_encoder.calls, 1)
        torch.testing.assert_close(
            batch["scene_tokens"], torch.full((1, 1, 2, 4), 7.0)
        )
        self.assertTrue(batch["_scene_condition_expected"])
        self.assertTrue(batch["_scene_condition_prepared"])

    def test_regression_and_diffusion_reuse_one_unmasked_scene_encoding(self):
        model = _make_model()
        batch = _make_batch()

        model.prepare_batch(batch, mode="regression")
        batch["scene_tokens"] = torch.zeros_like(batch["scene_tokens"])
        model.prepare_batch(batch, mode="diffusion")

        self.assertEqual(model.scene_encoder.calls, 1)
        torch.testing.assert_close(
            batch["scene_tokens"], torch.full((1, 1, 2, 4), 7.0)
        )

    def test_reconstruction_prepares_masked_zero_text_context(self):
        model = _make_model()
        batch = _make_batch()

        model.prepare_batch(batch, mode=None)

        self.assertEqual(tuple(batch["encoded_text"].shape), (1, 77, 1024))
        self.assertTrue(torch.count_nonzero(batch["encoded_text"]).item() == 0)
        self.assertEqual(batch["has_text_sample"].tolist(), [False])

    def test_explicitly_disabled_scene_encoder_skips_scene(self):
        model = _make_model(scene_enabled=False)
        batch = _make_batch()

        model.prepare_batch(batch, mode="regression")

        self.assertEqual(model.scene_encoder.calls, 0)
        self.assertIsNone(batch["scene_tokens"])
        self.assertFalse(batch["_scene_condition_expected"])
        self.assertFalse(batch["_scene_condition_prepared"])

    def test_expected_scene_must_not_silently_return_none(self):
        model = _make_model()
        model.scene_encoder = _NullSceneEncoder()

        with self.assertRaisesRegex(
            RuntimeError,
            "Scene conditioning was expected",
        ):
            model.prepare_batch(_make_batch(), mode="regression")

    def test_missing_scene_inputs_skips_scene(self):
        self.assertFalse(
            should_prepare_scene_tokens(SimpleNamespace(load_dinov2=True), {})
        )


if __name__ == "__main__":
    unittest.main()
