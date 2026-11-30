"""CPU checks of the actual sampler endpoint and report support guard."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from omegaconf import OmegaConf
import torch

from model.network.cfg_sampler import ClassifierFreeSampleModel
from script.eval_metrics.diffusion_steps import configure_model_diffusion_steps
from script.eval_metrics.eval_common70_cfg_ddim import save_json, summarize, variants


class CFGDDIMTest(unittest.TestCase):
    def test_sampler_passes_original_endpoint_and_cfg_to_denoiser(self):
        module = SimpleNamespace(model_cfg=OmegaConf.create({"diffusion": {
            "test_timestep_respacing": "100", "noise_schedule": "cosine", "sigma_small": True,
        }}))
        model = SimpleNamespace(pipeline=SimpleNamespace(diffusion=module),
                                model_cfg=OmegaConf.create({"reconstruction_inference_mode": "regression"}))
        class Denoiser(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.seen = []

            def forward(self, x, t, y, **kwargs):
                self.seen.append(t.tolist())
                return {"pred_x_start": torch.ones_like(x) * y["f_cond"]}

        for endpoint in (0, 999):
            configure_model_diffusion_steps(model, 1, single_step_timestep=endpoint)
            self.assertEqual(module.test_diffusion.timestep_map, [endpoint])
            for scale, expected in ((1.0, 2.0), (2.0, 3.0)):
                denoiser = Denoiser()
                result = module.test_diffusion.ddim_sample_loop_with_aux(
                    ClassifierFreeSampleModel(denoiser), (1, 2, 3),
                    noise=torch.zeros(1, 2, 3), device=torch.device("cpu"),
                    clip_denoised=False, eta=0,
                    model_kwargs={"y": {"f_cond": 2.0, "f_uncond": 1.0, "scale": scale}},
                )
                expected_seen = [[endpoint]] if scale == 1.0 else [[endpoint], [endpoint]]
                self.assertEqual(denoiser.seen, expected_seen)
                torch.testing.assert_close(result["pred_xstart"], torch.full((1, 2, 3), expected))
        configure_model_diffusion_steps(model, 2, single_step_timestep=999)
        self.assertEqual(module.test_diffusion.timestep_map, [0, 999])
        configure_model_diffusion_steps(model, 1)
        self.assertEqual(module.test_diffusion.timestep_map, [0])  # unchanged existing callers

    def test_summary_rejects_changed_scoring_support(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = variants([1], [2], [1234], False)
            manifest = {"variants": rows, "samples": [{"seq": str(i)} for i in range(70)]}
            metrics = {key: 1.0 for key in ("mpjpe_abs_mm", "mpjpe_root_relative_mm", "pa_mpjpe_mm", "w_mpjpe_mm", "wa_mpjpe_mm", "cam_accel_error_mps2")}
            for index, row in enumerate(rows):
                save_json(root / "metrics" / row["name"] / "ours_common70.json", {
                    "completed_sequences": 70, "expected_sequences": 70,
                    "seqs": [str(i) for i in range(70)], "aggregate": metrics, "per_hand": {},
                    "per_seq": [{"seq": str(i), "valid_hand_frames": 100-index,
                                 "protocol_valid_hand_frames": 100} for i in range(70)],
                })
            with self.assertRaisesRegex(ValueError, "evaluation support differs"):
                summarize(SimpleNamespace(output_root=root, ckpt=Path("test.ckpt")), manifest)


if __name__ == "__main__":
    unittest.main()
