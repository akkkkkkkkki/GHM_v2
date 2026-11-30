import unittest
from copy import deepcopy

import torch

from script.train_c0_translation_ab import differences, optimizer_signature


class TranslationABTest(unittest.TestCase):
    def test_exact_single_weight_difference(self):
        original = {"model": {"pipeline": {"args": {"weights": {
            "transl_c0": 0.25, "global_orient_c0_chordal": 0.0083333333,
        }}}}, "train": {"batch_size": 16}, "optimizer": {"lr": 1e-4}}
        changed = deepcopy(original)
        changed["model"]["pipeline"]["args"]["weights"]["transl_c0"] = 0.5
        self.assertEqual(differences(original, changed), {
            "model.pipeline.args.weights.transl_c0": [0.25, 0.5],
        })
        self.assertEqual(differences(original, deepcopy(original)), {})

    def test_optimizer_signature_detects_reset_and_moment_change(self):
        parameter = torch.nn.Parameter(torch.ones(10))
        optimizer = torch.optim.AdamW([parameter], lr=1e-4)
        parameter.square().sum().backward()
        optimizer.step()
        state = optimizer.state_dict()
        signature = optimizer_signature(state)
        self.assertEqual(signature["steps"], {"1": 1})
        self.assertEqual(signature, optimizer_signature(deepcopy(state)))
        changed = deepcopy(state)
        changed["state"][0]["exp_avg"][0] += 1
        self.assertNotEqual(signature, optimizer_signature(changed))
        changed = deepcopy(state)
        changed["state"][0]["step"] = torch.tensor(0.)
        self.assertNotEqual(signature, optimizer_signature(changed))


if __name__ == "__main__":
    unittest.main()
