from pathlib import Path
import tempfile
import unittest

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from model.utils.recovery_checkpoint import build_recovery_checkpoint


class TinyModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))

    def training_step(self, batch, batch_idx):
        return (self.weight * batch[0]).square().mean()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=.01)


class RecoveryCheckpointTest(unittest.TestCase):
    def test_periodic_keeps_all_optimizer_steps_and_full_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            callback = build_recovery_checkpoint(root, {
                'recovery_checkpoint_every_n_train_steps': 2,
                'recovery_checkpoint_save_top_k': -1,
            })
            trainer = pl.Trainer(accelerator='cpu', devices=1, logger=False,
                enable_progress_bar=False, enable_model_summary=False,
                callbacks=[callback], max_steps=6, accumulate_grad_batches=2,
                default_root_dir=directory, num_sanity_val_steps=0)
            trainer.fit(TinyModel(), DataLoader(TensorDataset(torch.ones(24, 1)), batch_size=1))
            files = sorted(p.name for p in (root/'recovery').glob('step*.ckpt'))
            self.assertEqual(files, ['step00000002.ckpt', 'step00000004.ckpt', 'step00000006.ckpt'])
            saved = torch.load(root/'recovery/step00000006.ckpt', map_location='cpu')
            self.assertEqual(saved['global_step'], 6)
            self.assertTrue(saved['optimizer_states'])
            self.assertTrue((root/'recovery/last.ckpt').is_symlink())

    def test_legacy_default_and_invalid_retention(self):
        self.assertIsNone(build_recovery_checkpoint(Path('/tmp'), {}))
        callback = build_recovery_checkpoint(Path('/tmp'), {'recovery_checkpoint_every_n_train_steps': 2})
        self.assertEqual(callback.save_top_k, 1)
        with self.assertRaises(ValueError):
            build_recovery_checkpoint(Path('/tmp'), {'recovery_checkpoint_every_n_train_steps': 2,
                                                       'recovery_checkpoint_save_top_k': 2})


if __name__ == '__main__':
    unittest.main()
