"""Window-specific text inputs. Object points are training labels only."""
import json
from pathlib import Path
import numpy as np
import torch


class OakTextBank:
    def __init__(self, directory, variant, dataset, preserve_coord_and_strip=False):
        assert variant in ('a', 'b', 'c')
        self.variant = variant
        self.preserve_coord_and_strip = bool(preserve_coord_and_strip)
        self.path = Path(directory)
        self.captions = json.loads((self.path / 'captions.json').read_text())
        rows = json.loads((self.path / 'windows.json').read_text())
        self.entries = []
        for w in dataset.windows:
            key = f'{Path(dataset.files[w.file_index]).stem}:{w.start}'
            end, length, a, b, points = rows.pop(key)
            if end != w.end or length != w.source_length or len(points) > 8:
                raise ValueError(f'Unexpected window {key}')
            self.entries.append((a if variant == 'a' else b, points if variant == 'c' else None))
        if rows:
            raise ValueError('Not all caption windows matched the training dataset')
        self.bank = None

    def attach(self, sample, index):
        if self.preserve_coord_and_strip:
            if not bool(sample.get('has_text', True)):
                return
            if bool(sample.get('has_coord', False)):
                return
        if self.bank is None:
            self.bank = np.load(self.path / 't5.npy', mmap_mode='r', allow_pickle=False)
            if self.bank.shape != (len(self.captions), 77, 1024):
                raise ValueError('T5 bank shape mismatch')
        idx, points = self.entries[index]
        sample['caption'] = self.captions[idx]
        sample['text_embed'] = torch.from_numpy(self.bank[idx].astype(np.float32))
        sample['has_text'] = True
        sample.setdefault('mask', {})['has_text'] = True
        sample['text_options'] = [sample['caption']]
        sample['text_option_index'] = 0
        for k in ('coord_xyz', 'coord_xyz_mask', 'target_token_span_mask', 'target_bbox', 'target_bbox_mask'):
            sample.pop(k, None)
        sample['has_coord'] = False
        sample['coord_ratio'] = torch.zeros(1, 2)
        sample['coord_mask'] = torch.zeros(1, dtype=torch.bool)
        sample['mask']['has_coord'] = False
        if points is not None:
            label = torch.full((8, 2), -1., dtype=torch.float32)
            if points:
                label[:len(points)] = torch.tensor(points)
            sample['object_uv_label'] = label

