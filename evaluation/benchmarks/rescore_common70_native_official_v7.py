#!/usr/bin/env python3
"""Score direct Ours C0 and HandFlow ViPE trajectories on official-v7 GT.

This report deliberately keeps the two prediction routes separate from the
camera-to-C0 GT-extrinsic diagnostic produced by the camera rescorer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SCHEMA = 'common70_official_v7_native_world_v1'


def source_fingerprint(paths):
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(f'{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}\n'.encode())
    return digest.hexdigest()


def score_report(official_path, run_root, handflow_root, gt_cache_root, output, force=False):
    import numpy as np
    import torch
    from script.eval_metrics.c0_rollout_metrics import camera_points_to_c0, prediction_rollout_features
    from script.eval_metrics.h5_sample import load_eval_sample
    from script.eval_metrics.model_metrics import _get_mano_endecoder, masked_world_mpjpe_metrics_mm, valid_hand_mask
    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
    from script.eval_metrics.rescore_hot3d333_official_v7 import load_or_decode_official_gt, atomic_json
    from script.eval_metrics.make_camera_source_w_report import aggregate_rows as aggregate

    official = json.loads(official_path.read_text())
    seqs = [str(s) for s in official['seqs']]
    if (official.get('method') != 'ours' or official.get('selection') != 'common70'
            or official.get('completed_sequences') != 70 or len(set(seqs)) != 70
            or len(official['per_seq']) != 70):
        raise ValueError('Expected a complete Ours official-v7 common70 camera report')
    if [str(row['seq']) for row in official['per_seq']] != seqs:
        raise ValueError('Camera report sequence manifest and per-sequence rows differ')
    sources = [official_path, Path(__file__), ROOT/'script/eval_metrics/c0_rollout_metrics.py',
               ROOT/'script/eval_metrics/model_metrics.py', ROOT/'model/mano_endecoder.py']
    for row in official['per_seq']:
        seq = str(row['seq'])
        sources.extend([Path(row['prediction']), Path(row['gt_h5']),
                        run_root/f'seq_{seq}/inputs/detector/sample.pt',
                        handflow_root/f'seq_{seq}/handflow.npz', handflow_root/f'seq_{seq}/vipe.npz'])
    fingerprint = source_fingerprint(sources)
    if output.is_file() and not force:
        cached = json.loads(output.read_text())
        if cached.get('schema') == SCHEMA and cached.get('source_fingerprint') == fingerprint:
            return cached

    device = torch.device('cpu')
    endecoder = _get_mano_endecoder(ROOT/'assets/mano_v1_2', device)
    rows = []
    for reference in official['per_seq']:
        seq = str(reference['seq'])
        gt_h5 = Path(reference['gt_h5'])
        if 'mano_hand_transl_v7' not in str(gt_h5):
            raise ValueError(f'seq_{seq}: not official-v7 GT')
        sample = load_eval_sample(gt_h5)
        gt_joints, _ = load_or_decode_official_gt(sample, gt_h5, gt_cache_root/f'seq_{seq}.pt', device, ROOT/'assets/mano_v1_2')
        detector = torch.load(run_root/f'seq_{seq}/inputs/detector/sample.pt', map_location='cpu', weights_only=False)
        boxes = torch.as_tensor(detector['bbx_xys']).float()
        if boxes.ndim == 4:
            boxes = boxes[0]
        prediction = torch.load(reference['prediction'], map_location='cpu', weights_only=False)
        # An empty GT parameter dictionary ensures prediction decoding cannot
        # obtain a GT orientation/translation anchor.
        features, feature_sources = prediction_rollout_features(prediction, {}, device, 'pred')
        if 'transl_c0' not in features:
            raise ValueError('Native official-v7 auto-eval requires direct transl_c0')
        with torch.inference_mode():
            geom = endecoder.mano_forward(hand_pose=features['hand_pose'], betas=features['betas'],
                                         global_orient=features['global_orient_c0'], transl=features['transl_c0'])
        ours = canonicalize_mano21_joints(geom['joints'][0], geom['verts'][0]).cpu()
        with np.load(handflow_root/f'seq_{seq}/handflow.npz', allow_pickle=False) as value:
            hf_camera = torch.from_numpy(value['joints_cam'].copy()).float()
            hf_valid = torch.from_numpy(value['detection_valid'].copy()).bool()
        with np.load(handflow_root/f'seq_{seq}/vipe.npz', allow_pickle=False) as value:
            c2w = torch.from_numpy(value['c2w'].copy()).float()
        length = int(reference['frames'])
        for value in (ours, hf_camera, hf_valid, c2w, gt_joints, boxes):
            if len(value) < length:
                raise ValueError(f'seq_{seq}: incomplete prediction or target')
        extrinsics = torch.as_tensor(sample['T_w2c_raw']).float()[:length]
        gt_c0 = camera_points_to_c0(gt_joints[:length].unsqueeze(0), extrinsics.unsqueeze(0))[0]
        # Predicted ViPE poses are expressed in their own first-camera gauge.
        c0_from_camera = torch.linalg.inv(c2w[:1]) @ c2w[:length]
        hf_homogeneous = torch.cat([hf_camera[:length], torch.ones((*hf_camera[:length].shape[:-1], 1))], dim=-1)
        hf_c0 = torch.einsum('fij,fhkj->fhki', c0_from_camera, hf_homogeneous)[..., :3]
        mask = valid_hand_mask(sample, boxes[:length], length)
        if int(mask.sum()) != reference['protocol_valid_hand_frames']:
            raise ValueError(f'seq_{seq}: official detector mask mismatch')
        if not hf_valid[:length][mask].all():
            raise ValueError(f'seq_{seq}: HandFlow coverage differs from the requested mask')
        row = dict(seq=seq, frames=length, prediction=reference['prediction'], gt_h5=str(gt_h5),
                   feature_sources=feature_sources, valid_hand_frames=int(mask.sum()))
        for name, points in [('ours_native_c0', ours[:length]), ('handflow_native_vipe_world', hf_c0)]:
            if not torch.isfinite(points[mask]).all():
                raise ValueError(f'seq_{seq}: non-finite {name} prediction')
            scopes = {}
            for hand, index in [('both', None), ('left', 0), ('right', 1)]:
                hm = mask.clone() if index is None else torch.zeros_like(mask)
                if index is not None:
                    hm[:, index] = mask[:, index]
                scopes[hand] = dict(valid_hand_frames=int(hm.sum()), **masked_world_mpjpe_metrics_mm(points, gt_c0, hm))
            row[name] = scopes
        rows.append(row)
    result = dict(schema=SCHEMA, source_fingerprint=fingerprint, selection='common70', seqs=seqs,
                  completed_sequences=len(rows), metric_target='hot3d_official_v7_joints',
                  gt_geometry_schema=official['gt_geometry_schema'],
                  prediction_uses_time_varying_gt_extrinsics=False, per_seq=rows,
                  scopes={hand: {name: aggregate([r[name][hand] for r in rows])
                                 for name in ('ours_native_c0', 'handflow_native_vipe_world')}
                          for hand in ('both', 'left', 'right')})
    atomic_json(output, result)
    return result


def main():
    import torch
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('official-report', 'run-root', 'handflow-root', 'gt-cache-root', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    result = score_report(args.official_report, args.run_root, args.handflow_root, args.gt_cache_root, args.output, args.force)
    print(json.dumps(result['scopes'], indent=2))


if __name__ == '__main__':
    main()
