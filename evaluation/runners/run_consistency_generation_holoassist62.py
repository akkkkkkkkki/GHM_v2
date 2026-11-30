#!/usr/bin/env python3
"""Matched-step C0-to-Ci consistency generation ablation on 62 held-out HoloAssist actions.

Dry-run only audits inputs; model inference runs only without --dry-run.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.run_generation_diversity import execute, metadata_matches, read_json, write_json
from script import run_reconstruction_generation_taco_test as taco

SELECTION = ROOT.parent / 'gen_hand_eval_data/holoassist_latentact_action_start_v1/tasks_train_official_cam_filter.json'
BASE_MANIFEST = ROOT / 'eval_out_generation_metrics/reconstruction_promotes_generation_wrist_full62_ddim2/comparison_manifest.json'
DATA_ROOT = ROOT.parent / 'gen_hand_eval_data/holoassist_latentact_action_start_v1/staging/holoassist'
NAMES = taco.CONSISTENCY_NAMES
CHECKPOINTS = taco.CONSISTENCY_CHECKPOINTS


def audit() -> tuple[list[dict], dict[str, dict], dict]:
    selected = read_json(SELECTION)['records']
    if len(selected) != 62 or len({r['condition_id'] for r in selected}) != 62:
        raise ValueError('Expected 62 unique held-out actions')
    if any(r['split'] != 'val' or r.get('genhand_train_video_overlap') is not False
           or not r.get('source_video_group') for r in selected):
        raise ValueError('Selection is not validation-video held out')
    base = read_json(BASE_MANIFEST)
    templates = {e['condition_id']: e for e in base['entries']
                 if e['method'] == 'diffusion_only_0913_step420k'}
    if set(templates) != {r['condition_id'] for r in selected}:
        raise ValueError('Base manifest does not cover the audited 62 exactly')
    train_manifest = ROOT.parent / 'gen_hand_offline_data/gen_hand/staging/holoassist_lt120_clean_20260908/manifests/train.jsonl'
    train_sources = {json.loads(line)['source_path'] for line in train_manifest.read_text().splitlines()}
    for record in selected:
        if Path(record['h5']).resolve() != Path(templates[record['condition_id']]['gt_h5']).resolve():
            raise ValueError(f"GT mismatch: {record['condition_id']}")
        if not Path(record['h5']).is_file() or str(Path(record['source_h5']).resolve()) in train_sources:
            raise ValueError(f"Missing GT or action present in training: {record['condition_id']}")
    taco.NAMES, taco.CHECKPOINTS = NAMES, CHECKPOINTS
    pair = taco.verify_consistency_pair()
    provenance = {}
    for method, name in NAMES.items():
        run = ROOT.parent / 'outputs/runs' / name
        staged = taco.CONSISTENCY_STAGED_RUNS / name
        config = (staged / 'resolved_config.yaml').read_text(encoding='utf-8')
        if 'holoassist_lt120_clean_20260908' not in config:
            raise ValueError(f'{method}: different HoloAssist training source')
        provenance[method] = {
            'checkpoint': str(CHECKPOINTS[method]),
            'config_sha256': hashlib.sha256(config.encode()).hexdigest(),
            'training_code_fingerprint': read_json(staged / 'training_provenance.json')['training_code_fingerprint']['digest'],
        }
    metadata = {'actions': 62, 'source_videos': len({r['source_video_group'] for r in selected}),
                'training_action_overlap': 0, 'pair': pair, 'training_provenance': provenance,
                'protocol': 'full-action 120 frames, generation_wrist, DDIM5, CFG1, right hand',
                'limitations': ['Both arms receive future GT 2D wrist.',
                                'Code fingerprints and independent training initializations differ.',
                                'One inference seed does not measure sampling diversity.']}
    return selected, templates, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'eval_out_generation_metrics/consistency_generation_holoassist62_step416640_ddim5_k1')
    parser.add_argument('--gpu-ids', default=os.environ.get('GPU_IDS', '0'))
    parser.add_argument('--python', default=os.environ.get('PYTHON', '/root/miniconda3/envs/genmo/bin/python'))
    parser.add_argument('--stage', choices=('all', 'infer', 'evaluate'), default='all')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    gpu_ids = [item.strip() for item in args.gpu_ids.split(',') if item.strip()]
    if not gpu_ids:
        parser.error('Supply one or more GPU IDs')
    records, templates, audit_result = audit()
    output = args.output_dir.resolve()
    config = {'checkpoints': {m: str(p) for m, p in CHECKPOINTS.items()},
              'selection_sha256': hashlib.sha256(SELECTION.read_bytes()).hexdigest(),
              'base_manifest_sha256': hashlib.sha256(BASE_MANIFEST.read_bytes()).hexdigest(),
              'seed': 0, 'ddim_steps': 5, 'cfg': 1, 'task': 'generation_wrist',
              'resample_frames': 120, 'audit': audit_result}
    config_path = output / 'run_config.json'
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError('Existing output has different settings; choose another --output-dir')
    if output.exists() and not config_path.exists() and any(output.iterdir()):
        raise ValueError('Nonempty output directory lacks run_config.json')
    print(json.dumps({'audit': audit_result, 'predictions': 124,
                      'output': str(output)}, indent=2), flush=True)
    if args.dry_run:
        return
    write_json(config_path, config)
    write_json(output / 'selection.json', {'records': records, 'audit': audit_result})
    env = {**os.environ, 'PYTHON': args.python, 'EXP': '',
           'EVALUATE_TASKS': 'generation_wrist', 'EVAL_INFERENCE_SEED': '0',
           'EVAL_FORCE_ZERO_NOISE': '0', 'EVAL_GUIDANCE_SCALE': '1',
           'EVAL_GENERATION_DIFFUSION_STEPS': '5', 'EVAL_CFG_STRICT_TEXT_UNCOND': '1',
           'EVAL_SKIP_RENDER': '1', 'VISUAL_SIDECAR_ROOT': '',
           'RECONSTRUCTION_INFERENCE_MODE': 'regression', 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    entries = []
    for method, checkpoint in CHECKPOINTS.items():
        # checkpoint_utils.sh normalizes epoch19-val_loss_*.ckpt to epoch19.
        label = NAMES[method] + '__epoch19'
        inference = output / f'inference/{method}'
        pending = []
        for record in records:
            condition_id = record['condition_id']
            prediction = inference / f'holoassist/val/{label}/{condition_id}/.work/generation_wrist/predict_output.pt'
            expected = {'seed': 0, 'mode': 'generation_wrist', 'force_zero_noise': False,
                        'guidance_scale': 1.0, 'cfg_strict_text_uncond': True}
            if not prediction.is_file() or prediction.stat().st_size == 0 or not metadata_matches(
                    prediction.with_name('input_sample.info.json'), expected):
                pending.append(str(record['seq_id']))
            entry = copy.deepcopy(templates[condition_id])
            entry.update({'method': method, 'rollout_id': 'seed_0',
                          'prediction_path': str(prediction)})
            entry['options'].update({'evaluation_protocol': 'full_action_120',
                                     'source_video_group': record['source_video_group'],
                                     'generation_mode': 'generation_wrist',
                                     'conditioning_protocol': 'oracle_full_future_2d_wrist',
                                     'inference_seed': 0, 'ddim_steps': 5,
                                     'guidance_scale': 1.0})
            entry['options'].pop('native_window_steps', None)
            entries.append(entry)
        if pending and args.stage == 'evaluate':
            raise ValueError(f'{method}: {len(pending)} predictions missing or mismatched')
        if pending:
            command = ['bash', str(ROOT / 'eval_oi2clip.sh'), '--ckpt-path',
                       str(taco.CONSISTENCY_STAGED_CHECKPOINTS[method]),
                       '--dataset', 'holoassist', '--data-root', str(DATA_ROOT), '--no-test',
                       '--no-train', '--val', ','.join(pending), '--out-root', str(inference),
                       '--parallel', str(len(gpu_ids)), '--gpus', ','.join(gpu_ids),
                       '--no-first-image-background']
            execute(command, env, output / f'logs/{method}.log')
        for entry in entries[-len(records):]:
            prediction = Path(entry['prediction_path'])
            if not prediction.is_file() or prediction.stat().st_size == 0 or not metadata_matches(
                    prediction.with_name('input_sample.info.json'), expected):
                raise ValueError(f'Missing or incompatible prediction: {prediction}')
    if Counter((e['method'], e['condition_id']) for e in entries) != Counter(
            (m, r['condition_id']) for m in NAMES for r in records):
        raise ValueError('Incomplete paired manifest')
    manifest = output / 'comparison_manifest.json'
    write_json(manifest, {'kind': 'generation_manifest_v1', 'protocol': 'full_sequence',
                          'entries': entries, 'audit': audit_result})
    if args.stage == 'infer':
        return
    execute([args.python, str(ROOT / 'hand_eval/scripts/evaluate_generation.py'),
             '--manifest', str(manifest), '--output-dir', str(output / 'metrics'),
             '--protocol', 'full_sequence', '--resample-frames', '120',
             '--best-of', '1', '--aggregate-hands', 'right', '--no-plots'],
            env, output / 'logs/metrics.log')
    execute([args.python, str(ROOT / 'script/evaluate_dynamic_generation.py'),
             '--manifest', str(manifest), '--output-dir', str(output / 'motion_with_baselines'),
             '--include-wrist-baseline', '--decode-workers', '4',
             '--existing-motion-csv', str(output / 'metrics/per_condition.csv')],
            env, output / 'logs/dynamics.log')
    print(f"Completed: {output / 'metrics/summary.md'}", flush=True)


if __name__ == '__main__':
    main()
