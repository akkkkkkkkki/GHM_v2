#!/usr/bin/env python3
"""Compare retained diffusion-only and mixed checkpoints on the complete TACO test split.

Full-test inference uses H5-embedded visual inputs for both models. Heavy model
inference is never performed by --dry-run or --audit-only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.run_generation_diversity import execute, metadata_matches, read_json, write_json

DATA = ROOT.parent / 'gen_hand_offline_data/gen_hand/mano_hand_v5_full/taco'
RUNS = ROOT.parent / 'outputs/runs'
TRAIN = ROOT.parent / 'gen_hand_offline_data/gen_hand/ego/taco/train'
RECON_TRAIN = ROOT.parent / 'gen_hand_offline_data/120h5/ego/taco/train'
NAMES = {
    'diffusion_only': '0913_xperience_holoassist_diffusion_only_20260914_071958',
    'mixed': '0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0_20260910_221702',
}
CHECKPOINTS = {
    'diffusion_only': RUNS / NAMES['diffusion_only'] / 'checkpoints/generation_ablation_pinned/step00440000.ckpt',
    'mixed': RUNS / NAMES['mixed'] / 'checkpoints/generation_ablation_pinned/step00420000.ckpt',
}
CONSISTENCY_NAMES = {
    'without_consistency': '0917_xperience_holoassist_lr_warmup_no_c0ci_consistency_20260917_134206',
    'with_consistency': '0912_xperience_holoassist_lr_warmup4k_min5e5_20260912_105019',
}
CONSISTENCY_CHECKPOINTS = {
    'without_consistency': RUNS / CONSISTENCY_NAMES['without_consistency'] / 'checkpoints/epoch19-val_loss_total0.0325.ckpt',
    'with_consistency': RUNS / CONSISTENCY_NAMES['with_consistency'] / 'checkpoints/epoch19-val_loss_total0.0328.ckpt',
}
CONSISTENCY_STAGED_RUNS = ROOT.parent / 'outputs/consistency_generation_checkpoint_cache_step416640'
CONSISTENCY_STAGED_CHECKPOINTS = {
    method: CONSISTENCY_STAGED_RUNS / CONSISTENCY_NAMES[method] / 'checkpoints' / path.name
    for method, path in CONSISTENCY_CHECKPOINTS.items()
}
SIDECARS = ROOT.parent / 'gen_hand_offline_data/gen_hand/hamer_yolo_h5/taco/test'


def verify_consistency_pair() -> dict:
    """Fail if the proposed pair is not the matched-step, two-weight ablation."""
    import yaml
    from script.eval_metrics.run_consistency_infill_common70 import checkpoint_step, config_differences

    configs = {}
    for method, name in NAMES.items():
        config_path = CONSISTENCY_STAGED_RUNS / name / 'resolved_config.yaml'
        configs[method] = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        step = checkpoint_step(CONSISTENCY_STAGED_CHECKPOINTS[method])
        if step != 416640:
            raise ValueError(f'{method}: expected step 416640, found {step}')
        weights = configs[method]['model']['pipeline']['args']['weights']
        expected = 0.0 if method == 'without_consistency' else 0.0833333333
        for key in ('go_c0_to_ci_consistency', 'transl_c0_to_ci_consistency'):
            if abs(float(weights[key]) - expected) > 1e-10:
                raise ValueError(f'{method}: unexpected {key}={weights[key]}')
    differences = config_differences(configs['without_consistency'], configs['with_consistency'])
    substantive = {item['path'] for item in differences if 'missing_in' not in item}
    expected_differences = {
        'model.pipeline.args.weights.go_c0_to_ci_consistency',
        'model.pipeline.args.weights.transl_c0_to_ci_consistency',
    }
    if substantive != expected_differences:
        raise ValueError(f'Not a two-weight-only config ablation: {sorted(substantive)}')
    return {'matched_step': 416640, 'changed_config_fields': sorted(substantive),
            'caveat': 'Training code fingerprints and random initialization differ; this is one matched-step run pair.'}


def video_id(path: Path) -> str:
    import h5py
    with h5py.File(path, 'r') as handle:
        metadata = json.loads(handle['meta'].attrs['extrinsics_sidecar_meta_json'])
    if metadata.get('dataset') != 'taco' or metadata.get('split') != path.parent.name:
        raise ValueError(f'Unexpected dataset/split provenance: {path}')
    value = metadata.get('videoTime')
    if not value:
        raise ValueError(f'Missing source-video identifier: {path}')
    return str(value)


def audit(data_root: Path) -> tuple[list[dict], dict]:
    import h5py
    train_files = sorted(TRAIN.glob('seq_*.h5'))
    test_files = sorted(data_root.joinpath('test').glob('seq_*.h5'))
    if len(train_files) != 857 or len(test_files) != 1942:
        raise ValueError(f'Unexpected TACO split sizes: train={len(train_files)}, test={len(test_files)}')
    train_ids = {int(path.stem.removeprefix('seq_')) for path in train_files}
    recon_files = list(RECON_TRAIN.glob('seq_*_w*.h5'))
    recon_ids = {int(re.fullmatch(r'seq_(\d+)_w\d+_s\d+_e\d+\.h5', path.name).group(1))
                 for path in recon_files}
    if len(recon_files) != 1663 or recon_ids != train_ids:
        raise ValueError('Reconstruction TACO windows do not match the audited text-train IDs')
    train_videos = {video_id(path) for path in train_files}
    records = []
    for path in test_files:
        seq_id = int(re.fullmatch(r'seq_(\d+)\.h5', path.name).group(1))
        with h5py.File(path, 'r') as handle:
            length = int(handle['f_imgseq'].shape[0])
            valid = handle['mask/hand_valid_mask'][:]
            if valid.shape != (length, 2):
                raise ValueError(f'Unexpected hand validity shape: {path}')
            metadata = json.loads(handle['meta'].attrs['extrinsics_sidecar_meta_json'])
            if metadata.get('dataset') != 'taco' or metadata.get('split') != 'test':
                raise ValueError(f'Unexpected test provenance: {path}')
            video = metadata.get('videoTime')
        if not video or video in train_videos or length < 60 or int(valid[:, 1].sum()) < 60:
            raise ValueError(f'Ineligible or training-overlapping test action: {path}')
        records.append({'seq_id': seq_id, 'condition_id': path.stem,
                        'h5': str(path), 'source_video_group': str(video),
                        'length': length, 'valid_right_frames': int(valid[:, 1].sum()),
                        'has_yolo_sidecar': (SIDECARS / f'{seq_id}.h5').is_file()})
    records.sort(key=lambda item: item['seq_id'])
    if len({r['condition_id'] for r in records}) != 1942:
        raise ValueError('Duplicate test sequence identifiers')
    provenance = {}
    for method, name in NAMES.items():
        run = RUNS / name
        config_path = (CONSISTENCY_STAGED_RUNS / name / 'resolved_config.yaml'
                       if tuple(NAMES) == ('without_consistency', 'with_consistency')
                       else run / 'resolved_config.yaml')
        config = config_path.read_text(encoding='utf-8')
        if str(TRAIN) not in config or '120h5/ego/taco/train' not in config:
            raise ValueError(f'{method} was not trained on the audited TACO train source')
        provenance[method] = {
            'resolved_config': str(run / 'resolved_config.yaml'),
            'config_sha256': hashlib.sha256(config.encode()).hexdigest(),
            'training_code_fingerprint': read_json(config_path.parent / 'training_provenance.json')['training_code_fingerprint']['digest'],
        }
    result = {'test_actions': len(records), 'test_videos': len({r['source_video_group'] for r in records}),
              'train_files': len(train_files), 'recon_train_windows': len(recon_files),
              'train_videos': len(train_videos),
              'test_train_video_overlap': 0, 'yolo_sidecars': sum(r['has_yolo_sidecar'] for r in records),
              'min_length': min(r['length'] for r in records),
              'min_valid_right_frames': min(r['valid_right_frames'] for r in records),
              'visual_input': 'H5-embedded features, shared across both model arms; no external sidecar',
              'training_provenance': provenance,
              'limitations': [
                  ('The checkpoints match at 416640 steps, but the independent training runs have '
                   'different training-code fingerprints and random initializations.'
                   if tuple(NAMES) == ('without_consistency', 'with_consistency') else
                   'Retained checkpoints differ in optimizer step (440k versus 420k) and training-code fingerprint.'),
                  'Future GT 2D wrist is supplied to both models; a wrist-following baseline is required for interpretation.',
                  'One inference seed cannot establish a difference in sampling determinism.',
              ]}
    return records, result


def summarize(report: dict, records: list[dict], seeds: list[int], output: Path) -> None:
    import numpy as np
    from script.summarize_generation_diversity import METRICS, metric_value
    expected = Counter((m, r['condition_id']) for m in NAMES for r in records)
    conditions = report['conditions']
    if Counter((c['method'], c['condition_id']) for c in conditions) != expected:
        raise ValueError('Missing or duplicate method/action scores')
    values = {}
    for condition in conditions:
        rolls = condition['rollouts']
        if Counter(r['rollout_id'] for r in rolls) != Counter(f'seed_{s}' for s in seeds):
            raise ValueError('Missing or duplicate seed scores')
        for metric, path in METRICS.items():
            sample_values = [metric_value(roll, path) for roll in rolls]
            values[condition['method'], condition['condition_id'], metric] = (
                float(np.mean(sample_values)) if all(v is not None for v in sample_values) else None)
    method_a, method_b = tuple(NAMES)
    title = ('diffusion-only versus mixed' if method_a == 'diffusion_only'
             else 'without versus with C0-to-Ci consistency')
    lines = [f'# TACO full-test {title}', '',
             f"{len(records)} sequences from {len({r['source_video_group'] for r in records})} test videos; "
             'video overlap with the old TACO train source: 0.',
             f'Seeds: {seeds}. Main metric: mean-sample absolute trajectory DTW; lower is better.',
             '95% intervals use 10,000 paired source-video-cluster bootstrap draws.',
             'Both models use the same embedded visual features and future GT 2D wrist.', '',
             f'| Metric | N | {method_a} | {method_b} | Gain ({method_a} minus {method_b}) | 95% CI of gain |',
             '| --- | ---: | ---: | ---: | ---: | --- |']
    comparisons = []
    for metric in METRICS:
        valid = [r for r in records if all(values[m, r['condition_id'], metric] is not None for m in NAMES)]
        if not valid:
            continue
        a = np.array([values[method_a, r['condition_id'], metric] for r in valid])
        b = np.array([values[method_b, r['condition_id'], metric] for r in valid])
        groups = sorted({r['source_video_group'] for r in valid})
        sums = np.array([sum((a-b)[[r['source_video_group'] == group for r in valid]]) for group in groups])
        sizes = np.array([sum(r['source_video_group'] == group for r in valid) for group in groups])
        rng = np.random.default_rng(20260923)
        draws = rng.integers(len(groups), size=(10000, len(groups)))
        means = sums[draws].sum(1) / sizes[draws].sum(1)
        ci = np.quantile(means, [.025, .975])
        comparisons.append({'metric': metric, 'n': len(valid), 'videos': len(groups),
                            method_a: float(a.mean()), method_b: float(b.mean()),
                            'gain': float((a-b).mean()), 'ci95': ci.tolist()})
        lines.append(f'| {metric} | {len(valid)} | {a.mean():.3f} | {b.mean():.3f} | '
                     f'{(a-b).mean():.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] |')
    lines += ['', 'Frozen-pose/static and frozen-pose/future-wrist controls are in',
              '`motion_with_baselines/dynamic_evaluation.md` (right hand).',
              'A model-to-model gain alone does not establish learned motion beyond the wrist input.', '']
    write_json(output / 'paired_mean_sample_summary.json', {'seeds': seeds, 'comparisons': comparisons})
    (output / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    global NAMES, CHECKPOINTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', choices=('reconstruction', 'consistency'), default='reconstruction')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--data-root', type=Path, default=DATA,
                        help='TACO parent directory containing test/seq_*.h5 (must be visible on the GPU node)')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--gpu-ids', default=os.environ.get('GPU_IDS', '0'))
    parser.add_argument('--python', default=os.environ.get('PYTHON', '/root/miniconda3/envs/genmo/bin/python'))
    parser.add_argument('--stage', choices=('all', 'infer', 'evaluate'), default='all')
    parser.add_argument('--only-method')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if args.pair == 'consistency':
        NAMES, CHECKPOINTS = CONSISTENCY_NAMES, CONSISTENCY_CHECKPOINTS
    if args.output_dir is None:
        name = ('reconstruction_generation_taco_test1942_d440k_m420k_ddim5_k1'
                if args.pair == 'reconstruction' else 'consistency_generation_taco_test1942_step416640_ddim5_k1')
        args.output_dir = ROOT / 'eval_out_generation_metrics' / name
    if args.only_method and args.only_method not in NAMES:
        parser.error(f'--only-method must be one of {tuple(NAMES)}')
    if args.only_method and args.stage != 'infer':
        parser.error('--only-method requires --stage infer')
    if not args.seeds or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds must be distinct nonnegative integers')
    args.seeds.sort()
    gpu_ids = [x.strip() for x in args.gpu_ids.split(',') if x.strip()]
    if not gpu_ids:
        parser.error('At least one GPU ID is required')
    args.data_root = args.data_root.resolve()
    records, audit_result = audit(args.data_root)
    for method, path in CHECKPOINTS.items():
        valid_name = (re.fullmatch(r'step\d+\.ckpt', path.name) if args.pair == 'reconstruction'
                      else re.fullmatch(r'epoch19-val_loss_total[\d.]+\.ckpt', path.name))
        available = (path.is_file() if args.pair == 'reconstruction'
                     else CONSISTENCY_STAGED_CHECKPOINTS[method].is_file())
        if not valid_name or not available:
            required = path if args.pair == 'reconstruction' else CONSISTENCY_STAGED_CHECKPOINTS[method]
            raise FileNotFoundError(f'{method}: checkpoint unavailable: {required}')
    if args.pair == 'consistency':
        audit_result['consistency_pair'] = verify_consistency_pair()
    output = args.output_dir.resolve()
    config = {'checkpoints': {method: str(path) for method, path in CHECKPOINTS.items()},
              'seeds': args.seeds, 'ddim_steps': 5, 'cfg': 1,
              'task': 'generation_wrist', 'input_root': str(args.data_root),
              'visual_input': 'embedded', 'resample_frames': 120,
              'aggregate_hands': 'right', 'audit': audit_result}
    config_path = output / 'run_config.json'
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError('Output settings changed; choose a new --output-dir')
    if output.exists() and not config_path.exists() and any(output.iterdir()):
        raise ValueError('Nonempty output directory lacks run_config.json')
    print(json.dumps({'audit': audit_result, 'output': str(output),
                      'predictions': len(records)*len(NAMES)*len(args.seeds)}, indent=2), flush=True)
    if args.dry_run:
        return
    write_json(config_path, config)
    write_json(output / 'matched_selection.json', {'records': records, 'audit': audit_result})
    if args.audit_only:
        return
    env = {**os.environ, 'PYTHON': args.python, 'EXP': '', 'EVALUATE_TASKS': 'generation_wrist',
           'EVAL_FORCE_ZERO_NOISE': '0', 'EVAL_GUIDANCE_SCALE': '1',
           'EVAL_GENERATION_DIFFUSION_STEPS': '5', 'EVAL_CFG_STRICT_TEXT_UNCOND': '1',
           'EVAL_SKIP_RENDER': '1', 'VISUAL_SIDECAR_ROOT': '',
           'RECONSTRUCTION_INFERENCE_MODE': 'regression', 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    entries = []
    for method, checkpoint in CHECKPOINTS.items():
        if args.only_method and method != args.only_method:
            continue
        checkpoint_label = checkpoint.stem if args.pair == 'reconstruction' else 'epoch19'
        label = NAMES[method] + '__' + checkpoint_label
        for seed in args.seeds:
            inference = output / f'inference/{method}/seed_{seed}'
            expected_meta = {'seed': seed, 'mode': 'generation_wrist', 'force_zero_noise': False,
                             'guidance_scale': 1.0, 'cfg_strict_text_uncond': True}
            pending = []
            for record in records:
                prediction = inference / f"taco/test/{label}/{record['condition_id']}/.work/generation_wrist/predict_output.pt"
                if not prediction.is_file() or prediction.stat().st_size == 0 or not metadata_matches(prediction.with_name('input_sample.info.json'), expected_meta):
                    pending.append(str(record['seq_id']))
                entries.append({'method': method, 'condition_id': record['condition_id'],
                                'rollout_id': f'seed_{seed}', 'adapter': 'genhand_pt',
                                'prediction_path': str(prediction), 'gt_h5': record['h5'],
                                'fps': 30.0, 'gt_fps': 30.0, 'gt_start_frame': 0,
                                'options': {'evaluation_protocol': 'full_action_120',
                                            'source_video_group': record['source_video_group'],
                                            'generation_mode': 'generation_wrist',
                                            'conditioning_protocol': 'oracle_full_future_2d_wrist',
                                            'visual_input': 'H5-embedded', 'inference_seed': seed,
                                            'ddim_steps': 5, 'guidance_scale': 1.0,
                                            'allow_missing_object_point': True}})
            if pending and args.stage != 'evaluate':
                inference_checkpoint = (CONSISTENCY_STAGED_CHECKPOINTS[method] if args.pair == 'consistency'
                                        else checkpoint)
                command = ['bash', str(ROOT / 'eval_oi2clip.sh'), '--ckpt-path', str(inference_checkpoint),
                           '--dataset', 'taco', '--data-root', str(args.data_root), '--no-train', '--no-val',
                           '--test', ','.join(pending), '--out-root', str(inference),
                           '--parallel', str(len(gpu_ids)), '--gpus', ','.join(gpu_ids),
                           '--no-first-image-background']
                execute(command, {**env, 'EVAL_INFERENCE_SEED': str(seed)}, output / f'logs/{method}_seed{seed}.log')
            if pending and args.stage == 'evaluate':
                raise ValueError(f'{method} seed {seed}: {len(pending)} predictions missing or mismatched')
            for entry in entries[-len(records):]:
                prediction = Path(entry['prediction_path'])
                if not prediction.is_file() or prediction.stat().st_size == 0 or not metadata_matches(
                        prediction.with_name('input_sample.info.json'), expected_meta):
                    raise ValueError(f'Missing or incompatible prediction: {prediction}')
    if args.only_method:
        return
    if Counter((e['method'], e['condition_id'], e['rollout_id']) for e in entries) != Counter(
            (m, r['condition_id'], f'seed_{seed}') for m in NAMES for r in records for seed in args.seeds):
        raise ValueError('Incomplete paired prediction manifest')
    manifest = output / 'comparison_manifest.json'
    write_json(manifest, {'kind': 'generation_manifest_v1', 'protocol': 'full_sequence',
                          'entries': entries, 'audit': audit_result})
    if args.stage == 'infer':
        return
    execute([args.python, str(ROOT / 'hand_eval/scripts/evaluate_generation.py'),
             '--manifest', str(manifest), '--output-dir', str(output / 'metrics'),
             '--protocol', 'full_sequence', '--resample-frames', '120',
             '--best-of', str(len(args.seeds)), '--aggregate-hands', 'right', '--no-plots'],
            env, output / 'logs/metrics.log')
    summarize(read_json(output / 'metrics/report.json'), records, args.seeds, output)
    first = output / 'first_seed_manifest.json'
    write_json(first, {'protocol': 'full_sequence',
                       'entries': [e for e in entries if e['rollout_id'] == f'seed_{args.seeds[0]}']})
    execute([args.python, str(ROOT / 'script/evaluate_dynamic_generation.py'),
             '--manifest', str(first), '--output-dir', str(output / 'motion_with_baselines'),
             '--include-wrist-baseline', '--decode-workers', '4',
             '--existing-motion-csv', str(output / 'metrics/per_condition.csv')],
            env, output / 'logs/dynamics.log')
    print(f"Completed: {output / 'summary.md'}", flush=True)


if __name__ == '__main__':
    main()
