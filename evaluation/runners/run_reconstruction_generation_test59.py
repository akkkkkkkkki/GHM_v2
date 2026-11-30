#!/usr/bin/env python3
"""Reconstruction-training diagnostic on the fixed 59 actions, with leakage strata.

This compares existing, imperfectly matched training runs. --dry-run is read-only;
--audit-only writes the input/training-overlap audit without loading a model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.run_generation_diversity import execute, metadata_matches, pin_checkpoint, read_json, write_json

BASE = ROOT / 'eval_out_generation_metrics/0917_step350k_latentact_tasks_test_expanded_wrist_cfg1_ddim5_fullseq'
RUNS = ROOT.parent / 'outputs/runs'
RUN_NAMES = {
    'diffusion_only': '0913_xperience_holoassist_diffusion_only_20260914_071958',
    'mixed': '0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0_20260910_221702',
}
DEFAULTS = {
    'diffusion_only': RUNS / RUN_NAMES['diffusion_only'] / 'checkpoints/eval_keep/official_v7_best3/step00440000.ckpt',
    'mixed': RUNS / RUN_NAMES['mixed'] / 'checkpoints/eval_keep/best3/step00420000.ckpt',
}
TRAIN_MANIFEST = ROOT.parent / 'gen_hand_offline_data/gen_hand/staging/holoassist_lt120_clean_20260908/manifests/train.jsonl'
SELECTION = ROOT.parent / 'gen_hand_eval_data/holoassist_latentact_tasks_test_expanded_v1/tasks_test_official_cam_filter.json'


def audit_inputs():
    base = read_json(BASE / 'comparison_manifest.json')
    templates = {e['condition_id']: e for e in base['entries'] if e['adapter'] == 'genhand_pt'}
    if len(templates) != 59:
        raise ValueError('Expected the existing 59-action manifest')
    selection = read_json(SELECTION)
    records = [r for r in selection['records'] if r['condition_id'] in templates]
    if Counter(r['condition_id'] for r in records) != Counter({cid: 1 for cid in templates}):
        raise ValueError('Selection does not cover each of the 59 actions exactly once')
    # Resolve only queried sources: resolving all 17,744 shared-FS paths is slow.
    training_sources = {json.loads(line)['source_path'] for line in TRAIN_MANIFEST.read_text().splitlines()}
    for r in records:
        if Path(r['h5']).resolve() != Path(templates[r['condition_id']]['gt_h5']).resolve():
            raise ValueError(f"GT mismatch: {r['condition_id']}")
        source = str(Path(r['source_h5']).resolve())
        r['in_old_training_manifest'] = source in training_sources
        r['old_runs_video_holdout'] = r['genhand_source_split'] == 'val' and not r['genhand_train_video_overlap']
    counts = {
        'all59_diagnostic': len(records),
        'seen50': sum(r['in_old_training_manifest'] for r in records),
        'unseen9': sum(not r['in_old_training_manifest'] for r in records),
        'video_holdout8': sum(r['old_runs_video_holdout'] for r in records),
    }
    if list(counts.values()) != [59, 50, 9, 8]:
        raise ValueError(f'Training audit changed; inspect before evaluating: {counts}')
    provenance = {}
    for method, name in RUN_NAMES.items():
        run = RUNS / name
        config = (run / 'resolved_config.yaml').read_text()
        if 'holoassist_lt120_clean_20260908' not in config or 'no_latentact_tasks_test' in config:
            raise ValueError(f'Unexpected training view for {method}')
        provenance[method] = {
            'resolved_config': str(run / 'resolved_config.yaml'),
            'config_sha256': hashlib.sha256(config.encode()).hexdigest(),
            'training_code_fingerprint': read_json(run / 'training_provenance.json')['training_code_fingerprint']['digest'],
        }
    audit = {'counts': counts, 'training_manifest': str(TRAIN_MANIFEST),
             'training_manifest_sha256': hashlib.sha256(TRAIN_MANIFEST.read_bytes()).hexdigest(),
             'training_provenance': provenance,
             'primary_metric': 'trajectory_dtw_mm averaged across seeds, then equally across actions',
             'limitations': [
                 '50/59 actions occur in the old training manifest; all59 is not a held-out test for these models.',
                 'The 8 validation-video actions are the strictest held-out subset; their sample size is small.',
                 'The runs have different training-code fingerprints. Default retained checkpoints are 440k versus 420k.',
                 'Inference-seed variation and source-video bootstrap do not measure training-seed uncertainty.',
                 'Both methods receive future GT 2D wrist conditioning; this is conditional generation.',
             ]}
    return templates, records, audit


def subset(records, name):
    return [r for r in records if name == 'all59_diagnostic'
            or (name == 'seen50' and r['in_old_training_manifest'])
            or (name == 'unseen9' and not r['in_old_training_manifest'])
            or (name == 'video_holdout8' and r['old_runs_video_holdout'])]


def summarize(report, records, seeds, audit, output):
    import numpy as np
    from script.summarize_generation_diversity import METRICS, DIVERSITY, metric_value
    expected = Counter((m, r['condition_id']) for m in RUN_NAMES for r in records)
    if Counter((c['method'], c['condition_id']) for c in report['conditions']) != expected:
        raise ValueError('Incomplete method/action coverage')
    values = {}
    for condition in report['conditions']:
        rolls = condition['rollouts']
        if Counter(r['rollout_id'] for r in rolls) != Counter(f'seed_{s}' for s in seeds):
            raise ValueError('Incomplete or duplicate seed coverage')
        row = {}
        for metric, path in METRICS.items():
            v = [metric_value(r, path) for r in rolls]
            row[metric] = float(np.mean(v)) if all(x is not None for x in v) else None
        if len(seeds) > 1:
            diversity = condition['diversity']
            pairs = len(seeds) * (len(seeds) - 1) // 2
            if not diversity.get('available') or diversity['pair_count'] != pairs:
                raise ValueError('Incomplete diversity support')
            for key in DIVERSITY:
                if diversity[key]['count'] != pairs:
                    raise ValueError(f'Incomplete diversity metric: {key}')
                row[f'diversity_{key}'] = diversity[key]['mean']
        values[condition['method'], condition['condition_id']] = row
    lines = ['# Diffusion-only versus mixed on the current 59 actions', '',
             *[f'- {s}' for s in audit['limitations']], '',
             f'Seeds: {seeds}. Primary: mean-sample trajectory DTW. Positive gain favors mixed.',
             '95% intervals resample source videos (10,000 paired cluster draws). All seeds remain in the mean.',
             'Diversity is descriptive: lower means less sampling variation, not necessarily better generation.', '']
    comparisons = []
    for group in audit['counts']:
        selected = subset(records, group)
        lines += [f'## {group}', '', '| Metric | N | Diffusion-only | Mixed | Gain | 95% CI of gain |',
                  '| --- | ---: | ---: | ---: | ---: | --- |']
        for metric in next(iter(values.values())):
            valid = [r for r in selected if all(values[m, r['condition_id']][metric] is not None for m in RUN_NAMES)]
            if not valid:
                continue
            a = np.array([values['diffusion_only', r['condition_id']][metric] for r in valid])
            b = np.array([values['mixed', r['condition_id']][metric] for r in valid])
            groups = sorted({r['source_video_group'] for r in valid})
            deltas = [a[[r['source_video_group'] == g for r in valid]] - b[[r['source_video_group'] == g for r in valid]] for g in groups]
            rng = np.random.default_rng(20260922)
            draws = rng.integers(len(groups), size=(10000, len(groups)))
            sums = np.array([d.sum() for d in deltas]); sizes = np.array([len(d) for d in deltas])
            ci = np.quantile(sums[draws].sum(1) / sizes[draws].sum(1), [.025, .975])
            row = dict(subset=group, metric=metric, n=len(valid), videos=len(groups),
                       diffusion_only=float(a.mean()), mixed=float(b.mean()), gain=float((a-b).mean()),
                       ci95=ci.tolist(), action_win_rate=float((a>b).mean()))
            comparisons.append(row)
            lines.append(f"| {metric} | {len(valid)} | {a.mean():.3f} | {b.mean():.3f} | {(a-b).mean():.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] |")
        lines.append('')
    write_json(output / 'paired_mean_sample_summary.json', {'audit': audit, 'seeds': seeds, 'comparisons': comparisons})
    (output / 'summary.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for method in RUN_NAMES:
        parser.add_argument('--' + method.replace('_', '-') + '-checkpoint', type=Path, default=DEFAULTS[method])
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'eval_out_generation_metrics/reconstruction_generation_test59_d440k_m420k_ddim5_k1')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--gpu-ids', default=os.environ.get('GPU_IDS', '0'))
    parser.add_argument('--python', default=os.environ.get('PYTHON', '/root/miniconda3/envs/genmo/bin/python'))
    parser.add_argument('--stage', choices=['all', 'infer', 'evaluate'], default='all')
    parser.add_argument('--only-method', choices=list(RUN_NAMES),
                        help='For --stage infer, run one arm independently on another GPU set')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if args.only_method and args.stage != 'infer':
        parser.error('--only-method requires --stage infer')
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error('Seeds must be distinct nonnegative integers')
    args.seeds.sort()
    gpu_ids = [x.strip() for x in args.gpu_ids.split(',') if x.strip()]
    if not gpu_ids:
        parser.error('Empty GPU list')
    templates, records, audit = audit_inputs()
    checkpoints = {m: getattr(args, m + '_checkpoint').absolute() for m in RUN_NAMES}
    pinned = {}
    for m, path in checkpoints.items():
        if not re.fullmatch(r'step\d+\.ckpt', path.name):
            raise ValueError('Use a step-named checkpoint so its identity remains explicit')
        if RUNS / RUN_NAMES[m] not in path.parents:
            raise ValueError(f'{m}: checkpoint must remain inside its original run/config directory')
        pinned[m] = RUNS / RUN_NAMES[m] / 'checkpoints/generation_ablation_pinned' / path.name
    config = {'checkpoints': {m: str(p) for m, p in checkpoints.items()}, 'seeds': args.seeds,
              'ddim_steps': 5, 'cfg': 1, 'task': 'generation_wrist', 'resample_frames': 120,
              'base_manifest_sha256': hashlib.sha256((BASE/'comparison_manifest.json').read_bytes()).hexdigest(),
              'audit': audit}
    out = args.output_dir.absolute()
    config_path = out / 'run_config.json'
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError('Output settings differ; choose a new --output-dir')
    if out.exists() and not config_path.exists() and any(out.iterdir()):
        raise ValueError('Nonempty output directory lacks run_config.json; choose a new directory')
    absent = [str(Path(r['h5'])) for r in records if not Path(r['h5']).is_file()]
    if args.stage != 'evaluate':
        absent += [str(p) for m, p in checkpoints.items() if not p.is_file() and not pinned[m].is_file()]
    print(json.dumps({'counts': audit['counts'], 'checkpoints': config['checkpoints'],
                      'seeds': args.seeds, 'predictions': len(records)*len(RUN_NAMES)*len(args.seeds),
                      'missing': absent, 'output': str(out), 'limitations': audit['limitations']}, indent=2))
    if args.dry_run:
        return
    if absent:
        raise FileNotFoundError('Missing prerequisites listed above')
    write_json(config_path, config)
    write_json(out / 'training_overlap_audit.json', {**audit, 'records': records})
    write_json(out / 'matched_selection.json', {'records': records})
    if args.audit_only:
        return
    env = {**os.environ, 'PYTHON': args.python, 'EXP': '', 'EVALUATE_TASKS': 'generation_wrist',
           'EVAL_FORCE_ZERO_NOISE': '0', 'EVAL_GUIDANCE_SCALE': '1', 'EVAL_GENERATION_DIFFUSION_STEPS': '5',
           'EVAL_CFG_STRICT_TEXT_UNCOND': '1', 'EVAL_SKIP_RENDER': '1', 'RUN_BBX_CONDITION': '0',
           'VISUAL_SIDECAR_ROOT': '', 'RECONSTRUCTION_INFERENCE_MODE': 'regression',
           'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    entries = []
    for method in RUN_NAMES:
        if args.only_method and method != args.only_method:
            continue
        if args.stage != 'evaluate':
            pin_checkpoint(checkpoints[method], pinned[method])
        label = RUN_NAMES[method] + '__' + checkpoints[method].stem
        for seed in args.seeds:
            inference = out / f'inference/{method}/seed_{seed}'
            expected = {'seed': seed, 'mode': 'generation_wrist', 'force_zero_noise': False,
                        'guidance_scale': 1.0, 'cfg_strict_text_uncond': True}
            pending = []
            paths = []
            for r in records:
                path = inference / f"holoassist/val/{label}/{r['condition_id']}/.work/generation_wrist/predict_output.pt"
                paths.append(path)
                if not path.is_file() or path.stat().st_size == 0 or not metadata_matches(path.with_name('input_sample.info.json'), expected):
                    pending.append(str(r['seq_id']))
                entry = copy.deepcopy(templates[r['condition_id']])
                entry.update(method=method, prediction_path=str(path), rollout_id=f'seed_{seed}')
                entry.setdefault('options', {}).update(inference_seed=seed, ddim_steps=5, guidance_scale=1.0,
                    comparison_scope='existing_training_runs_diagnostic', conditioning_protocol='oracle_full_future_2d_wrist',
                    in_old_training_manifest=r['in_old_training_manifest'])
                entries.append(entry)
            if pending and args.stage != 'evaluate':
                roots = {str(Path(r['h5']).parent.parent) for r in records}
                if len(roots) != 1:
                    raise ValueError('Expected one staged data root')
                command = ['bash', str(ROOT / 'eval_oi2clip.sh'), '--ckpt-path', str(pinned[method]),
                           '--dataset', 'holoassist', '--data-root', roots.pop(), '--no-test', '--no-train',
                           '--val', ','.join(pending), '--out-root', str(inference), '--parallel', str(len(gpu_ids)),
                           '--gpus', ','.join(gpu_ids), '--no-first-image-background']
                execute(command, {**env, 'EVAL_INFERENCE_SEED': str(seed)}, out / f'logs/{method}_seed{seed}.log')
            for path in paths:
                if not path.is_file() or path.stat().st_size == 0 or not metadata_matches(path.with_name('input_sample.info.json'), expected):
                    raise ValueError(f'Missing/incompatible prediction: {path}')
    if args.only_method:
        return
    manifest = out / 'comparison_manifest.json'
    write_json(manifest, {'kind': 'generation_manifest_v1', 'protocol': 'full_sequence', 'entries': entries, 'audit': audit})
    if args.stage == 'infer':
        return
    command = [args.python, str(ROOT / 'hand_eval/scripts/evaluate_generation.py'), '--manifest', str(manifest),
               '--output-dir', str(out / 'metrics'), '--protocol', 'full_sequence', '--resample-frames', '120',
               '--best-of', str(len(args.seeds)), '--aggregate-hands', 'right', '--no-plots']
    execute(command, env, out / 'logs/metrics.log')
    summarize(read_json(out / 'metrics/report.json'), records, args.seeds, audit, out)
    # One preselected seed for motion diagnostics; never pick a favorable sample.
    first = out / 'first_seed_manifest.json'
    write_json(first, {'protocol': 'full_sequence', 'entries': [e for e in entries if e['rollout_id'] == f'seed_{args.seeds[0]}']})
    execute([args.python, str(ROOT / 'script/evaluate_dynamic_generation.py'), '--manifest', str(first),
             '--output-dir', str(out / 'motion_with_baselines'), '--include-wrist-baseline', '--decode-workers', '4'],
            env, out / 'logs/dynamics.log')
    print(f"Completed: {out / 'summary.md'}")


if __name__ == '__main__':
    main()
