"""Full-data Full/T6 comparison using the existing frozen HOT3D gap protocol."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from script.eval_metrics import eval_hot3d_fixed_gap_ablation as core
from script.eval_metrics.run_consistency_infill_common70 import checkpoint_step, config_differences

OUTPUT = core.BASE / 'outputs/full_data_fixed_gap_ablation_20261109'
SELECTION = OUTPUT / 'selection.json'
MANIFEST = core.BASE / 'outputs/hot3d_fixed_gap_ablation_20261108/evaluation_50k_global_inputs/manifest.json'
ARMS = ('full', 'no_span')
LABELS = {'full': 'Full seed43, span mask', 'no_span': 'T6 seed42, no span mask'}


def model_specs(selection, step):
    import yaml
    specs, configs = {}, {}
    for arm in ARMS:
        selected = selection['models'][arm]
        run = Path(selected['run'])
        checkpoint = run / f'checkpoints/step{step:08d}.ckpt'
        config = run / 'resolved_config.yaml'
        core.require(checkpoint_step(checkpoint) == step, f'Wrong checkpoint step: {checkpoint}')
        cfg = yaml.safe_load(config.read_text())
        configs[arm] = cfg
        model = cfg['model']['model_cfg']
        core.require(model['train_modes'] == ['regression', 'diffusion'], 'Both arms must use dual training')
        span = model['condition_mask']['f_imgseq_span_mask']
        expected = 0.75 if arm == 'full' else 0.0
        core.require(all(span[mode]['drop_prob'] == expected for mode in model['train_modes']), 'Wrong span arm')
        for condition in ('mano0', 'kp2d', 'wrist'):
            core.require(model[f'disable_{condition}_in_reconstruction'], f'{condition} policy drift')
        for key in ('online_imgseq', 'online_da3', 'full_image_condition'):
            core.require(not (model.get(key) or {}).get('enabled', False), f'{key} bypasses fixed protocol')
        batch = {'per_gpu': cfg['train']['batch_size'], 'gpus': cfg['runtime']['devices'],
                 'accumulation': cfg['train']['accumulate_grad_batches']}
        core.require(batch == {'per_gpu': 32, 'gpus': 4, 'accumulation': 1}, 'Training batch layout differs')
        specs[arm] = {'arm': arm, 'step': step, 'checkpoint': core.identity(checkpoint),
                      'config': core.identity(config), 'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
                      'original_run': selected['original_run'], 'training_seed': selected['training_seed'],
                      'training_batch': batch, 'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    raw_changes = config_differences(configs['full'], configs['no_span'])
    normalized = copy.deepcopy(configs)
    # These fields were later made explicit as false in the frozen rebuttal config.
    for cfg in normalized.values():
        cfg['model']['model_cfg'].setdefault('camera_condition_fp32', False)
        cfg['model']['pipeline']['args'].setdefault('geometry_loss_fp32', False)
        cfg['model']['pipeline']['model_cfg']['denoiser'].setdefault('motion_camera_prope', False)
    allowed = {'logging.recovery_checkpoint_save_top_k', 'paths.output_dir', 'train.max_steps', 'train.num_epochs',
               'model.model_cfg.condition_mask.f_imgseq_span_mask.regression.drop_prob',
               'model.model_cfg.condition_mask.f_imgseq_span_mask.diffusion.drop_prob'}
    unexpected = [r['path'] for r in config_differences(normalized['full'], normalized['no_span'])
                  if r['path'] not in allowed]
    core.require(not unexpected, f'Unexpected training-config differences: {unexpected}')
    return specs, raw_changes


def summarize(args, manifest, specs):
    root = args.output_root / f'step{args.step:08d}'
    paths = {arm: root / arm / 'metrics.json' for arm in ARMS}
    if not all(p.is_file() for p in paths.values()):
        print('[summary] waiting for the paired arm', flush=True)
        return
    reports = {arm: core.read(p) for arm, p in paths.items()}
    for arm, report in reports.items():
        core.require(report['complete'], 'Incomplete arm')
        core.require(report['provenance']['manifest_sha256'] == manifest['sha256'], 'Different gap protocol')
        core.require(report['provenance']['model'] == specs[arm], 'Different model provenance')
    core.require(len({r['provenance']['code']['digest'] for r in reports.values()}) == 1,
                 'Different inference code between arms')
    contrasts = {}
    for gap in core.LENGTHS:
        contrasts[str(gap)] = {}
        for scope in ('missing', 'visible', 'all'):
            full = reports['full']['summary'][str(gap)][scope]
            no_span = reports['no_span']['summary'][str(gap)][scope]
            core.require(full['masked']['cases'] == no_span['masked']['cases'] == manifest['families_per_gap_length'],
                         'Different case counts')
            core.require(full['masked']['hand_frames'] == no_span['masked']['hand_frames'], 'Different scoring frames')
            contrasts[str(gap)][scope] = {
                mode: {metric: full[mode][metric] - no_span[mode][metric] for metric in core.METRICS}
                for mode in ('masked', 'clean', 'masked_minus_clean')}
    note = ('Both arms use full data, dual training, 4 GPUs x batch32 and identical regression inference. '
            'Training seed differs (Full43 vs T6 seed42); this is not a seed-controlled causal estimate. '
            'Report separately from crop-camera main-table MPJPE.')
    core.atomic_json(root / 'comparison.json', {'step': args.step, 'manifest_sha256': manifest['sha256'],
                     'arms': reports, 'full_minus_no_span_negative_is_better': contrasts, 'limitations': note})
    lines = [f'# Full-data fixed gaps, matched {args.step} steps', '', note, '',
             'Official-v7 GT; frozen 15/30/60-frame gaps; native C0 translation decoder for clean and masked.', '',
             '| Gap | Arm | Missing MPJPE | Missing PA | Clean on same frames | Missing increase | Visible MPJPE |',
             '|---:|---|---:|---:|---:|---:|---:|']
    for gap in core.LENGTHS:
        for arm in ARMS:
            summary = reports[arm]['summary'][str(gap)]
            m, v = summary['missing'], summary['visible']
            lines.append(f"| {gap} | {LABELS[arm]} | {m['masked']['mpjpe_abs_mm']:.3f} | "
                         f"{m['masked']['pa_mpjpe_mm']:.3f} | {m['clean']['mpjpe_abs_mm']:.3f} | "
                         f"{m['masked_minus_clean']['mpjpe_abs_mm']:+.3f} | {v['masked']['mpjpe_abs_mm']:.3f} |")
    (root / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[complete] {root / "comparison.md"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, default=SELECTION)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--output-root', type=Path, default=OUTPUT / 'evaluation')
    parser.add_argument('--steps', type=int, nargs='+', default=[150000, 180000])
    parser.add_argument('--arms', choices=ARMS, nargs='+', default=list(ARMS))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    selection = core.read(args.selection)
    manifest = core.read(args.manifest)
    core.validate_manifest(manifest)
    core.require(manifest['eligible_clips'] == 63 and manifest['families_per_gap_length'] == 105,
                 'Frozen evaluation population drift')
    args.seed = manifest['seed']
    dest = args.output_root / 'manifest.json'
    if dest.exists():
        core.require(core.read(dest) == manifest, 'Output uses another manifest')
    else:
        core.atomic_json(dest, manifest)
    for step in args.steps:
        core.require(step in selection['steps'], 'Checkpoint step was not pinned')
        args.step = step
        specs, changes = model_specs(selection, step)
        core.atomic_json(args.output_root / f'step{step:08d}/preflight.json',
                         {'manifest_sha256': manifest['sha256'], 'models': specs, 'training_config_differences': changes})
        print(f'[preflight] step={step}; arms={args.arms}; clips=63; cases/length=105; seed={args.seed}', flush=True)
        if args.dry_run:
            continue
        if not args.summarize_only:
            for arm in args.arms:
                core.evaluate_arm(args, arm, manifest, specs[arm])
        summarize(args, manifest, specs)


if __name__ == '__main__':
    main()
