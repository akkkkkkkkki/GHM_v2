"""Paired depth-only interventions with frozen HOT3D reconstruction/gap inputs.

This diagnoses a trained model's depth dependence, not a no-depth training baseline.
RGB, camera, hand features, masks, decoding and scoring support remain identical.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import time

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from script.eval_metrics import eval_hot3d_fixed_gap_ablation as core

VARIANTS = ('normal', 'noise_01', 'noise_05', 'shift_10pct', 'constant_depth', 'zero_xyz')
DEFAULT_CKPT = core.BASE / 'outputs/runs/0917_xperience_holoassist_full_big_no_latentact_20260917_171017/checkpoints/recovery/step00580000.ckpt'
DEFAULT_MANIFEST = core.BASE / 'outputs/hot3d_fixed_gap_ablation_20261108/evaluation_50k_global_inputs/manifest.json'


def tensor_digest(value, exclude=()):
    """Hash tensor-valued leaves, including their paths, shapes and dtypes."""
    import torch
    result = hashlib.sha256()

    def visit(item, path):
        if torch.is_tensor(item):
            t = item.detach().cpu().contiguous()
            result.update(repr((path, tuple(t.shape), str(t.dtype))).encode())
            result.update(t.numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                if key not in exclude:
                    visit(item[key], f'{path}/{key}')
        elif isinstance(item, (tuple, list)):
            for idx, child in enumerate(item):
                visit(child, f'{path}/{idx}')
    visit(value, '')
    return result.hexdigest()


def intervene(xyz, variant, seed):
    """Change depth along the original camera rays; invalid pixels stay unchanged.

    Noise is multiplicative Gaussian at native depth-map resolution. Shift is a
    horizontal cyclic permutation of depth, reprojected on the original rays.
    Constant depth is the valid-pixel median, NOT constant XYZ or removed RGB.
    """
    import torch
    core.require(variant in VARIANTS, f'Unknown intervention: {variant}')
    xyz = torch.as_tensor(xyz).float()
    core.require(xyz.ndim == 3 and xyz.shape[-1] == 3, 'Expected H,W,3 XYZ')
    core.require(bool(torch.isfinite(xyz).all()), 'Nonfinite source geometry')
    z = xyz[..., 2]
    valid = z > 1e-6
    core.require(bool(valid.any()), 'No positive depth')
    changed = xyz.clone()
    if variant == 'normal':
        return changed
    if variant == 'zero_xyz':
        return torch.zeros_like(xyz)
    new_z = z.clone()
    if variant.startswith('noise_'):
        sigma = {'noise_01': .01, 'noise_05': .05}[variant]
        rng = torch.Generator(device='cpu').manual_seed(seed)
        # Same noise field at both strengths; no effect on inference RNG.
        factor = (1 + sigma * torch.randn(z.shape, generator=rng)).clamp_min(.01)
        new_z[valid] = (z * factor)[valid]
    elif variant == 'shift_10pct':
        core.require(bool(valid.all()), 'Shift requires a dense valid depth map')
        new_z = torch.roll(z, shifts=max(1, round(z.shape[1] * .1)), dims=1)
    elif variant == 'constant_depth':
        new_z[valid] = z[valid].median()
    changed[valid] = xyz[valid] * (new_z[valid] / z[valid]).unsqueeze(-1)
    core.require(bool(torch.isfinite(changed).all()), 'Nonfinite intervention')
    return changed


def infer(model, sample, observed, scene_cache=None):
    import torch
    from demo.common import prepare_demo_sample
    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
    batch = prepare_demo_sample(sample, text='', mode='reconstruction')
    if scene_cache is not None:
        batch['_scene_tokens_unmasked'] = scene_cache
    with torch.inference_mode():
        model.prepare_batch(batch, mode=None)
        scene_cache = batch['_scene_tokens_unmasked']
        batch = model.create_condition_mask(batch, cond_mask_cfg=model.model_cfg.get('condition_mask', {}), mode=None, train=False)
        cm = batch['condition_mask']
        core.require(torch.equal(cm['has_f_imgseq_input_mask'][0], observed), 'Hand-feature support changed')
        core.require(not bool(cm['has_cliffcam_input_mask'][0][~observed].any()), 'Hidden bbox leaked')
        core.require(not bool(cm['has_wrist_input_mask'].any()), 'Wrist input leaked')
        for key in ('mano0_input_mask', 'mano0_valid'):
            core.require(batch.get(key) is None or not bool(batch[key].any()), 'MANO0 input leaked')
        core.require(bool(batch['has_scene_sample'].all()), 'Scene disabled: depth intervention would be ineffective')
        audit = {
            'non_depth_inputs_sha256': tensor_digest(batch, ('xyzmap', 'scene_xyzmap', 'scene_tokens', '_scene_tokens_unmasked')),
            'scene_tokens_sha256': tensor_digest(batch['scene_tokens']),
            'xyz_sha256': tensor_digest(sample['xyzmap']),
            'rgb_sha256': tensor_digest(sample['first_img']),
            'scene_enabled': bool(batch['has_scene_sample'].all()),
        }
        output = model.pipeline.diffusion.forward_regression_test(batch)
        decoded = model.endecoder.decode(output['pred_x_start'])
        translation = core.c0_translation_to_camera(decoded['transl_c0'][0], batch['T_w2c_raw'][0]).unsqueeze(0)
        geom = model.endecoder.mano_forward(hand_pose=decoded['hand_pose'], betas=decoded['betas'], global_orient=decoded['global_orient_c'], transl=translation)
        joints = canonicalize_mano21_joints(geom['joints'][0].float(), geom['verts'][0].float()).cpu()
    return joints, scene_cache, audit


def summarize(output, protocol):
    import numpy as np
    reports = [core.read(output / 'per_seq' / f"seq_{r['seq']}.json") for r in protocol['sequences']]
    core.require(all(r['protocol_sha256'] == core.digest(protocol) for r in reports), 'Stale per-sequence scores')
    rows = [row for report in reports for row in report['scores']]
    summary = []
    for task, scope in [('reconstruction', 'all'), ('infill', 'missing'), ('infill', 'visible')]:
        baseline = [r for r in rows if r['task'] == task and r['scope'] == scope and r['variant'] == 'normal']
        base_score = core.aggregate([r['metrics'] for r in baseline])
        for variant in VARIANTS:
            selected = [r for r in rows if r['task'] == task and r['scope'] == scope and r['variant'] == variant]
            core.require([(r['seq'], r['case']) for r in selected] == [(r['seq'], r['case']) for r in baseline], 'Unpaired scores')
            metrics = core.aggregate([r['metrics'] for r in selected])
            # Cluster paired differences by clip; repeated hands are not independent clips.
            per_clip = []
            for seq in dict.fromkeys(r['seq'] for r in selected):
                a = core.aggregate([r['metrics'] for r in selected if r['seq'] == seq])
                b = core.aggregate([r['metrics'] for r in baseline if r['seq'] == seq])
                per_clip.append(a['mpjpe_abs_mm'] - b['mpjpe_abs_mm'])
            rng = np.random.default_rng(protocol['seed'])
            bootstrap = np.array(per_clip)[rng.integers(0, len(per_clip), (2000, len(per_clip)))].mean(1)
            summary.append(dict(task=task, scope=scope, variant=variant, **metrics,
                delta_mpjpe_mm=metrics['mpjpe_abs_mm']-base_score['mpjpe_abs_mm'],
                delta_pa_mm=metrics['pa_mpjpe_mm']-base_score['pa_mpjpe_mm'],
                paired_clip_mean_delta_mm=float(np.mean(per_clip)),
                paired_clip_delta_ci95_low_mm=float(np.quantile(bootstrap, .025)),
                paired_clip_delta_ci95_high_mm=float(np.quantile(bootstrap, .975)),
                clips_worse=sum(d > 1e-6 for d in per_clip), clips=len(per_clip)))
    report = dict(complete=True, protocol_sha256=core.digest(protocol), summary=summary,
        limitations=['Inference sensitivity only; no independently trained no-depth baseline.',
          'Small fixed pilot; bootstrap is across test clips, not training seeds.',
          'Native C0 translation decoding for both reconstruction and gaps; not main-table crop-camera MPJPE.',
          'Source depth is the existing aligned offline depth, not a claim of raw monocular or sensor depth.',
          'Constant/zero/shift inputs may be out of distribution. RGB remains present in all variants.'],
        integrity=dict(all_non_depth_inputs_matched=True, all_predictions_finite=True,
          predictions=sum(r['prediction_count'] for r in reports), clips=len(reports)))
    core.atomic_json(output/'report.json', report)
    with (output/'summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    lines = ['Depth sensitivity pilot — inference only', f"Checkpoint: {protocol['checkpoint']['path']}",
        f"Clips: {[r['seq'] for r in protocol['sequences']]}; gap={protocol['gap']} frames; CPU FP32", '',
        'task/scope variant MPJPE_mm PA_mm delta_MPJPE_mm clips_worse']
    for r in summary:
        lines.append(f"{r['task']}/{r['scope']} {r['variant']} {r['mpjpe_abs_mm']:.4f} {r['pa_mpjpe_mm']:.4f} {r['delta_mpjpe_mm']:+.4f} {r['clips_worse']}/{r['clips']}")
    lines.extend(['', *report['limitations']])
    (output/'report.txt').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, task, scope in zip(axes, ('reconstruction', 'infill'), ('all', 'missing')):
        subset = [r for r in summary if r['task'] == task and r['scope'] == scope]
        ax.bar(range(len(subset)), [r['mpjpe_abs_mm'] for r in subset], color=['#24557a']+['#73a6bc']*5)
        ax.set_xticks(range(len(subset)), [r['variant'] for r in subset], rotation=35, ha='right')
        ax.set_title(f'{task.capitalize()} ({scope} frames)')
        ax.set_ylabel('Absolute MPJPE (mm, lower is better)')
    fig.suptitle('Frozen 580K checkpoint: depth-only interventions, RGB held fixed')
    fig.savefig(output/'comparison.png', dpi=170)
    plt.close(fig)
    print('\n'.join(lines), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CKPT)
    p.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    p.add_argument('--output', type=Path, default=core.BASE/'outputs/depth_sensitivity_20261111')
    p.add_argument('--num-clips', type=int, default=8)
    p.add_argument('--gap', type=int, choices=core.LENGTHS, default=30)
    p.add_argument('--seed', type=int, default=20261111)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--summarize-only', action='store_true')
    args = p.parse_args()
    # Respect the repository's CPU-only evaluation convention.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    from demo.common import compose_config, instantiate_model
    from dataset.hand_dataset import load_data
    from script.eval_metrics.shared_detector_protocol import load_overlay
    from script.eval_metrics.h5_sample import load_eval_sample
    from script.eval_metrics.rescore_hot3d333_official_v7 import load_or_decode_official_gt
    from script.eval_metrics.replay_hot3d_legacy_infill import check_checkpoint_keys
    from script.eval_metrics.inference_cache import inference_code_fingerprint
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    manifest = core.read(args.manifest)
    core.validate_manifest(manifest)
    rows = [r for r in manifest['sequences'] if r['families']]
    rows.sort(key=lambda r: hashlib.sha256(f"depth:{args.seed}:{r['seq']}".encode()).hexdigest())
    core.require(1 <= args.num_clips <= len(rows), 'Invalid clip count')
    rows = rows[:args.num_clips]
    config_args = argparse.Namespace(ckpt_path=args.checkpoint, exp=None, text_local_files_only=True,
        scene_local_repo_path=str(core.ROOT/'checkpoint/dinov2'),
        scene_local_checkpoint_path=str(core.ROOT/'checkpoint/dinov2_vitl14_pretrain.pth'),
        text_local_pretrained_path=str(core.ROOT/'checkpoint/models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0'),
        text_cache_dir=str(core.ROOT/'checkpoint'))
    cfg = compose_config(config_args)
    for key in ('online_imgseq', 'online_da3', 'full_image_condition'):
        core.require(not (cfg.model.model_cfg.get(key) or {}).get('enabled', False), f'Unexpected online path: {key}')
    core.require(cfg.model.model_cfg.reconstruction_inference_mode == 'regression', 'Expected regression protocol')
    protocol = dict(schema='depth_sensitivity_v1', checkpoint=core.identity(args.checkpoint),
        resolved_config=core.identity(config_args.resolved_config_path),
        config_sha256=hashlib.sha256(Path(config_args.resolved_config_path).read_bytes()).hexdigest(),
        manifest=core.identity(args.manifest), manifest_sha256=manifest['sha256'],
        seed=args.seed, gap=args.gap, threads=args.threads, variants=VARIANTS,
        device='cpu', dtype='float32', selection='SHA256 depth:seed:seq ordering, no prediction-based selection',
        depth_interventions='native XYZ map; depth perturbed along original rays; RGB untouched; zero_xyz retains RGB',
        code=inference_code_fingerprint('script/eval_metrics/eval_depth_sensitivity.py', extra_relative_paths=(
            'script/eval_metrics/eval_hot3d_fixed_gap_ablation.py', 'script/eval_metrics/model_metrics.py',
            'script/eval_metrics/cam_metrics.py', 'script/eval_metrics/rescore_hot3d333_official_v7.py',
            'dataset/hand_dataset.py', 'script/eval_metrics/h5_sample.py', 'script/eval_metrics/shared_detector_protocol.py')),
        sequences=rows)
    # JSON-normalize tuples so a resumed process compares identical structures.
    protocol = json.loads(json.dumps(protocol))
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output/'protocol.json'
    if target.exists():
        core.require(core.read(target) == protocol, 'Protocol/code changed; use a new output directory')
    else:
        core.atomic_json(target, protocol)
    print('[preflight]', {'checkpoint': str(args.checkpoint), 'clips': [r['seq'] for r in rows], 'gap': args.gap,
        'predictions': len(VARIANTS)*sum(1+len(r['families']) for r in rows), 'device': 'cpu'}, flush=True)
    if args.dry_run:
        return
    if args.summarize_only:
        summarize(args.output, protocol)
        return
    model, incompatible = instantiate_model(cfg, args.checkpoint, torch.device('cpu'))
    check_checkpoint_keys(model, incompatible)
    core.atomic_json(args.output/'runtime.json', dict(torch=torch.__version__, checkpoint_load=incompatible,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    for row in rows:
        seq = row['seq']
        report_path = args.output/'per_seq'/f'seq_{seq}.json'
        if report_path.exists():
            prior = core.read(report_path)
            core.require(prior['protocol_sha256'] == core.digest(protocol), 'Stale result')
            core.require(core.identity(prior['prediction_file']['path']) == prior['prediction_file'], 'Prediction changed')
            continue
        started = time.monotonic()
        raw = load_data(Path(row['source_h5']))
        core.require('scene_xyzmap' not in raw, 'Unexpected alternate scene path')
        xyz = torch.as_tensor(raw['xyzmap']).clone()
        bbox, _ = load_overlay(Path(row['bbox_overlay']))
        features = core.load_pt(Path(row['frontend']))['f_imgseq']
        observed = torch.tensor(row['observed'], dtype=torch.bool)
        eligible = torch.tensor(row['eligible'], dtype=torch.bool)
        gt, _ = load_or_decode_official_gt(load_eval_sample(Path(row['gt_h5'])), Path(row['gt_h5']),
            args.output/f'official_gt_geometry/seq_{seq}.pt', torch.device('cpu'), core.ROOT/'assets/mano_v1_2')
        trials = [('clean', torch.zeros_like(observed), {'all': eligible}, 'reconstruction')]
        for family in row['families']:
            segment = next(s for s in family['segments'] if s['gap'] == args.gap)
            missing, scopes = core.protocol_masks(eligible, family, segment)
            trials.append((f"h{family['hand']}_gap{args.gap}", missing, scopes, 'infill'))
        predictions, audits, scores, baseline_audits = {}, {}, [], {}
        rgb_forward = model.scene_encoder.rgb_encoder.forward_features
        rgb_cache = {}

        def cached_rgb(rgb):
            key = tensor_digest(rgb)
            if rgb_cache:
                core.require(key in rgb_cache, 'RGB changed across depth variants')
            else:
                rgb_cache[key] = rgb_forward(rgb)
            return rgb_cache[key]

        model.scene_encoder.rgb_encoder.forward_features = cached_rgb
        try:
            for variant in VARIANTS:
                changed_raw = dict(raw, xyzmap=intervene(xyz, variant, args.seed+int(seq)))
                cache = None
                predictions[variant], audits[variant] = {}, {}
                for case, missing, scopes, task in trials:
                    sample = core.controlled_sample(changed_raw, bbox, features, observed, missing)
                    torch.manual_seed(args.seed)
                    pred, cache, audit = infer(model, sample, observed & ~missing, cache)
                    if variant == 'normal':
                        baseline_audits[case] = audit
                        if seq == rows[0]['seq'] and case == 'clean':
                            # Verify the custom cached runner against the established evaluator.
                            replay = core.infer_joints(model, core.controlled_sample(raw, bbox, features, observed, missing), observed, torch.device('cpu'))
                            error = float((pred-replay).abs().max())
                            core.require(error <= 1e-6, f'Baseline replay mismatch: {error}')
                            core.atomic_json(args.output/'baseline_replay.json', dict(max_abs_joint_error_m=error, passed=True))
                    else:
                        for key in ('non_depth_inputs_sha256', 'rgb_sha256', 'scene_enabled'):
                            core.require(audit[key] == baseline_audits[case][key], f'Non-depth input changed: {key}')
                        core.require(audit['scene_tokens_sha256'] != baseline_audits[case]['scene_tokens_sha256'], 'Depth failed to change scene tokens')
                    predictions[variant][case] = pred
                    audits[variant][case] = audit
                    for scope, mask in scopes.items():
                        scores.append(dict(seq=seq, variant=variant, case=case, task=task, scope=scope,
                            metrics=core.score(pred, gt, mask)))
                print(f'[progress] seq={seq} variant={variant} elapsed={time.monotonic()-started:.1f}s', flush=True)
        finally:
            model.scene_encoder.rgb_encoder.forward_features = rgb_forward
        core.require(torch.equal(raw['xyzmap'], xyz), 'Source depth mutated')
        pred_path = args.output/'predictions'/f'seq_{seq}.pt'
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = pred_path.with_suffix('.tmp.pt')
        torch.save(dict(protocol_sha256=core.digest(protocol), joints_cam=predictions), temporary)
        temporary.replace(pred_path)
        core.atomic_json(report_path, dict(protocol_sha256=core.digest(protocol), scores=scores, audits=audits,
            prediction_file=core.identity(pred_path), prediction_count=len(VARIANTS)*len(trials), elapsed_seconds=time.monotonic()-started))
    summarize(args.output, protocol)


if __name__ == '__main__':
    main()
