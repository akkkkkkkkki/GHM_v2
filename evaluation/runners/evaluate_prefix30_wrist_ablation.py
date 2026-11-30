"""Rescore saved full-action rollouts on the first 30 native HoloAssist steps.

This is a prefix diagnostic, NOT new horizon-limited inference. Wrist-conditioned
Ours saw the full-action future 2D wrist. Use seed 0, never best-of selection.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'eval_out_generation_metrics/0917_step350k_latentact_tasks_test_expanded_wrist_cfg1_ddim5_fullseq'
sys.path.insert(0, str(ROOT))
from hand_eval.generation.adapters import ManifestEntry, ManoDecoder, load_entry
from hand_eval.generation.metrics import (
    _latentact_30step_view, closest_object_orientation_metrics, pose_metrics, trajectory_metrics,
)
from script.evaluate_dynamic_generation import static_first_frame
from script.wrist_following_baseline import frozen_pose_wrist_baseline

DECODER = None
KEYS = ['mpjpe_mm', 'pa_mpjpe_global_mm', 'mpjpe_ra_mm', 'pa_mpjpe_frame_mm',
        'trajectory_dtw_mm', 'trajectory_relative_dtw_mm', 'object_min_distance_error_mm',
        'closest_global_orient_mean_deg', 'pred_excursion_mm', 'gt_excursion_mm']


def read(path):
    return json.loads(Path(path).read_text())


def paired_entries(base, sources):
    """Keep the exact original action set; disallow unpaired or mixed-checkpoint ablations."""
    entries = copy.deepcopy(base['entries'])
    original = defaultdict(dict)
    for e in entries:
        if e['condition_id'] in original[e['adapter']]:
            raise ValueError('Base must contain exactly one rollout per method/action')
        original[e['adapter']][e['condition_id']] = e
        e['rollout_id'] = 'seed_0'
    ids = set(original['genhand_pt'])
    if not ids or ids != set(original['latentact_chunk_npy']):
        raise ValueError('Unmatched base conditions')
    for step, source in sources:
        for old_method, suffix in [('ours_wrist_cfg1_ddim5', 'wrist'), ('ours_no_wrist_cfg1_ddim5', 'no_wrist')]:
            selected = [copy.deepcopy(e) for e in source['entries']
                        if e['method'] == old_method and e['rollout_id'] == 'seed_0']
            if len(selected) != len(ids) or {e['condition_id'] for e in selected} != ids:
                raise ValueError(f'Step {step}/{suffix}: missing or duplicate seed-0 actions')
            for e in selected:
                cid = e['condition_id']
                if Path(e['gt_h5']).resolve() != Path(original['genhand_pt'][cid]['gt_h5']).resolve():
                    raise ValueError(f'GT mismatch: {step}/{cid}')
                if f'step{step:08d}' not in str(e['prediction_path']):
                    raise ValueError(f'Checkpoint label mismatch: {e["prediction_path"]}')
                e['method'] = f'ours_step{step:08d}_{suffix}_cfg1_ddim5'
                entries.append(e)
    for e in entries:
        e.setdefault('options', {})['evaluation_scope'] = 'first_30_native_steps_of_full_action_prediction'
    return entries


def init_worker(assets):
    global DECODER
    import torch
    torch.set_num_threads(1)
    DECODER = ManoDecoder(assets, device='cpu')


def evaluate_job(job):
    cid, raw_entries, source_split = job
    entries = [ManifestEntry.from_mapping(e) for e in raw_entries]
    first, gt = load_entry(entries[0], DECODER)
    predictions = {first.method: first}
    for e in entries[1:]:
        pred, _ = load_entry(e, DECODER, ground_truth_override=gt)
        predictions[pred.method] = pred
    static = static_first_frame(gt)
    wrist = frozen_pose_wrist_baseline(gt, entries[0].gt_h5)
    predictions.update({static.method: static, wrist.method: wrist})
    rows = []
    for method, prediction in predictions.items():
        p, g, times, native_fps = _latentact_30step_view(prediction, gt, window_steps=30)
        if not (p.hand_valid[:, 1].all() and g.hand_valid[:, 1].all()):
            raise ValueError(f'{cid}/{method}: invalid right-hand prefix')
        if method == 'latentact_chunk_concat':
            np.testing.assert_allclose(p.joints_m[:, 1], prediction.joints_m[:30, 1], atol=1e-7)
        traj = trajectory_metrics(p, g, target_frames=30, hand_indices=(1,))['aggregate']
        pose = pose_metrics(p, g, hand_indices=(1,))['aggregate']
        go = closest_object_orientation_metrics(p, g, closest_frames=20,
                                               target_frames=30, hand_indices=(1,))
        p_exc = np.linalg.norm(p.wrist_m[:, 1]-p.wrist_m[:1, 1], axis=-1).max()*1000
        g_exc = np.linalg.norm(g.wrist_m[:, 1]-g.wrist_m[:1, 1], axis=-1).max()*1000
        row = dict(condition_id=cid, method=method, source_split=source_split,
                   source_video_group=raw_entries[0]['options']['source_video_group'],
                   native_fps=native_fps, end_time_s=float(times[-1]), evaluated_frames=len(times),
                   **{k: pose[k] for k in KEYS[:4]},
                   **{k: traj[k] for k in KEYS[4:7]},
                   closest_global_orient_mean_deg=go['aggregate']['mean_deg'],
                   pred_excursion_mm=float(p_exc), gt_excursion_mm=float(g_exc))
        if not all(row[k] is not None and np.isfinite(row[k]) for k in KEYS):
            raise ValueError(f'{cid}/{method}: missing metric; refusing silent subset changes')
        rows.append(row)
    return rows


def paired_bootstrap(rows, a, b, key):
    aa = {r['condition_id']: r for r in rows if r['method'] == a}
    bb = {r['condition_id']: r for r in rows if r['method'] == b}
    if not aa or set(aa) != set(bb):
        raise ValueError('Unmatched paired comparison')
    groups = defaultdict(list)
    diffs = []
    for cid, r in aa.items():
        diff = r[key]-bb[cid][key]
        diffs.append(diff)
        groups[r['source_video_group']].append(diff)
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    idx = np.random.default_rng(0).integers(0, len(groups), size=(10000, len(groups)))
    means = sums[idx].sum(1)/counts[idx].sum(1)
    return dict(method_a=a, method_b=b, metric=key, n=len(diffs), source_videos=len(groups),
                mean_a_minus_b=float(np.mean(diffs)), a_wins=int(sum(d < -1e-6 for d in diffs)),
                ci95=np.quantile(means, [.025, .975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-dir', type=Path, default=BASE)
    parser.add_argument('--steps', nargs='+', type=int, default=[380000, 470000])
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--conditions', nargs='+', help='Smoke-test only; output is marked as a subset')
    args = parser.parse_args()
    if args.workers < 1 or len(args.steps) != len(set(args.steps)):
        raise ValueError('Invalid worker count or duplicate checkpoints')
    base = read(args.base_dir/'comparison_manifest.json')
    sources, configs = [], {}
    for step in args.steps:
        folder = args.base_dir/f'diversity_step{step:08d}_k5_wrist_and_no_wrist'
        config = read(folder/'run_config.json')
        if config['cfg'] != 1 or config['ddim'] != 5 or 0 not in config['seeds']:
            raise ValueError('Expect CFG=1, DDIM=5, seed 0')
        if Path(config['checkpoint']).stem != f'step{step:08d}':
            raise ValueError('Run config checkpoint mismatch')
        if config['base_manifest_sha256'] != hashlib.sha256((args.base_dir/'comparison_manifest.json').read_bytes()).hexdigest():
            raise ValueError('Ablation used a different base manifest')
        sources.append((step, read(folder/'comparison_manifest.json')))
        configs[str(step)] = config
    raw_entries = paired_entries(base, sources)
    groups = defaultdict(list)
    for e in raw_entries:
        if args.conditions is None or e['condition_id'] in args.conditions:
            groups[e['condition_id']].append(e)
    if not groups or (args.conditions and set(groups) != set(args.conditions)):
        raise ValueError('Empty or unknown conditions')
    # Validate all inputs before expensive decoding, including mode/seed sidecars.
    for group in groups.values():
        for e in group:
            ManifestEntry.from_mapping(e)
            if e['adapter'] == 'genhand_pt':
                meta = read(Path(e['prediction_path']).with_name('input_sample.info.json'))
                mode = 'generation' if 'no_wrist' in e['method'] else 'generation_wrist'
                if meta['mode'] != mode or meta['seed'] != 0 or meta['guidance_scale'] != 1 or meta['force_zero_noise']:
                    raise ValueError(f'Inference metadata mismatch: {e["prediction_path"]}')
                if Path(meta['sample_path']).resolve() != Path(e['gt_h5']).resolve():
                    raise ValueError('Prediction and evaluation use different source H5')
            elif e['adapter'] == 'latentact_chunk_npy':
                meta = read(e['options']['metadata_path'])
                if meta['stochastic'] or meta['contact_source_mode'] != 'released' or meta['window_starts'][0] != 0:
                    raise ValueError('LatentAct must be deterministic, released contact, action-start')
    selection = read(ROOT.parent/'gen_hand_eval_data/holoassist_latentact_tasks_test_expanded_v1/tasks_test_official_cam_filter.json')
    metadata = {r['condition_id']: r for r in selection['records']}
    jobs = [(cid, g, metadata[cid]['genhand_source_split']) for cid, g in sorted(groups.items())]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(str(ROOT/'assets/mano_v1_2'),)) as pool:
        for index, batch in enumerate(pool.map(evaluate_job, jobs), 1):
            rows.extend(batch)
            if index % 10 == 0 or index == len(jobs): print(f'Evaluated {index}/{len(jobs)} actions', flush=True)
    methods = list(dict.fromkeys(r['method'] for r in rows))
    summary, comparisons = [], []
    for subset in ['all', 'ours_val']:
        selected = [r for r in rows if subset == 'all' or r['source_split'] == 'val']
        if not selected: continue
        for method in methods:
            records = [r for r in selected if r['method'] == method]
            summary.append(dict(subset=subset, method=method, n=len(records),
                                **{k: float(np.mean([r[k] for r in records])) for k in KEYS}))
        for step in args.steps:
            a = f'ours_step{step:08d}_wrist_cfg1_ddim5'
            b = f'ours_step{step:08d}_no_wrist_cfg1_ddim5'
            for key in KEYS[:7]:
                comparisons.append(dict(subset=subset, **paired_bootstrap(selected, a, b, key)))
    output = args.output_dir or args.base_dir/'prefix30_wrist_ablation_seed0'
    if args.conditions and args.output_dir is None:
        raise ValueError('Smoke subset requires an explicit output directory')
    output.mkdir(parents=True, exist_ok=True)
    with (output/'per_condition.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    protocol = dict(scope='prefix diagnostic of full-action predictions; no new inference',
                    condition_count=len(groups), seed=0, cfg=1, ddim=5,
                    time_alignment='t[k]=k/source_video_fps, k=0..29; interpolate Ours/H5 on physical time, no whole-action progress rescaling',
                    coordinate_frame='C0; MPJPE here is not official camera-frame mpjpe',
                    pa='one similarity transform over the 30x21 trajectory',
                    wrist_caveat='Ours wrist-conditioned rollouts observed the entire future wrist, including beyond the scored prefix',
                    no_wrist='generation mode, same checkpoint/seed/CFG/DDIM as wrist branch',
                    latentact='original deterministic seed-0 release-contact first chunk, not stochastic diversity samples',
                    baselines='oracle initial GT pose; wrist-following also sees input 2D wrist and cameras',
                    go='20-sample own-closest windows within the first 30 native steps',
                    uncertainty='paired source-video bootstrap 10000 replicates; difference wrist minus no-wrist',
                    checkpoint350='wrist-only historical reference, no paired 350k ablation',
                    smoke_subset=args.conditions)
    report = dict(protocol=protocol, source_configs=configs, summary=summary, paired_comparisons=comparisons)
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    (output/'comparison_manifest.json').write_text(json.dumps(dict(protocol=protocol, entries=[e for group in groups.values() for e in group]), indent=2)+'\n')
    lines = ['# First-30-native-step wrist ablation (full-action prefix diagnostic)', '',
             'Same 59-action base set unless explicitly marked as a smoke subset. Seed 0, CFG=1, DDIM=5; no best-of.',
             'Ours was generated for the complete action; wrist branches saw future wrist beyond this scored prefix.',
             'This is not horizon-limited inference and not a reproduction of the official dense-window test benchmark.',
             'LatentAct uses the existing deterministic first chunk. 350k is wrist-only reference; paired checkpoints are listed separately.',
             'All position errors are mm, GO is degrees. Lower error is better; excursion is descriptive, not an accuracy score.', '']
    for subset in ['all', 'ours_val']:
        lines += [f'## {subset}', '',
                  '| Method | N | C0 MPJPE | Global PA | RA-MPJPE | Frame PA | DTW | Relative DTW | Min-distance error | GO | Pred excursion | GT excursion |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in summary:
            if r['subset'] == subset:
                lines.append(f"| {r['method']} | {r['n']} | " + ' | '.join(f'{r[k]:.3f}' for k in KEYS) + ' |')
        lines += ['', '| Wrist method | Metric | N | Wrist wins | Wrist minus no-wrist | 95% CI |',
                  '| --- | --- | ---: | ---: | ---: | --- |']
        for c in comparisons:
            if c['subset'] == subset:
                lines.append(f"| {c['method_a']} | {c['metric']} | {c['n']} | {c['a_wins']} | {c['mean_a_minus_b']:.3f} | [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}] |")
        lines.append('')
    (output/'summary.md').write_text('\n'.join(lines)+'\n')
    print(output/'summary.md')


if __name__ == '__main__':
    main()
