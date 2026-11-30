"""Validate a depth pilot and cluster uncertainty by source recording."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from script.eval_metrics import eval_hot3d_fixed_gap_ablation as core
from script.eval_metrics.eval_depth_sensitivity import VARIANTS
from script.eval_metrics.run_consistency_infill_common70 import checkpoint_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=core.BASE/'outputs/depth_sensitivity_20261111')
    args = parser.parse_args()
    import h5py
    import numpy as np
    import torch
    output = args.output
    protocol = core.read(output/'protocol.json')
    original = core.read(output/'report.json')
    core.require(original['complete'], 'Incomplete inference')
    core.require(core.identity(protocol['checkpoint']['path']) == protocol['checkpoint'], 'Checkpoint changed')
    for source in protocol['code']['files']:
        core.require(hashlib.sha256((core.ROOT/source['path']).read_bytes()).hexdigest() == source['sha256'], 'Inference source changed')
    seq_to_video, scores, count = {}, [], 0
    for row in protocol['sequences']:
        seq = row['seq']
        result = core.read(output/'per_seq'/f'seq_{seq}.json')
        core.require(result['protocol_sha256'] == core.digest(protocol), 'Stale scores')
        core.require(core.identity(result['prediction_file']['path']) == result['prediction_file'], 'Predictions changed')
        predictions = core.load_pt(result['prediction_file']['path'])
        core.require(predictions['protocol_sha256'] == core.digest(protocol), 'Stale predictions')
        for variant in VARIANTS:
            for case, joints in predictions['joints_cam'][variant].items():
                core.require(bool(torch.isfinite(joints).all()), 'Nonfinite prediction')
                core.require(tuple(joints.shape) == (row['length'], 2, 21, 3), 'Wrong joint shape')
                a, b = result['audits'][variant][case], result['audits']['normal'][case]
                for key in ('non_depth_inputs_sha256', 'rgb_sha256', 'scene_enabled'):
                    core.require(a[key] == b[key], f'Non-depth input changed: {key}')
                core.require(a['scene_enabled'], 'Scene disabled')
                count += 1
        scores.extend(result['scores'])
        with h5py.File(row['source_h5']) as source:
            seq_to_video[seq] = str(source['meta'].attrs['hot3d_sequence_id'])
    expected = len(VARIANTS)*sum(1+len(r['families']) for r in protocol['sequences'])
    core.require(count == expected == original['integrity']['predictions'], 'Missing predictions')
    videos = sorted(set(seq_to_video.values()))
    summary = []
    for previous in original['summary']:
        # Keep clip-level point summaries, but replace the independence assumption
        # in the initial diagnostic intervals with source-recording resampling.
        result = {k: v for k, v in previous.items() if not k.startswith('paired_clip_delta_ci95_')}
        task, scope, variant = [result[k] for k in ('task', 'scope', 'variant')]
        selected = [r for r in scores if r['task'] == task and r['scope'] == scope and r['variant'] == variant]
        baseline = [r for r in scores if r['task'] == task and r['scope'] == scope and r['variant'] == 'normal']
        core.require([(r['seq'], r['case']) for r in selected] == [(r['seq'], r['case']) for r in baseline], 'Unpaired comparisons')
        numerator, weights, per_video = [], [], []
        for video in videos:
            a = core.aggregate([r['metrics'] for r in selected if seq_to_video[r['seq']] == video])
            b = core.aggregate([r['metrics'] for r in baseline if seq_to_video[r['seq']] == video])
            core.require(a['hand_frames'] == b['hand_frames'], 'Support changed')
            delta = a['mpjpe_abs_mm']-b['mpjpe_abs_mm']
            weights.append(a['hand_frames'])
            numerator.append(delta*a['hand_frames'])
            per_video.append(dict(video=video, delta_mpjpe_mm=delta, hand_frames=a['hand_frames']))
        indices = np.random.default_rng(protocol['seed']).integers(0, len(videos), (5000, len(videos)))
        bootstrap = np.array(numerator)[indices].sum(1)/np.array(weights)[indices].sum(1)
        core.require(abs(sum(numerator)/sum(weights)-result['delta_mpjpe_mm']) < 1e-8, 'Aggregation mismatch')
        result.update(video_cluster_ci95_low_mm=float(np.quantile(bootstrap, .025)),
            video_cluster_ci95_high_mm=float(np.quantile(bootstrap, .975)),
            videos=len(videos), videos_worse=sum(r['delta_mpjpe_mm'] > 1e-6 for r in per_video), per_video=per_video)
        summary.append(result)
    audit = dict(passed=True, clips=len(protocol['sequences']), source_videos=len(videos), predictions=count,
        all_prediction_values_finite=True, all_non_depth_inputs_matched=True, all_rgb_inputs_matched=True,
        inference_code_unchanged=True, checkpoint_header_step=checkpoint_step(protocol['checkpoint']['path']),
        baseline_replay=core.read(output/'baseline_replay.json'), sequence_to_source_video=seq_to_video)
    report = dict(complete=True, protocol_sha256=core.digest(protocol), summary=summary, integrity=audit,
        aggregation='Point metrics weighted by scored hand-frames; paired bootstrap samples original source videos (5000 replicates).',
        analysis_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=[x for x in original['limitations'] if 'bootstrap' not in x]+[
            f'Small pilot: {len(protocol["sequences"])} clips from {len(videos)} source videos. Intervals are exploratory, not training-seed variance.',
            'Use this report instead of report.json for uncertainty; the initial report resampled clips without recording grouping.'])
    core.atomic_json(output/'report_video_clustered.json', report)
    core.atomic_json(output/'completion_audit.json', audit)
    table = [{k:v for k,v in r.items() if k != 'per_video'} for r in summary]
    with (output/'summary_video_clustered.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    lines = ['Depth sensitivity pilot: final verified summary',
        f"Checkpoint step: {audit['checkpoint_header_step']}; clips: {audit['clips']}; source videos: {audit['source_videos']}; predictions: {count}",
        'CPU FP32; identical RGB/non-depth inputs; baseline replay error = 0.',
        'Absolute MPJPE in mm, native C0 translation decoding. Lower is better.', '',
        'task/scope variant MPJPE PA deltaMPJPE video-cluster-CI95 videos-worse']
    for r in summary:
        lines.append(f"{r['task']}/{r['scope']} {r['variant']} {r['mpjpe_abs_mm']:.4f} {r['pa_mpjpe_mm']:.4f} {r['delta_mpjpe_mm']:+.4f} [{r['video_cluster_ci95_low_mm']:+.4f},{r['video_cluster_ci95_high_mm']:+.4f}] {r['videos_worse']}/{r['videos']}")
    lines.extend(['', *report['limitations']])
    (output/'report_video_clustered.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
