"""Joint velocity audit with GT-only motion strata and temporal sensitivity.

Reuses the decoded full-action cache, or reconstructs it from saved predictions.
No model inference, RGB, or LatentAct runtime is required.
"""
import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hand_eval.generation.adapters import load_manifest
from script.evaluate_dynamic_generation import decode_condition, init_decode_worker


def smooth_positions(points, fps, window_ms):
    if window_ms <= 0:
        return points.copy(), 1
    width = max(1, int(round(window_ms * fps / 1000)))
    width += (width % 2 == 0)
    width = min(width, len(points) if len(points) % 2 else len(points) - 1)
    radius = width // 2
    padded = np.pad(points, ((radius, radius), (0, 0), (0, 0)), mode='edge')
    result = sum(padded[i:i + len(points)] for i in range(width)) / width
    return result, width


def joint_velocity_errors(pred, gt, fps, lag_ms, smoothing_ms, local_speed_mm_s=20.):
    """All distances in metres on input; report velocity error in mm/s.

    Root-relative metrics exclude the identically-zero wrist joint. Remove
    translation only, preserving global hand rotation and finger articulation.
    Predicted and GT trajectories receive exactly the same temporal filter.
    """
    p, width = smooth_positions(np.asarray(pred), fps, smoothing_ms)
    g, _ = smooth_positions(np.asarray(gt), fps, smoothing_ms)
    lag = max(1, int(round(lag_ms * fps / 1000)))
    if lag >= len(p):
        raise ValueError('Velocity interval is longer than this sequence')
    dt = lag / fps
    pv, gv = (p[lag:] - p[:-lag]) / dt, (g[lag:] - g[:-lag]) / dt
    pr, gr = p[:, 1:] - p[:, :1], g[:, 1:] - g[:, :1]
    prv, grv = (pr[lag:] - pr[:-lag]) / dt, (gr[lag:] - gr[:-lag]) / dt
    local_error = np.linalg.norm(prv - grv, axis=-1).mean(1) * 1000
    gt_local_speed = np.linalg.norm(grv, axis=-1).mean(1) * 1000
    active = gt_local_speed >= local_speed_mm_s
    return {
        'mpjve_mm_s': float(np.linalg.norm(pv-gv, axis=-1).mean()*1000),
        'root_relative_mpjve_mm_s': float(local_error.mean()),
        'active_root_relative_mpjve_mm_s': float(local_error[active].mean()) if active.any() else float('nan'),
        'wrist_velocity_error_mm_s': float(np.linalg.norm(pv[:, 0]-gv[:, 0], axis=-1).mean()*1000),
        'gt_root_relative_speed_mm_s': float(gt_local_speed.mean()),
        'pred_root_relative_speed_mm_s': float(np.linalg.norm(prv, axis=-1).mean()*1000),
        'active_intervals': int(active.sum()),
        'total_intervals': int(len(active)),
        'lag_frames': lag,
        'actual_lag_ms': dt*1000,
        'smoothing_frames': width,
        'actual_smoothing_ms': width/fps*1000 if smoothing_ms else 0.,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--decode-cache-dir', type=Path, required=True)
    parser.add_argument('--mano-assets-root', type=Path, default=ROOT/'assets/mano_v1_2')
    parser.add_argument('--decode-workers', type=int, default=4)
    parser.add_argument('--conditions', nargs='+', help='Optional smoke-test subset')
    parser.add_argument('--lag-ms', nargs='+', type=float, default=[33.3333333333, 100., 200.])
    parser.add_argument('--smoothing-ms', nargs='+', type=float, default=[0., 100.])
    args = parser.parse_args()
    if args.decode_workers < 1 or any(x <= 0 for x in args.lag_ms) or any(x < 0 for x in args.smoothing_ms):
        raise ValueError('Invalid worker count or temporal settings')
    groups = defaultdict(list)
    for entry in load_manifest(args.manifest):
        groups[entry.condition_id].append(entry)
    if args.conditions:
        groups = {cid: groups[cid] for cid in args.conditions if cid in groups}
        if set(groups) != set(args.conditions):
            raise ValueError('Unknown requested condition')
    if not groups:
        raise ValueError('Empty comparison')
    method_sets = [{e.method for e in group} for group in groups.values()]
    if any(len(group) != len(method_sets[0]) or {e.method for e in group} != method_sets[0]
           for group in groups.values()):
        raise ValueError('Require matched conditions and one rollout per method')
    jobs = [(cid, group, 120, str(args.decode_cache_dir), True) for cid, group in groups.items()]
    with ProcessPoolExecutor(max_workers=args.decode_workers, initializer=init_decode_worker,
                             initargs=(str(args.mano_assets_root),)) as pool:
        data = dict(pool.map(decode_condition, jobs))
    metadata = {r['condition_id']: r for r in json.loads(args.selection.read_text())['records']}
    cuts = np.quantile([d['gt_excursion_mm'] for d in data.values()], [1/3, 2/3])
    rows = []
    for cid, d in data.items():
        gt = d['ground_truth']
        stratum = 'low' if d['gt_excursion_mm'] <= cuts[0] else 'medium' if d['gt_excursion_mm'] <= cuts[1] else 'high'
        for method, pred in d['predictions'].items():
            if not (pred.hand_valid[:, 1].all() and gt.hand_valid[:, 1].all()):
                raise ValueError('This audit requires full right-hand validity; no silent masking')
            for smoothing in args.smoothing_ms:
                for lag in args.lag_ms:
                    rows.append(dict(condition_id=cid, source_video_group=d['source_video_group'],
                                     source_split=metadata[cid]['genhand_source_split'], stratum=stratum,
                                     method=method, lag_ms=lag, smoothing_ms=smoothing,
                                     **joint_velocity_errors(pred.joints_m[:, 1], gt.joints_m[:, 1],
                                                             gt.fps, lag, smoothing)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/'joint_dynamics_per_condition.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    methods = list(next(iter(data.values()))['predictions'])
    summary = []
    metrics = ['mpjve_mm_s', 'root_relative_mpjve_mm_s', 'active_root_relative_mpjve_mm_s',
               'wrist_velocity_error_mm_s', 'gt_root_relative_speed_mm_s', 'pred_root_relative_speed_mm_s']
    for subset in ['all', 'low', 'medium', 'high', 'ours_val']:
        for smoothing in args.smoothing_ms:
            for lag in args.lag_ms:
                for method in methods:
                    selected = [r for r in rows if r['method'] == method and r['lag_ms'] == lag
                                and r['smoothing_ms'] == smoothing and
                                (subset == 'all' or r['stratum'] == subset or
                                 (subset == 'ours_val' and r['source_split'] == 'val'))]
                    if not selected:
                        continue
                    row = dict(subset=subset, method=method, smoothing_ms=smoothing,
                               lag_ms=lag, conditions=len(selected))
                    for key in metrics:
                        finite = [r[key] for r in selected if np.isfinite(r[key])]
                        row[key] = float(np.mean(finite)) if finite else None
                        row[key+'_count'] = len(finite)
                    summary.append(row)
    protocol = dict(coordinate_frame='fixed first camera C0', frames=120,
                    time_alignment='normalized full-action progress, derivatives scaled by GT duration',
                    smoothing='same centered box filter for prediction and GT, edge padding; duration rounded to odd frame count',
                    lag='finite difference over nearest resampled frame interval; actual dt in CSV',
                    root_relative='subtract each frame wrist; 20 non-wrist joints; no rotation or PA alignment',
                    active_intervals='GT root-relative joint speed mean >=20 mm/s',
                    gt_excursion_cutoffs_mm=cuts.tolist(),
                    note='Pseudo-GT dynamics include estimator noise. Oracle first pose baselines; Ours has future 2D wrist. No overall quality ranking implied.')
    (args.output_dir/'joint_dynamics.json').write_text(json.dumps(dict(protocol=protocol, summary=summary), indent=2)+'\n')
    names = {'static_first_gt_frame':'Static', 'frozen_pose_follow_2d_wrist_fixed_depth':'Fixed pose + wrist',
             'latentact_chunk_concat':'LatentAct'}
    lines = ['# Joint-dynamics sensitivity audit', '',
             'Lower velocity error is better. Root-relative velocity removes wrist translation and excludes wrist itself;',
             'it retains hand rotation and finger articulation. These metrics are distinct from pose PA alignment.',
             'All sequences are full actions resampled to 120 progress frames using GT duration.',
             'No extra GT future hand input is used by the baselines. Pseudo-GT noise remains a limitation.',
             f'GT excursion cutoffs: {cuts[0]:.3f}, {cuts[1]:.3f} mm. Identical groups across temporal settings.', '']
    for subset in ['all', 'high', 'ours_val', 'low', 'medium']:
        lines += [f'## {subset}', '',
                  '| Smoothing ms | Lag ms | Method | N | MPJVE mm/s | Root-relative MPJVE mm/s | Active local MPJVE mm/s | Active N | Wrist velocity error mm/s |',
                  '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in summary:
            if r['subset'] != subset: continue
            name = names.get(r['method'], 'Ours (wrist)' if r['method'].startswith('genhand') else r['method'])
            def fmt(key): return 'n/a' if r[key] is None else f'{r[key]:.3f}'
            lines.append(f"| {r['smoothing_ms']:g} | {r['lag_ms']:.1f} | {name} | {r['conditions']} | "
                         f"{fmt('mpjve_mm_s')} | {fmt('root_relative_mpjve_mm_s')} | "
                         f"{fmt('active_root_relative_mpjve_mm_s')} | {r['active_root_relative_mpjve_mm_s_count']} | "
                         f"{fmt('wrist_velocity_error_mm_s')} |")
        lines.append('')
    (args.output_dir/'summary.md').write_text('\n'.join(lines)+'\n')
    print(f"Complete: {len(data)} actions, {len(methods)} methods. Report: {args.output_dir/'summary.md'}")


if __name__ == '__main__':
    main()
