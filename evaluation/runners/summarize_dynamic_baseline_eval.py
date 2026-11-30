"""Compact tables and paired comparisons for the full-action dynamic audit."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.eval_root
    labels = {'static_first_gt_frame': 'Static',
              'frozen_pose_follow_2d_wrist_fixed_depth': 'Fixed pose + 2D wrist',
              'genhand_0917_step350k_oracle_2d_wrist_cfg1_ddim5': 'Ours (wrist)',
              'latentact_chunk_concat': 'LatentAct'}
    keys = ['trajectory_dtw_mm', 'trajectory_relative_dtw_mm', 'moving_frame_mpjpe_mm',
            'moving_velocity_error_mm_s', 'mpjpe_ra_mm', 'pa_mpjpe_frame_mm',
            'max_excursion_ratio']
    main_report = json.loads((root/'all59_speed50/dynamic_evaluation.json').read_text())
    proto = main_report['protocol']
    lines = ['# Full-action static and wrist-following baseline audit', '',
             'Ours: step350k, generation_wrist, CFG=1, DDIM=5. LatentAct: released-contact deterministic chunks.',
             'All59: matched LatentAct tasks/test actions (51 from Ours train videos, exact H5 excluded; 8 from Ours val videos).',
             'Both baselines use the first GT pose. The wrist baseline additionally uses the input 2D wrist and camera poses,',
             'holding the initial camera depth and C0 pose/orientation fixed; it does not use future GT 3D hand motion.',
             'Full actions are normalized-progress aligned to 120 samples. Velocity uses GT duration and unsmoothed pseudo-GT.',
             'Means below are over conditions; amplitude ratio is a mean, unlike the previous median motion table.',
             f"GT-only excursion tertile cutoffs: {proto['low_max_excursion_mm']:.2f}, {proto['high_min_excursion_mm']:.2f} mm.",
             'Ours-val subset and speed-threshold sensitivity reuse these same full-set cutoffs.', '']
    for folder in ['all59_speed50', 'ours_val8_speed50', 'all59_speed25', 'all59_speed100']:
        path = root/folder/'dynamic_evaluation.json'
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        lines += [f'## {folder}', '',
                  '| GT motion group | Method | N | DTW mm | Relative DTW mm | Moving MPJPE mm | Moving velocity error mm/s | RA-MPJPE mm | Frame PA mm | Excursion/GT |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for row in report['summary']:
            values = ' | '.join(f'{row[k]:.3f}' for k in keys)
            lines.append(f"| {row['stratum']} | {labels.get(row['method'], row['method'])} | {row['conditions']} | {values} |")
        lines.append('')

    # Bootstrap full-set comparisons by source video rather than treating
    # multiple actions from one recording as independent observations.
    rows = list(csv.DictReader((root/'all59_speed50/dynamic_metrics_per_condition.csv').open()))
    by_method = {}
    for row in rows:
        by_method.setdefault(row['method'], {})[row['condition_id']] = row
    ours_name = next(k for k in by_method if k.startswith('genhand'))
    comparisons = []
    lines += ['## Paired full-set comparisons', '',
              'Difference = Ours minus comparator; negative favors Ours. 95% CIs use 10,000 paired source-video bootstrap replicates.',
              'Win-rate denominators include only actions with finite values for both methods.', '',
              '| Comparator | Metric | Paired actions | Ours wins | Mean difference | 95% CI |',
              '| --- | --- | ---: | ---: | ---: | --- |']
    for other in by_method:
        if other == ours_name:
            continue
        for key in keys[:4] + keys[4:6]:
            groups = {}
            differences = []
            for cid, row in by_method[ours_name].items():
                a, b = float(row[key]), float(by_method[other][cid][key])
                if np.isfinite(a) and np.isfinite(b):
                    groups.setdefault(row['source_video_group'], []).append(a-b)
                    differences.append(a-b)
            sums = np.array([sum(v) for v in groups.values()])
            counts = np.array([len(v) for v in groups.values()])
            rng = np.random.default_rng(0)
            indices = rng.integers(0, len(groups), size=(10000, len(groups)))
            means = sums[indices].sum(1) / counts[indices].sum(1)
            lo, hi = np.quantile(means, [.025, .975])
            n = len(differences)
            wins = sum(d < 0 for d in differences)
            mean = float(np.mean(differences))
            comparisons.append(dict(comparator=other, metric=key, count=n, wins=wins,
                                    mean_difference=mean, ci95=[float(lo), float(hi)]))
            lines.append(f'| {labels.get(other, other)} | {key} | {n} | {wins}/{n} | {mean:.3f} | [{lo:.3f}, {hi:.3f}] |')
    (root/'paired_baseline_comparisons.json').write_text(json.dumps(comparisons, indent=2)+'\n')
    (root/'summary.md').write_text('\n'.join(lines)+'\n')
    print(root/'summary.md')


if __name__ == '__main__':
    main()
