"""Check whether distance/GO errors expose static solutions favored by DTW.

Reuse the existing metric definitions without changing alignment or windows.
All outputs are derived from saved predictions; inference is not rerun.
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
from hand_eval.generation.metrics import trajectory_metrics, closest_object_orientation_metrics
from script.evaluate_dynamic_generation import decode_condition, init_decode_worker, STATIC_METHOD
from script.wrist_following_baseline import WRIST_BASELINE

METRICS = ['trajectory_dtw_mm', 'trajectory_relative_dtw_mm',
           'object_min_distance_error_mm', 'object_distance_curve_mae_mm',
           'object_closest_progress_error', 'closest_global_orient_mean_deg']
LABELS = {STATIC_METHOD: 'Static', WRIST_BASELINE: 'Fixed pose + wrist',
          'latentact_chunk_concat': 'LatentAct'}


def label(method):
    return LABELS.get(method, 'Ours (wrist)' if method.startswith('genhand') else method)


def evaluate_job(job):
    cid, data = decode_condition(job)
    gt = data['ground_truth']
    rows = []
    for method, pred in data['predictions'].items():
        if not (gt.hand_valid[:, 1].all() and pred.hand_valid[:, 1].all()):
            raise ValueError(f'{cid}: incomplete right hand')
        if gt.object_point_m is None or pred.object_point_m is None:
            raise ValueError(f'{cid}: missing reference point')
        if not np.allclose(gt.object_point_m, pred.object_point_m, atol=1e-8, rtol=0):
            raise ValueError(f'{cid}: different object reference points')
        trajectory = trajectory_metrics(pred, gt, target_frames=120, hand_indices=(1,))
        orient = closest_object_orientation_metrics(pred, gt, closest_frames=20,
                                                   target_frames=120, hand_indices=(1,))
        row = dict(condition_id=cid, method=method, source_video_group=data['source_video_group'],
                   gt_excursion_mm=data['gt_excursion_mm'],
                   **{k: trajectory['aggregate'][k] for k in METRICS[:-1]},
                   closest_global_orient_mean_deg=orient['aggregate']['mean_deg'],
                   pred_contact_frame=orient['per_hand']['right']['pred_contact_frame'],
                   gt_contact_frame=orient['per_hand']['right']['gt_contact_frame'])
        if not all(row[k] is not None and np.isfinite(row[k]) for k in METRICS):
            raise ValueError(f'{cid}/{method}: invalid metric')
        rows.append(row)
    return rows


def tradeoff(baseline, model, dtw_key, eps=1e-6):
    """Count paired reversals: baseline wins DTW, model wins interaction errors."""
    if set(baseline) != set(model):
        raise ValueError('Unmatched conditions')
    categories = {k: [] for k in ['baseline_better_dtw', 'distance_reversal',
                                 'go_reversal', 'both_reversal', 'either_reversal']}
    for cid in sorted(baseline):
        b, m = baseline[cid], model[cid]
        if b[dtw_key] >= m[dtw_key] - eps:
            continue
        categories['baseline_better_dtw'].append(cid)
        distance = m['object_min_distance_error_mm'] < b['object_min_distance_error_mm'] - eps
        go = m['closest_global_orient_mean_deg'] < b['closest_global_orient_mean_deg'] - eps
        for key, passes in [('distance_reversal', distance), ('go_reversal', go),
                            ('both_reversal', distance and go), ('either_reversal', distance or go)]:
            if passes:
                categories[key].append(cid)
    return dict(total=len(baseline), counts={k: len(v) for k, v in categories.items()}, ids=categories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-root', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--mano-assets-root', type=Path, default=ROOT/'assets/mano_v1_2')
    args = parser.parse_args()
    root = args.eval_root
    groups = defaultdict(list)
    for entry in load_manifest(root/'comparison_manifest.json'):
        groups[entry.condition_id].append(entry)
    if not groups or args.workers < 1:
        raise ValueError('No data or invalid worker count')
    expected = {e.method for e in next(iter(groups.values()))}
    if any(len(group) != len(expected) or {e.method for e in group} != expected for group in groups.values()):
        raise ValueError('Require one saved rollout per method and matched conditions')
    cache = root/'dynamic_with_static_and_wrist_baselines_v2/decode_cache'
    jobs = [(cid, group, 120, str(cache), True) for cid, group in groups.items()]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_decode_worker,
                             initargs=(str(args.mano_assets_root),)) as pool:
        for batch in pool.map(evaluate_job, jobs):
            rows.extend(batch)
    metadata = {r['condition_id']: r for r in json.loads(args.selection.read_text())['records']}
    excursion = {r['condition_id']: r['gt_excursion_mm'] for r in rows}
    cuts = np.quantile(list(excursion.values()), [1/3, 2/3])
    for r in rows:
        r['stratum'] = 'low' if r['gt_excursion_mm'] <= cuts[0] else 'medium' if r['gt_excursion_mm'] <= cuts[1] else 'high'
        r['source_split'] = metadata[r['condition_id']]['genhand_source_split']

    # Prevent protocol drift: both model results must reproduce the existing report.
    original = json.loads((root/'metrics_full_action_120/report.json').read_text())
    previous = {(r['condition_id'], r['method']): r['best_rollout'] for r in original['conditions']}
    differences = []
    for r in rows:
        old = previous.get((r['condition_id'], r['method']))
        if old is None:
            if r['method'] not in [STATIC_METHOD, WRIST_BASELINE]:
                raise ValueError('Missing original model report')
            continue
        for key in METRICS:
            before = (old['closest_object_global_orient']['aggregate']['mean_deg']
                      if key == 'closest_global_orient_mean_deg' else old['trajectory']['aggregate'][key])
            differences.append(abs(before-r[key]))
    if max(differences, default=float('inf')) > 1e-5:
        raise ValueError(f'Existing metrics changed: max difference={max(differences)}')

    methods = list(dict.fromkeys(r['method'] for r in rows))
    summary, comparisons = [], []
    for subset in ['all', 'low', 'medium', 'high', 'ours_val']:
        selected = [r for r in rows if subset == 'all' or r['stratum'] == subset or
                    (subset == 'ours_val' and r['source_split'] == 'val')]
        by_method = {m: {r['condition_id']: r for r in selected if r['method'] == m} for m in methods}
        for method, records in by_method.items():
            if not records: continue
            summary.append(dict(subset=subset, method=method, n=len(records),
                                **{k: float(np.mean([r[k] for r in records.values()])) for k in METRICS}))
        for baseline in [STATIC_METHOD, WRIST_BASELINE]:
            for model in sorted(expected):
                for dtw_key in METRICS[:2]:
                    comparisons.append(dict(subset=subset, baseline=baseline, model=model, dtw_key=dtw_key,
                                            **tradeoff(by_method[baseline], by_method[model], dtw_key)))
    output = root/'static_interaction_tradeoff_v1'
    output.mkdir(parents=True, exist_ok=True)
    with (output/'per_condition.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    protocol = dict(frames=120, closest_frames=20, hand='right', best_of=1,
                    object_distance='wrist to shared fixed first-frame object reference point; not mesh-surface contact',
                    go='each trajectory independently centers a window on its own closest frame; compare SO(3) angles',
                    static='repeat first GT pose; argmin of a tied constant distance picks first frame',
                    hypothesis='baseline lower DTW but higher distance/GO error than model on the same action',
                    tie_tolerance=1e-6, gt_excursion_cutoffs_mm=cuts.tolist(),
                    original_metric_max_abs_difference=max(differences),
                    caveat='descriptive paired counts, not a significance test; Ours receives future GT 2D wrist')
    (output/'report.json').write_text(json.dumps(dict(protocol=protocol, summary=summary, comparisons=comparisons), indent=2)+'\n')
    lines = ['# Static DTW versus interaction errors', '',
             'All errors lower-is-better; means over actions. Same metric definitions as the original report.',
             'Distance: error of minimum wrist-to-fixed-reference-point distance, not physical contact.',
             'GO: own-closest-window alignment, 20 of 120 normalized-progress samples.',
             f'Original model metrics reproduced; maximum absolute difference: {max(differences):.3g}.', '']
    for subset in ['all', 'high', 'ours_val', 'low', 'medium']:
        lines += [f'## {subset}', '',
                  '| Method | N | DTW mm | Relative DTW mm | Min-distance error mm | Distance-curve MAE mm | Closest progress error | GO deg |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in summary:
            if r['subset'] == subset:
                lines.append(f"| {label(r['method'])} | {r['n']} | " + ' | '.join(f'{r[k]:.3f}' for k in METRICS) + ' |')
        lines += ['', 'Among actions where the baseline has strictly lower DTW, count where the model improves interaction error.', '',
                  '| Baseline | Model | DTW variant | Baseline wins DTW / all | Model better distance | Model better GO | Both | Either |',
                  '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for c in comparisons:
            if c['subset'] != subset: continue
            n = c['counts']['baseline_better_dtw']
            values = ' | '.join(f"{c['counts'][k]}/{n}" if n else 'n/a' for k in
                                ['distance_reversal', 'go_reversal', 'both_reversal', 'either_reversal'])
            lines.append(f"| {label(c['baseline'])} | {label(c['model'])} | {c['dtw_key']} | {n}/{c['total']} | {values} |")
        lines.append('')
    (output/'summary.md').write_text('\n'.join(lines)+'\n')
    print(f'Complete: {len(groups)} actions, {len(methods)} methods. {output / "summary.md"}')


if __name__ == '__main__':
    main()
