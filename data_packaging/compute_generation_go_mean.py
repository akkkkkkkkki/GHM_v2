#!/usr/bin/env python3
"""Compute contact-aligned GO for every saved rollout; no generation inference.

Writes an enriched report separately, preserving the original evaluator report.
Checks recomputed DTW-selected GO against the original before accepting results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hand_eval.generation.adapters import ManoDecoder, load_entry, load_manifest
from hand_eval.generation.metrics import closest_object_orientation_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--mano-assets-root', type=Path, default=ROOT/'assets/mano_v1_2')
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    protocol = report['protocol']
    if protocol['name'] != 'full_sequence' or protocol['aggregate_hands'] != 'right':
        raise ValueError('This script requires full_sequence / right-hand evaluation')
    entries = load_manifest(args.manifest)
    by_key = {(e.method, e.condition_id, e.rollout_id): e for e in entries}
    if len(by_key) != len(entries):
        raise ValueError('Duplicate manifest rollout keys')
    wanted = {(c['method'], c['condition_id'], r['rollout_id'])
              for c in report['conditions'] for r in c['rollouts']}
    if wanted != set(by_key):
        raise ValueError('Manifest and evaluated rollout sets differ')
    import torch
    torch.set_num_threads(1)
    decoder = ManoDecoder(args.mano_assets_root, device='cpu')
    rows = []
    max_delta = 0.0
    for index, condition in enumerate(report['conditions'], 1):
        gt = None
        for rollout in condition['rollouts']:
            entry = by_key[condition['method'], condition['condition_id'], rollout['rollout_id']]
            if Path(rollout['source_path']).resolve() != entry.prediction_path.resolve():
                raise ValueError('Saved report source path differs from manifest')
            pred, gt = load_entry(entry, decoder, ground_truth_override=gt)
            go = closest_object_orientation_metrics(
                pred, gt, closest_frames=protocol['closest_frames'],
                target_frames=protocol['resample_frames'], hand_indices=(1,))
            value = go['aggregate']['mean_deg']
            if value is None or not math.isfinite(value):
                raise ValueError(f'Missing GO for {entry.method}/{entry.condition_id}/{entry.rollout_id}')
            rollout['closest_object_global_orient'] = go
            if rollout['rollout_id'] == condition['best_rollout']['rollout_id']:
                expected = condition['best_rollout']['closest_object_global_orient']['aggregate']['mean_deg']
                if expected is None or not math.isclose(value, expected, abs_tol=1e-5, rel_tol=1e-7):
                    raise ValueError(f'GO protocol mismatch: recomputed {value}, previous {expected}')
                max_delta = max(max_delta, abs(value-expected))
            rows.append(dict(method=entry.method, condition_id=entry.condition_id,
                             rollout_id=entry.rollout_id, contact_aligned_go_deg=value,
                             valid_frames=go['aggregate']['count']))
        if index == 1 or index % 10 == 0 or index == len(report['conditions']):
            print(f"{index}/{len(report['conditions'])} method/action groups, {len(rows)} rollouts", flush=True)
    report['go_mean_audit'] = dict(
        source_report=str(args.report.resolve()), manifest=str(args.manifest.resolve()),
        rollout_count=len(rows), selected_go_max_abs_difference_deg=max_delta,
        definition='Mean contact-aligned GO over all evaluated seeds within each action, then equal-action mean',
        note='Only per-rollout GO added; original by_method aggregates are unchanged. Use summarize_generation_diversity.py for GO mean aggregates.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    enriched = args.output_dir/'report_with_go.json'
    enriched.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    with (args.output_dir/'go_per_rollout.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Validated selected-GO max difference: {max_delta:.9g} deg')
    print(enriched)


if __name__ == '__main__':
    main()
