#!/usr/bin/env python3
"""Rescore the saved same-step diffusion-only/mixed 62-action predictions at full length."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'eval_out_generation_metrics/reconstruction_promotes_generation_wrist_full62_ddim2/comparison_manifest.json'
SELECTION = ROOT.parent / 'gen_hand_eval_data/holoassist_latentact_action_start_v1/tasks_train_official_cam_filter.json'
METHODS = ('diffusion_only_0913_step420k', 'joint_base_0910_step420k')


def prepare(source: Path, selection: Path) -> dict:
    base = json.loads(source.read_text(encoding='utf-8'))
    audit = json.loads(selection.read_text(encoding='utf-8'))
    records = audit['records']
    if len(records) != 62 or len({r['condition_id'] for r in records}) != 62:
        raise ValueError('Expected the 62-action selection with unique IDs')
    if any(r.get('genhand_train_video_overlap') is not False for r in records):
        raise ValueError('Selection contains a training-video overlap')
    selected = [e for e in base['entries'] if e['method'] in METHODS]
    counts = Counter(e['method'] for e in selected)
    if counts != {method: 62 for method in METHODS}:
        raise ValueError(f'Expected 62 entries per method: {counts}')
    by_condition = Counter((e['method'], e['condition_id']) for e in selected)
    if any(by_condition[method, r['condition_id']] != 1 for method in METHODS for r in records):
        raise ValueError('Methods and selection have different action IDs')
    training_views = {r['condition_id']: r for r in records}
    entries = []
    for source_entry in selected:
        entry = copy.deepcopy(source_entry)
        if not Path(entry['prediction_path']).is_file() or not Path(entry['gt_h5']).is_file():
            raise FileNotFoundError(entry['prediction_path'])
        record = training_views[entry['condition_id']]
        if Path(entry['gt_h5']).resolve() != Path(record['h5']).resolve():
            raise ValueError(f"GT mismatch: {entry['condition_id']}")
        entry['options']['evaluation_protocol'] = 'full_action_120'
        entry['options']['source_video_group'] = record['source_video_group']
        entry['options']['comparison_scope'] = 'saved_420k_full_action_rescore'
        entry['options'].pop('native_window_steps', None)
        entries.append(entry)
    return {'kind': 'generation_manifest_v1', 'protocol': 'full_sequence',
            'comparison_protocol': 'same_step_existing_runs_full_action_v1',
            'entries': entries, 'audit': {'conditions': 62, 'methods': METHODS,
                'no_training_video_overlap': True, 'inference_seed': 0,
                'ddim_steps': 2, 'guidance_scale': 1.0,
                'source_manifest': str(source), 'source_selection': str(selection)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=SOURCE.parent / 'full_action_120_diff_vs_mixed')
    parser.add_argument('--python', default='/root/miniconda3/envs/genmo/bin/python')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    payload = prepare(SOURCE, SELECTION)
    output = args.output_dir.resolve()
    manifest = output / 'comparison_manifest.json'
    print(f"62 full-action predictions per method; output={output}", flush=True)
    if args.dry_run:
        return
    output.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    commands = [
        [args.python, str(ROOT / 'hand_eval/scripts/evaluate_generation.py'),
         '--manifest', str(manifest), '--output-dir', str(output / 'metrics'),
         '--protocol', 'full_sequence', '--resample-frames', '120', '--best-of', '1',
         '--aggregate-hands', 'right', '--no-plots'],
        [args.python, str(ROOT / 'script/evaluate_dynamic_generation.py'),
         '--manifest', str(manifest), '--output-dir', str(output / 'motion_with_baselines'),
         '--include-wrist-baseline', '--decode-workers', '4',
         '--existing-motion-csv', str(output / 'metrics/per_condition.csv')],
    ]
    for command in commands:
        subprocess.run(command, check=True, cwd=ROOT)
    print(f"Summary: {output / 'metrics/summary.md'}")
    print(f"Baselines: {output / 'motion_with_baselines/dynamic_evaluation.md'}")


if __name__ == '__main__':
    main()
