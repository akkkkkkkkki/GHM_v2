#!/usr/bin/env python3
"""Rescore current HOT3D/ARCTIC GHM and HaWoR caches on exact common hand-frames.

Keeps the original gap boundaries, refits W/WA on the intersection, and validates
all-target rescoring against the frozen manuscript reports before writing output.
Run with the genmo environment from any directory; no model inference is needed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from model.mano_endecoder import MANOEnDecoder
from script.eval_metrics import eval_hot3d_ckpt_infill_fair as hot
from script.eval_metrics import eval_arctic_regression_infill_metrics as arc
from script.eval_metrics.reconstruction_infill import load_pt

BASE = ROOT.parent
HOT_DIR = BASE / 'outputs/hot3d_fair_infill/comparisons/dynhamr_ours_hawor_allhands_excluding_seq306_right_126_133'
ARC_DIR = ROOT / 'reports/arctic_regression_infill/staging_yolo_sidecar/epoch14-val_loss_total0.0336/regression'
METRICS = ('gap_macro_mpjpe_abs_mm', 'gap_macro_pa_mpjpe_mm', 'gap_macro_w_mpjpe_mm', 'gap_macro_wa_mpjpe_mm')
COUNTS = ('requested_hand_frames', 'valid_hand_frames', 'requested_gaps', 'valid_gaps', 'gap_w_valid_gaps', 'gap_wa_valid_gaps')


def read(p):
    return json.loads(Path(p).read_text())


def identity(p):
    p = Path(p)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return {'path': str(p), 'sha256': h.hexdigest()}


def finite(joints):
    return torch.isfinite(joints).flatten(-2).all(-1)


def validate(actual, expected, label):
    for key in COUNTS:
        if actual[key] != expected[key]:
            raise ValueError(f'{label} {key}: {actual[key]} != {expected[key]}')
    for key in METRICS:
        if not math.isclose(actual[key], expected[key], rel_tol=1e-6, abs_tol=1e-4):
            raise ValueError(f'{label} {key}: {actual[key]} != {expected[key]}')


def score_dataset(dataset, endecoder):
    comparison = HOT_DIR / 'comparison.json' if dataset == 'hot3d' else ARC_DIR / 'arctic_allgap_infill_comparison.json'
    sources = read(comparison)['sources']
    ours, hawor = read(sources['ours']), read(sources['hawor'])
    manifest = read(hawor['manifest'])
    rows = hot.selected_manifest(manifest, None, None, 'all_test')['sequences']
    source_files = [comparison, sources['ours'], sources['hawor'], hawor['manifest']]
    if dataset == 'hot3d':
        raw_comparison = HOT_DIR.parent / 'dynhamr_ours_hawor_allhands_raw/comparison.json'
        raw_sources = read(raw_comparison)['sources']
        ours_root, hawor_root = Path(raw_sources['ours']).parent, Path(raw_sources['hawor']).parent
        assert read(raw_sources['ours'])['checkpoint'] == ours['checkpoint']
        assert ours['exclusion'] == hawor['exclusion']
        source_files += [raw_comparison, raw_sources['ours'], raw_sources['hawor']]
    else:
        hawor_root = Path(sources['hawor']).parent
    scores = {scope: {method: [] for method in ('ghm', 'hawor')} for scope in ('all', 'matched', 'left_matched', 'right_matched')}
    cases, inputs = [], []
    for index, row in enumerate(rows, 1):
        seq = str(row['seq'])
        target = hot.row_target_mask(row)
        observed = hot.row_observed_mask(row)
        hp = hawor_root / 'predictions' / f'seq_{seq}' / 'predict_output.pt'
        hpred = load_pt(hp)
        hj = torch.as_tensor(hpred['pred_joints_c0']).float()
        assert torch.equal(torch.as_tensor(hpred['target_mask']).bool(), target), seq
        assert torch.equal(torch.as_tensor(hpred['observed_mask']).bool(), observed), seq
        if dataset == 'hot3d':
            op = ours_root / 'predictions' / f"seed_{ours['seeds'][0]}" / f'seq_{seq}' / 'predict_output.pt'
            sp = ours_root / 'inputs' / f'seq_{seq}' / 'sample.pt'
            gt = hot.gt_joints_c0(row, endecoder)
            params, valid, otarget, oobserved = hot.prediction_params(load_pt(op), load_pt(sp), row, 'regression')
            assert torch.equal(otarget, target) and torch.equal(oobserved, observed), seq
            excluded = ours['exclusion']
            if seq == excluded['seq']:
                target = target.clone()
                target[excluded['start']:excluded['end_exclusive'], excluded['side_index']] = False
        else:
            directory = arc.prediction_directory(Path(ours['source_run']), row['case_id'], ours['prediction_name'])
            op, sp = directory / 'predict_output.pt', directory / 'sample.pt'
            prediction, sample = load_pt(op), load_pt(sp)
            gt, gt_finite = arc.gt_joints_c0(sample, endecoder)
            orow, masks = arc.build_case_protocol(sample, prediction, gt_finite=gt_finite)
            assert torch.equal(masks['all_targets'], target) and torch.equal(masks['observed'], observed), seq
            assert [(s['start'], s['end_exclusive'], s['side_index']) for s in orow['segments']] == [(s['start'], s['end_exclusive'], s['side_index']) for s in row['segments']], seq
            params, valid = arc.prediction_params(prediction, sample, orow, target, observed, 'regression')
        oj = hot.params_to_joints(endecoder, params, valid)
        # Finite geometry is the frozen evaluator's validity definition. Respect
        # explicit cache validity too, and verify agreement on target frames.
        assert torch.equal(target & finite(hj), target & finite(hj) & torch.as_tensor(hpred['valid']).bool()), seq
        assert bool(finite(gt)[target].all()), seq
        common = target & finite(oj) & finite(hj) & finite(gt)
        case = {'seq': seq, 'common_indices': {side: torch.where(common[:, i])[0].tolist() for i, side in enumerate(('left', 'right'))}, 'gaps': []}
        for segment in row['segments']:
            start, end, side = (int(segment[k]) for k in ('start', 'end_exclusive', 'side_index'))
            requested = int(target[start:end, side].sum())
            if requested:
                case['gaps'].append({'start': start, 'end_exclusive': end, 'side_index': side, 'requested_frames': requested, 'common_frames': int(common[start:end, side].sum())})
        for method, joints in (('ghm', oj), ('hawor', hj)):
            for scope, mask in (('all', target), ('matched', common)):
                score = hot.score_one(joints, gt, mask, observed, row)
                scores[scope][method].append(score)
            for side, name in enumerate(('left_matched', 'right_matched')):
                mask = torch.zeros_like(common)
                mask[:, side] = common[:, side]
                scores[name][method].append(hot.score_one(joints, gt, mask, observed, row))
        cases.append(case)
        inputs.append({'seq': seq, 'ghm': identity(op), 'sample': identity(sp), 'hawor': identity(hp), 'gt': identity(row['filled_gt_h5'])})
        if index % 20 == 0 or index == len(rows):
            print(f'{dataset}: {index}/{len(rows)} cached sequences rescored', flush=True)
    result = {scope: {method: hot.aggregate(values) for method, values in methods.items()} for scope, methods in scores.items()}
    validate(result['all']['ghm'], ours['methods']['regression']['all_targets'], f'{dataset} GHM all')
    validate(result['all']['hawor'], hawor['scopes']['all_targets'], f'{dataset} HaWoR all')
    for key in COUNTS:
        assert result['matched']['ghm'][key] == result['matched']['hawor'][key], key
    full, common = result['all']['ghm'], result['matched']['ghm']
    gaps = [g for case in cases for g in case['gaps']]
    assert len(gaps) == full['requested_gaps']
    assert sum(g['common_frames'] for g in gaps) == common['valid_hand_frames']
    return {
        'schema': 'both_hands_exact_common_infill_v1', 'dataset': dataset,
        'checkpoint': ours['checkpoint'], 'exclusion': ours.get('exclusion'),
        'protocol': 'Original target mask AND finite GHM regression AND finite HaWoR AND finite GT. Original gap boundaries retained. W/WA refitted on common frames per gap. Equal-gap macro average per metric.',
        'population': {'requested_gaps': full['requested_gaps'], 'requested_hand_frames': full['requested_hand_frames'], 'common_gaps': common['valid_gaps'], 'common_hand_frames': common['valid_hand_frames'], 'common_gap_coverage': common['valid_gaps'] / full['requested_gaps'], 'common_hand_frame_coverage': common['valid_hand_frames'] / full['requested_hand_frames'], 'partially_supported_gaps': sum(0 < g['common_frames'] < g['requested_frames'] for g in gaps)},
        'scores': result, 'validation': 'All-target counts and four macro metrics reproduced from both frozen reports; exact matched method counts agree.',
        'sources': [identity(p) for p in source_files], 'prediction_inputs': inputs, 'cases': cases,
        'code': [identity(p) for p in (Path(__file__), Path(hot.__file__), Path(arc.__file__), ROOT / 'script/eval_metrics/model_metrics.py', ROOT / 'model/mano_endecoder.py')],
    }


def markdown(report):
    p = report['population']
    lines = [f"# {report['dataset'].upper()} GHM–HaWoR matched infilling", '', report['protocol'], '',
             f"Common gaps: {p['common_gaps']}/{p['requested_gaps']} ({100*p['common_gap_coverage']:.2f}%). Common hand-frames: {p['common_hand_frames']}/{p['requested_hand_frames']} ({100*p['common_hand_frame_coverage']:.2f}%). Partially supported gaps: {p['partially_supported_gaps']}.", '',
             '| Support | Method | Valid gaps | Valid hand-frames | MPJPE | PA-MPJPE | Gap-W | Gap-WA | W gaps | WA gaps |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for scope, methods in report['scores'].items():
        for method, s in methods.items():
            metrics = ' | '.join(f'{s[k]:.4f}' for k in METRICS)
            lines.append(f"| {scope} | {method} | {s['valid_gaps']} | {s['valid_hand_frames']} | {metrics} | {s['gap_w_valid_gaps']} | {s['gap_wa_valid_gaps']} |")
    lines += ['', report['validation'], '', 'Gap-W needs at least two common frames; metric-specific valid gap counts are reported above. Coverage always uses the full original requested population, not the matched subset as denominator.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('hot3d', 'arctic'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = score_dataset(args.dataset, MANOEnDecoder(mano_assets_root=hot.MANO_ASSETS).eval())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    hot.atomic_json(args.output_dir / f'{args.dataset}_hawor_matched.json', report)
    (args.output_dir / f'{args.dataset}_hawor_matched.md').write_text(markdown(report))
    print(markdown(report), flush=True)


if __name__ == '__main__':
    main()
