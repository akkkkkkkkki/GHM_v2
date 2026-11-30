#!/usr/bin/env python3
"""Batch saved PRoPE checkpoints under the existing official-v7 protocol."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import pickletools
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
RUN = BASE / 'outputs/runs/0924_motion_prope_no_latentact_bs256_20260923_185131'
SCORES = RUN / 'auto_eval/official_v7'
PAPER = BASE / 'outputs/shared_detector_eval/common70_world_matched_timestamp_fixed_official_v7_450k/report.json'
SOURCE = RUN / 'checkpoints/reconstruction_batch_sources'
SHARED = BASE / 'outputs/shared_detector_eval'
HANDS = ('both', 'left', 'right')
EXPECTED = {'both': (17569, 16914), 'left': (7903, 7658), 'right': (9666, 9256)}


def read(path):
    return json.loads(Path(path).read_text())


def signature(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def checkpoint_step(path):
    before = signature(path)
    with zipfile.ZipFile(path) as archive:
        data = archive.read(next(name for name in archive.namelist() if name.endswith('/data.pkl')))
    ops = iter(pickletools.genops(data))
    for op, value, _ in ops:
        if op.name == 'BINUNICODE' and value == 'global_step':
            next(ops)
            _, step, _ = next(ops)
            if signature(path) != before:
                raise ValueError(f'Checkpoint changed during inspection: {path}')
            return int(step)
    raise ValueError(f'No global_step in {path}')


def discover(args):
    paths = sorted((RUN/'checkpoints/recovery').glob('step*.ckpt'))
    paths += sorted((RUN/'checkpoints').glob('epoch*.ckpt'))
    paths += sorted(SOURCE.glob('step*.ckpt'))
    requested = {int(v) for v in args.steps.split(',')} if args.steps else None
    chosen = {}
    for path in paths:
        if path.is_symlink():
            continue
        try:
            step = checkpoint_step(path)
        except (zipfile.BadZipFile, EOFError, ValueError) as error:
            print(f'Skipping incomplete checkpoint {path.name}: {error}', flush=True)
            continue
        if requested is not None:
            if step not in requested:
                continue
        elif step <= 200000:
            continue
        if path.name.startswith('step') and int(path.stem[4:]) != step:
            raise ValueError(f'Filename/global_step mismatch: {path}')
        chosen.setdefault(step, path.resolve())
    if requested is not None and requested != set(chosen):
        raise ValueError(f'Requested checkpoints not found: {sorted(requested-set(chosen))}')
    if not chosen:
        raise ValueError('No selected checkpoints; default selection is saved checkpoints after 200k')
    return dict(sorted(chosen.items()))


def camera_native(step):
    directory = SCORES/f'step_{step}'
    camera = read(directory/'ours_common70.json')
    native = read(directory/'native_world_common70.json')
    assert camera['selection'] == 'common70'
    assert camera['completed_sequences'] == native['completed_sequences'] == 70
    assert len(set(camera['seqs'])) == 70 and camera['seqs'] == native['seqs']
    assert camera['gt_geometry_schema'] == 'hot3d_original_beta_corrected_left_shapedirs_v1'
    assert native['metric_target'] == 'hot3d_official_v7_joints'
    assert native['prediction_uses_time_varying_gt_extrinsics'] is False
    for row in camera['per_seq']:
        assert f'{RUN.name}__step{step:08d}__hot3d_common70' in row['prediction']
    return camera, native


def official_complete(step):
    try:
        camera_native(step)
        return True
    except (OSError, KeyError, ValueError, AssertionError):
        return False


def paper_complete(step, checkpoint):
    try:
        report = read(SCORES/f'step_{step}/paper_matched_world.json')
        staged = SOURCE/f'step{step:08d}.ckpt'
        assert report['completed_sequences'] == 70 and report['checkpoint'] == str(staged)
        assert report['prediction_uses_time_varying_gt_extrinsics'] is False
        assert report['coordinate_source'] == 'decoded_native_c0'
        for hand in HANDS:
            metric = report['scopes'][hand]
            assert metric['w_valid_hand_frames'] == metric['wa_valid_hand_frames'] == EXPECTED[hand][1]
        return True
    except (OSError, KeyError, ValueError, AssertionError):
        return False


def summary(chosen, require_all=True):
    reference = read(PAPER)
    baseline = camera_native(200000)[0]
    ready = []
    missing = []
    for step in sorted({50000, 104090, 200000, *chosen}):
        try:
            camera, native = camera_native(step)
            paper = read(SCORES/f'step_{step}/paper_matched_world.json')
            assert paper['seqs'] == camera['seqs'] == baseline['seqs'] == reference['seqs']
            assert paper['prediction_uses_time_varying_gt_extrinsics'] is False
            assert paper['coordinate_source'] == 'decoded_native_c0'
            assert paper['completed_sequences'] == 70
            if step in chosen:
                assert paper['checkpoint'] == str(SOURCE/f'step{step:08d}.ckpt')
            for row, old in zip(camera['per_seq'], baseline['per_seq']):
                assert row['seq'] == old['seq'] and row['protocol_valid_hand_frames'] == old['protocol_valid_hand_frames']
            for row, frozen in zip(paper['per_seq'], reference['per_seq']):
                assert str(row['seq']) == str(frozen['seq']) and row['mask_path'] == frozen['mask_path']
            for hand in HANDS:
                c = camera['aggregate'] if hand == 'both' else camera['per_hand'][hand]
                w = native['scopes'][hand]['ours_native_c0']
                p = paper['scopes'][hand]
                ref = reference['matched'][hand]['ghm_gt']
                assert c['valid_hand_frames'] == w['valid_hand_frames'] == EXPECTED[hand][0]
                assert p['w_valid_hand_frames'] == p['wa_valid_hand_frames'] == EXPECTED[hand][1]
                ready.append(dict(step=step, checkpoint=paper['checkpoint'], hand=hand,
                    valid_hand_frames=c['valid_hand_frames'], mpjpe=c['mpjpe_abs_mm'],
                    root=c['mpjpe_root_relative_mm'], pa=c['pa_mpjpe_mm'],
                    w=w['w_mpjpe_mm'], wa=w['wa_mpjpe_mm'],
                    paper_frames=p['w_valid_hand_frames'], paper_w=p['w_mpjpe_mm'], paper_wa=p['wa_mpjpe_mm'],
                    paper_w_delta=p['w_mpjpe_mm']-ref['w_mpjpe_mm'],
                    paper_wa_delta=p['wa_mpjpe_mm']-ref['wa_mpjpe_mm']))
        except (OSError, KeyError, ValueError, AssertionError) as error:
            ready = [row for row in ready if row['step'] != step]
            missing.append(step)
            print(f'Incomplete or invalid reports for step {step}: {error}', flush=True)
    if require_all and any(step in chosen for step in missing):
        raise RuntimeError(f'Batch not complete; pending selected steps: {[s for s in missing if s in chosen]}')
    if not ready:
        raise RuntimeError('No validated reports')
    lines = ['# PRoPE reconstruction: official v7 checkpoint comparison', '',
        'All errors are mm; lower is better. Same common70 clips and masks. W/WA use decoded native C0.', '',
        '| Step | MPJPE | Root | PA | Common70 W | Common70 WA | Paper W | Paper WA |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    both = [row for row in ready if row['hand'] == 'both']
    for row in both:
        lines.append(f"| {row['step']} | " + ' | '.join(f'{row[k]:.2f}' for k in ('mpjpe','root','pa','w','wa','paper_w','paper_wa')) + ' |')
    ref = reference['matched']['both']['ghm_gt']
    lines += ['', f"Paper 450k GT-camera reference on exactly 16,914 frames: W={ref['w_mpjpe_mm']:.2f}, WA={ref['wa_mpjpe_mm']:.2f}.", '',
        '## Lowest observed scores', '', '| Metric | Step | Error |', '|---|---:|---:|']
    for key in ('mpjpe','root','pa','paper_w','paper_wa'):
        row = min(both, key=lambda row: row[key])
        lines.append(f"| {key} | {row['step']} | {row[key]:.2f} |")
    lines += ['', '## Left and right hands', '',
        '| Step | Hand | MPJPE | Root | PA | Paper W | Paper WA | W minus paper 450k | WA minus paper 450k |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in ready:
        if row['hand'] != 'both':
            lines.append(f"| {row['step']} | {row['hand']} | " + ' | '.join(f'{row[k]:.2f}' for k in ('mpjpe','root','pa','paper_w','paper_wa','paper_w_delta','paper_wa_delta')) + ' |')
    if missing:
        lines += ['', f'Pending steps: {missing}.']
    SCORES.mkdir(parents=True, exist_ok=True)
    (SCORES/'batch_reconstruction_summary.md').write_text('\n'.join(lines)+'\n')
    (SCORES/'batch_reconstruction_summary.json').write_text(json.dumps(dict(rows=ready, pending_steps=missing), indent=2)+'\n')
    with (SCORES/'batch_reconstruction_summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ready[0]))
        writer.writeheader()
        writer.writerows(ready)
    print('\n'.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('dry-run','run','score-only','report'))
    parser.add_argument('--steps', help='Optional comma-separated global steps; default: all saved checkpoints after 200k')
    parser.add_argument('--gpu-ids', default=os.environ.get('EVAL_GPU_IDS', 'auto'))
    args = parser.parse_args()
    chosen = discover(args)
    for step, path in chosen.items():
        print(f'{step}: {path.name}; official={official_complete(step)}; paper_mask={paper_complete(step,path)}', flush=True)
    assert (RUN/'resolved_config.yaml').is_file() and PAPER.is_file()
    if args.action == 'dry-run':
        print(f'Preflight passed: {len(chosen)} checkpoints; regression; PRoPE=true; common70=17,569 hand frames; paper mask=16,914.', flush=True)
        return
    if args.action == 'run':
        SOURCE.mkdir(parents=True, exist_ok=True)
        manifest_path = SOURCE/'checkpoint_sources.json'
        manifest = read(manifest_path) if manifest_path.is_file() else {}
        for step, path in chosen.items():
            dest = SOURCE/f'step{step:08d}.ckpt'
            if dest.exists():
                if not os.path.samefile(dest,path):
                    raise RuntimeError(f'Staged checkpoint differs: {dest}')
            else:
                os.link(path,dest)
            manifest.setdefault(str(step), dict(original=signature(path), staged=str(dest)))
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
        command = [sys.executable, 'script/auto_eval_checkpoints.py', '--run-dir', str(RUN),
            '--checkpoint-dir', str(SOURCE), '--steps', ','.join(map(str,chosen)), '--once',
            '--exit-when-complete', '--stable-seconds', '0', '--gpu-ids', args.gpu_ids,
            '--ours-inference-mode', 'regression', '--official-v7-rescore']
        subprocess.run(command, cwd=ROOT, check=True)
    if args.action in ('run','score-only'):
        for step, path in chosen.items():
            if not official_complete(step):
                # Retry official scoring even if the checkpoint watcher already has a camera inference report.
                tag = f'{RUN.name}__step{step:08d}__hot3d_common70'
                subprocess.run([sys.executable, 'script/auto_eval_official_v7.py',
                    '--run-dir', str(RUN), '--run-name', RUN.name, '--step', str(step),
                    '--run-root', str(SHARED/'eval_out/shared_detector_runs'/tag/'hot3d/test'),
                    '--source-report', str(SHARED/'reports'/f'{tag}_ours_vs_handflow.json'),
                    '--python', sys.executable], cwd=ROOT, check=True)
            if not paper_complete(step,path):
                staged = SOURCE/f'step{step:08d}.ckpt'
                if not staged.is_file():
                    raise RuntimeError(f'Missing staged checkpoint: {staged}; use run once to stage selected checkpoints')
                subprocess.run([sys.executable, 'script/eval_metrics/score_0924_prope_50k_paper_world_mask.py',
                    '--step', str(step), '--checkpoint', str(staged)], cwd=ROOT, check=True)
    summary(chosen, require_all=args.action != 'report')


if __name__ == '__main__':
    main()
