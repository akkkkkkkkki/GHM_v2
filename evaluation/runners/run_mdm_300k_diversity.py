#!/usr/bin/env python3
"""Add trained Hand-MDM 300k to the existing 380k/LatentAct K=5 batch.

Only MDM is sampled (seeds 0..4, CFG=1, native DDPM1000, future GT wrist).
Existing GenHand and LatentAct prediction paths are reused without generation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.run_generation_diversity import BASE, validate_entries

MDM = ROOT.parent / 'motion-diffusion-model'
METHOD = 'hand_mdm_300k_wrist_cfg1_ddpm1000'
SEEDS = list(range(5))


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_entries(base_entries, records, output):
    validate_entries(base_entries, [r['condition_id'] for r in records], SEEDS)
    templates = {e['condition_id']: e for e in base_entries if e['method'] == 'ours_wrist_cfg1_ddim5' and e['rollout_id'] == 'seed_0'}
    added = []
    for seed in SEEDS:
        for record in sorted(records, key=lambda r: int(r['seq_id'])):
            entry = copy.deepcopy(templates[record['condition_id']])
            entry.update(method=METHOD, adapter='mdm_pt', rollout_id=f'seed_{seed}',
                         prediction_path=str(output/'generation'/f'seed_{seed}'/f"{record['condition_id']}.pt"))
            entry['options'].pop('metadata_path', None)
            entry['options']['gt_source'] = 'h5'
            added.append(entry)
    return added


def validate_prediction(entry, checkpoint):
    import h5py
    import torch
    path = Path(entry['prediction_path'])
    payload = torch.load(path, map_location='cpu', weights_only=False)
    expected = dict(seed=int(entry['rollout_id'].split('_')[-1]), guidance_scale=1.0,
                    use_wrist_condition=True, wrist_condition_source='gt_normalized_2d_root_future',
                    coordinate_frame='fixed_first_camera_c0', scene_policy='fixed_first_frame_rgb_xyz_for_all_chunks')
    if any(payload.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Incompatible sampling metadata: {path}')
    if Path(payload['checkpoint']).resolve() != checkpoint or Path(payload['source_path']).resolve() != Path(entry['gt_h5']).resolve():
        raise ValueError(f'Wrong checkpoint/condition: {path}')
    with h5py.File(entry['gt_h5']) as handle:
        frames = handle['mano_params_c/pose'].shape[0]
    if payload['rollout_total_frames'] != frames or payload['mano_params_c0']['pose'].shape[1] != frames:
        raise ValueError(f'Incomplete full-action rollout: {path}')
    if not all(torch.isfinite(v).all() for v in payload['mano_params_c0'].values()):
        raise ValueError(f'Nonfinite MDM output: {path}')


def command_for(entry, args):
    h5 = Path(entry['gt_h5'])
    return [args.python, '-m', 'sample.sample_hand_mdm', '--checkpoint', str(args.checkpoint),
            '--data-root', str(h5.parents[2]), '--dataset', h5.parents[1].name, '--split', h5.parent.name,
            '--h5-path', str(h5), '--stats-path', str(args.stats_path), '--guidance-scale', '1',
            '--seed', entry['rollout_id'].split('_')[-1], '--device', 'cuda:0',
            '--output', entry['prediction_path']]


def execute(command, cwd, env, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w') as handle:
        handle.write(shlex.join(command)+'\n')
        handle.flush()
        process = subprocess.run(command, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f'Command failed ({process.returncode}); see {log}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-dir', type=Path, default=BASE/'diversity_step00380000_k5_wrist_and_no_wrist')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--checkpoint', type=Path, default=MDM/'checkpoints/hand_mdm_ego_holoassist_bf16_8gpu/model000300000.pt')
    p.add_argument('--stats-path', type=Path, default=MDM/'checkpoints/hand_mdm_ego_holoassist_8gpu/hand_mdm_stats.json')
    p.add_argument('--python', default=os.environ.get('PYTHON', '/root/miniconda3/envs/genmo/bin/python'))
    p.add_argument('--gpu-ids', default=os.environ.get('GPU_IDS', '0'))
    p.add_argument('--stage', choices=['all', 'generate', 'evaluate'], default='all')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args(argv)
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    args.output_dir = args.output_dir or args.base_dir/'with_mdm300k_k5'
    gpus = [v.strip() for v in args.gpu_ids.split(',') if v.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError('Provide distinct GPU ids')
    base_path = args.base_dir/'comparison_manifest.json'
    base = read(base_path)
    selection_path = args.base_dir/'matched_selection.json'
    records = read(selection_path)['records']
    config = read(args.base_dir/'run_config.json')
    if config['seeds'] != SEEDS or Path(config['checkpoint']).name != 'step00380000.ckpt':
        raise ValueError('Expected existing 380k seeds 0..4 evaluation')
    added = prepare_entries(base['entries'], records, args.output_dir)
    missing = [str(path) for path in [Path(args.python), args.checkpoint, args.stats_path]
               if not path.is_file()]
    missing += [e['prediction_path'] for e in base['entries'] if not Path(e['prediction_path']).is_file()]
    missing += sorted({e['gt_h5'] for e in base['entries'] if not Path(e['gt_h5']).is_file()})
    print(f"Reuse {len(base['entries'])} predictions; generate {len(added)} MDM predictions: {len(records)} actions x seeds 0..4.")
    print('MDM 300k: CFG=1, native DDPM1000, MANO0 + text + first RGB/XYZ + future GT 2D wrist; GPU FP32.')
    print('Metrics: 120 progress frames, right hand; mean/best error, GO mean, all 10 diversity pairs. Conditions differ between methods.')
    if missing:
        print('Missing prerequisites:\n'+'\n'.join(missing[:20]))
        if not args.dry_run:
            raise FileNotFoundError('Restore the original training stats or pass --stats-path to that same file. Do not substitute six-dataset stats.')
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    destination = args.output_dir
    manifest = destination/'comparison_manifest.json'
    metrics = destination/'metrics'
    go_report = destination/'go_mean/report_with_go.json'
    post = [
        ('metrics', [args.python, str(ROOT/'hand_eval/scripts/evaluate_generation.py'), '--manifest', str(manifest),
                     '--output-dir', str(metrics), '--protocol', 'full_sequence', '--resample-frames', '120',
                     '--best-of', '5', '--aggregate-hands', 'right', '--no-plots']),
        ('go_mean', [args.python, str(ROOT/'script/compute_generation_go_mean.py'), '--manifest', str(manifest),
                     '--report', str(metrics/'report.json'), '--output-dir', str(go_report.parent)]),
        ('summary', [args.python, str(ROOT/'script/summarize_generation_diversity.py'), '--report', str(go_report),
                     '--selection', str(selection_path), '--output-dir', str(destination), '--run-config', str(destination/'run_config.json')]),
    ]
    if args.dry_run:
        if args.stage in ['all','generate']:
            print(f'GPU_IDS={gpus}; one sequential worker per GPU, resumable artifacts checked before reuse.')
            print(shlex.join(command_for(added[0], args)))
            print(f'... {len(added)} jobs; seed=1234 from the old MDM evaluation is not reused.')
        if args.stage in ['all','evaluate']:
            for _, command in post:
                print(shlex.join(command))
        print('Planned output:', destination/'summary.md')
        return
    import torch
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    train = checkpoint['args']
    if checkpoint['step'] != 300000 or not train.get('use_wrist') or train.get('diffusion_steps') != 1000:
        raise ValueError('Expected the wrist-conditioned 300k, DDPM1000 checkpoint')
    stats = read(args.stats_path)
    normal = stats.get('global', stats)
    for key in ['mean', 'std']:
        tensor = torch.tensor(normal[key])
        if not torch.isfinite(tensor).all() or (key == 'std' and not (tensor > 0).all()):
            raise ValueError(f'Invalid normalization {key}')
    del checkpoint
    settings = {**config, 'mdm': {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': digest(args.checkpoint),
                 'stats_path': str(args.stats_path), 'stats_sha256': digest(args.stats_path), 'method': METHOD,
                 'seeds': SEEDS, 'cfg': 1, 'sampler': 'DDPM1000', 'device': 'GPU FP32',
                 'conditioning': 'MANO0 + text + first RGB/XYZ + future GT 2D wrist'},
                 'base_manifest_sha256': digest(base_path)}
    saved_settings = destination/'run_config.json'
    if saved_settings.exists() and read(saved_settings) != settings:
        raise ValueError('Settings changed; use a new --output-dir')
    if not saved_settings.exists() and destination.exists() and any(destination.iterdir()):
        raise ValueError('Output directory is nonempty without run provenance; use a new --output-dir')
    write(saved_settings, settings)
    if args.stage in ['all', 'generate']:
        def worker(gpu, jobs):
            for index, entry in enumerate(jobs, 1):
                path = Path(entry['prediction_path'])
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    # Atomically promote complete outputs so interrupted sampling can resume.
                    pending = {**entry, 'prediction_path': str(path.with_suffix('.pending.pt'))}
                    command = command_for(pending, args)
                    execute(command, MDM, {**env, 'CUDA_VISIBLE_DEVICES': gpu},
                            destination/'logs'/f"mdm_{entry['rollout_id']}_{entry['condition_id']}.log")
                    validate_prediction(pending, args.checkpoint)
                    Path(pending['prediction_path']).replace(path)
                validate_prediction(entry, args.checkpoint)
                print(f"GPU {gpu} {index}/{len(jobs)} {entry['rollout_id']} {entry['condition_id']} ready", flush=True)
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures = [pool.submit(worker, gpu, added[i::len(gpus)]) for i, gpu in enumerate(gpus)]
            for future in futures:
                future.result()
    if args.stage in ['all', 'evaluate']:
        for entry in added:
            validate_prediction(entry, args.checkpoint)
        combined = base['entries'] + added
        counts = Counter((e['method'], e['condition_id']) for e in combined)
        if len(counts) != 4*len(records) or set(counts.values()) != {5}:
            raise ValueError('Require four methods with K=5 on the identical action set')
        write(manifest, {**base, 'entries': combined, 'audit': settings})
        for name, command in post:
            print(f'Running {name}; log: {destination / "logs" / (name+".log")}', flush=True)
            execute(command, ROOT, env, destination/'logs'/f'{name}.log')
        print('Summary:', destination/'summary.md')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        sys.exit(f'ERROR: {error}')
