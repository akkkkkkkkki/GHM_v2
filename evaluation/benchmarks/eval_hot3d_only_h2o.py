"""Evaluate frozen HOT3D-only checkpoints on the paper's H2O detector inputs."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
OUT = BASE / 'outputs/hot3d_only_h2o_reconstruction_20261109'
OLD = BASE / 'outputs/shared_detector_eval/h2o_ckpt_sweep_20260923'
FIELDS = ('mpjpe_abs_mm', 'mpjpe_root_relative_mm', 'pa_mpjpe_mm', 'cam_rte_percent', 'cam_accel_error_mps2')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare():
    from omegaconf import OmegaConf
    from script.eval_metrics.run_consistency_infill_common70 import checkpoint_step
    if (OUT / 'manifest.json').exists():
        return read(OUT / 'manifest.json')
    OUT.mkdir(parents=True, exist_ok=True)
    original = read(OLD / 'manifest.json')
    reference = read(original['reference_report'])
    assert len(original['seqs']) == 122
    assert reference['aggregate']['valid_hand_frames'] == 23179
    shutil.copy2(original['reference_report'], OUT / 'protocol_reference.json')
    inputs = []
    for seq in original['seqs']:
        src = Path(original['input_root']) / f'seq_{seq}/inputs/detector/sample.pt'
        dst = OUT / f'inputs/h2o/test/seq_{seq}/inputs/detector/sample.pt'
        dst.parent.mkdir(parents=True, exist_ok=True)
        digest = sha(src)
        if not dst.exists() or sha(dst) != digest:
            shutil.copy2(src, dst)
        assert sha(dst) == digest
        inputs.append({'seq': seq, 'source': str(src), 'path': str(dst), 'sha256': digest, 'size': dst.stat().st_size})
    hot_root = BASE / 'outputs/genhand_hot3d_ablation_20261107/runs'
    runs = {'A': hot_root/'1107_hot3d_regression_no_span_20261107_204019_832068',
            'B': hot_root/'1107_hot3d_regression_span_20261107_204019_832068',
            'C': hot_root/'1107_hot3d_dual_span_20261107_204019_832068',
            'Full': BASE/'outputs/genhand_full580_seed43_20261106/runs/1106_full_big_seed43_4gpu_580k_20261106_185228_816916'}
    candidates = []
    for arm, step in [('A',140000), ('B',140000), ('C',140000), ('A',150000), ('C',150000), ('Full',150000)]:
        run = runs[arm]
        src = run / ('checkpoints/matched_budget' if arm == 'Full' else 'checkpoints/recovery') / f'step{step:08d}.ckpt'
        assert checkpoint_step(src) == step
        cid = f'{arm}_{step//1000}k'
        frozen = OUT / 'frozen_runs' / cid
        ckpt = frozen / 'checkpoints' / src.name
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        if not ckpt.exists():
            os.link(src, ckpt)  # Both source and target are on global storage.
        config = frozen / 'resolved_config.yaml'
        shutil.copy2(run/'resolved_config.yaml', config)
        cfg = OmegaConf.load(config)
        assert not cfg.model.model_cfg.full_image_condition.enabled
        assert cfg.model.model_cfg.disable_kp2d_in_reconstruction
        assert not cfg.model.pipeline.model_cfg.denoiser.get('motion_camera_prope', False)
        candidates.append({'id': cid, 'arm': arm, 'step': step, 'seed': 43 if arm == 'Full' else 42,
            'checkpoint': str(ckpt), 'source_checkpoint': str(src), 'checkpoint_size': ckpt.stat().st_size,
            'checkpoint_mtime_ns': ckpt.stat().st_mtime_ns, 'config': str(config), 'config_sha256': sha(config),
            'training_modes': OmegaConf.to_container(cfg.model.model_cfg.get('train_modes', [])),
            'training_data': 'original_full_mix' if arm == 'Full' else 'HOT3D_only'})
    manifest = dict(original, output_root=str(OUT/'evaluation'), input_root=str(OUT/'inputs/h2o/test'),
        shared_output_root=str(OUT), reference_report=str(OUT/'protocol_reference.json'),
        reference_sha256=sha(OUT/'protocol_reference.json'), candidates=candidates,
        selection_note='Fixed available checkpoints, selected before H2O scoring. A/B/C all 140k; A/C/Full additionally 150k. B150k checkpoint was not mirrored although its HOT3D report exists. Full seed43, HOT arms seed42. No H2O adaptation or checkpoint selection.')
    manifest['input_signatures'] = inputs
    manifest['evaluation_mode'] = 'regression; unchanged detected-hand protocol; camera-space crop-camera translation'
    manifest['gt_note'] = 'GT comes from the byte-identical embedded sample tensors; gt_reference_root is historical provenance only.'
    (OUT/'evaluation').mkdir(exist_ok=True)
    write(OUT/'manifest.json', manifest)
    print(f'[prepared] {len(inputs)} byte-verified H2O inputs, {len(candidates)} pinned checkpoints', flush=True)
    return manifest


def summarize(manifest):
    rows = []
    ref = read(manifest['reference_report'])
    for c in manifest['candidates']:
        path = Path(manifest['output_root']) / c['id'] / 'report.json'
        if not path.is_file():
            continue
        report = read(path)
        assert report['seqs'] == ref['seqs']
        assert report['aggregate']['valid_hand_frames'] == 23179
        assert report['gt_geometry_schema'] == ref['gt_geometry_schema']
        assert report['protocol_mask'] == ref['protocol_mask']
        rows.append(dict(id=c['id'], step=c['step'], seed=c['seed'], aggregate=report['aggregate'], report=str(path)))
    lines = ['# HOT3D-only → H2O reconstruction', '', manifest['selection_note'], '',
        '122 frozen sequences; 23,179 valid hand frames; regression inference. Errors in mm, RTE in %, acceleration in m/s².', '',
        '| Model | Step | Seed | MPJPE | RA-MPJPE | PA-MPJPE | RTE | Accel |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| '+f"{row['id']} | {row['step']} | {row['seed']} | "+' | '.join(f"{row['aggregate'][f]:.4f}" for f in FIELDS)+' |')
    lines += ['', '140k rows compare the three HOT3D-only recipes. At 150k, C versus Full has matched updates and 4×32 batch but different training seeds; do not attribute all differences solely to data scale.', '', f'Complete: {len(rows)}/{len(manifest["candidates"])}.']
    (OUT/'comparison.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    write(OUT/'comparison.json', {'rows': rows, 'complete': len(rows)==len(manifest['candidates']), 'protocol': manifest['evaluation_mode']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--worker')
    parser.add_argument('--gpus', default='0,1,2,3,4,5')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--cpu-threads', type=int, default=8)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    manifest = prepare()
    if args.prepare_only:
        return
    manifest['device'] = args.device
    manifest['cpu_threads'] = args.cpu_threads
    if args.worker:
        from script.eval_metrics.sweep_h2o_checkpoints import worker
        worker(manifest, args.worker)
        return
    if args.summarize_only:
        summarize(manifest)
        return
    write(OUT/'manifest.json', manifest)
    for row in manifest['input_signatures']:
        assert sha(row['path']) == row['sha256'], row['path']
    gpu_ids = args.gpus.split(',')
    assert len(gpu_ids) >= len(manifest['candidates']) and len(set(gpu_ids)) == len(gpu_ids)
    jobs = []
    def run(candidate, gpu):
        log_path = OUT / (candidate['id']+'.log')
        threads = str(args.cpu_threads if args.device == 'cpu' else 2)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if args.device == 'cpu' else gpu,
                   OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS='1',
                   PYTHONUTF8='1', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        command = [sys.executable, '-u', '-m', 'script.eval_metrics.eval_hot3d_only_h2o', '--worker', candidate['id'],
                   '--device', args.device, '--cpu-threads', str(args.cpu_threads)]
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace', bufsize=1)
        with log_path.open('a', encoding='utf-8') as log:
            for line in process.stdout:
                log.write(line); log.flush()
                print(f"[{candidate['id']}] {line}", end='', flush=True)
        return {'candidate': candidate['id'], 'returncode': process.wait(), 'device': args.device,
                'cpu_threads': args.cpu_threads, 'gpu': gpu if args.device == 'cuda' else None, 'log': str(log_path)}
    with ThreadPoolExecutor(max_workers=len(manifest['candidates'])) as pool:
        futures = [pool.submit(run, c, g) for c,g in zip(manifest['candidates'], gpu_ids)]
        for future in futures:
            jobs.append(future.result())
            write(OUT/'status.json', jobs)
    summarize(manifest)
    if any(j['returncode'] for j in jobs):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
