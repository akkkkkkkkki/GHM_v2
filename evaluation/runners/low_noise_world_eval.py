"""Native-C0 W/WA for one saved training checkpoint, with camera replay validation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import torch
from omegaconf import OmegaConf
from demo.common import instantiate_model, load_pt, prepare_demo_sample, move_to_device
from dataset.camera_geometry import camera_image_hw
from script.low_noise_b_eval import predictions, geometry, score, atomic_json
from script.eval_metrics.direct_regression import infer_text
from script.eval_metrics.h5_sample import load_eval_sample
from script.eval_metrics.c0_rollout_metrics import camera_points_to_c0, prediction_rollout_features
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.model_metrics import valid_hand_mask, masked_world_mpjpe_metrics_mm
from script.eval_metrics.make_camera_source_w_report import aggregate_rows

PAPER = ROOT.parent / 'outputs/shared_detector_eval/common70_world_matched_timestamp_fixed_official_v7_450k/report.json'
VARIANTS = ('regression', 'ddim2', 'regression_ensemble2')


def metric_scopes(points, target, mask):
    assert points.shape == target.shape
    assert torch.isfinite(points[mask]).all() and torch.isfinite(target[mask]).all()
    result = {}
    for hand, index in (('both', None), ('left', 0), ('right', 1)):
        selected = mask.clone()
        if index is not None:
            selected[:, 1 - index] = False
        result[hand] = masked_world_mpjpe_metrics_mm(points, target, selected)
    return result


def summarize(rows):
    result = {}
    for variant in VARIANTS:
        part = [r for r in rows if r['variant'] == variant]
        result[variant] = {
            scope: {hand: aggregate_rows([r[scope][hand] for r in part])
                    for hand in ('both', 'left', 'right')}
            for scope in ('common70', 'paper_mask')}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    case = args.run_dir.resolve()
    ckpt = args.checkpoint.resolve()
    assert args.step > 0
    cfg = OmegaConf.load(case / 'resolved_config.yaml')
    OmegaConf.resolve(cfg)
    ecfg = cfg.val.reconstruction_eval
    paths = sorted(Path(ecfg.common70_source).glob('seq_*/inputs/detector/sample.pt'))
    assert len(paths) == 70 and ckpt.is_file()
    paper = json.loads(PAPER.read_text())
    paper_rows = {int(r['seq']): r for r in paper['per_seq']}
    assert {int(p.parents[2].name.split('_')[1]) for p in paths} == set(paper_rows)
    assert sum(r['common_hand_frames'] for r in paper_rows.values()) == 16914
    reference = json.loads((case / 'reconstruction_eval' / f'common70_step{args.step:06d}.json').read_text())
    assert reference['complete'] and reference['step'] == args.step
    refs = {(int(r['seq']), r['variant']): r for r in reference['rows']}
    for r in paper_rows.values():
        assert hashlib.sha256(Path(r['mask_path']).read_bytes()).hexdigest() == r['mask_sha256']
    print(json.dumps({'preflight': 'passed', 'step': args.step, 'checkpoint': str(ckpt),
                      'clips': len(paths), 'paper_frames': 16914, 'seed': 17, 'cfg': 1,
                      'native_c0': True, 'memory_cap_GiB': 10}), flush=True)
    if args.dry_run:
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(42)
    device = torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction(10 * 1024 ** 3 / torch.cuda.get_device_properties(device).total_memory, device)
    model, incompatible = instantiate_model(cfg, ckpt, device)
    # Training intentionally omits frozen encoders and MANO assets. The same
    # constructor restores these from local assets; all learned keys must load.
    ignored = tuple(model._ignored_checkpoint_prefixes())
    unexpected_missing = [k for k in incompatible['missing_keys'] if not k.startswith(ignored)]
    assert not unexpected_missing and not incompatible['unexpected_keys'], {
        'missing_learned_keys': unexpected_missing, 'unexpected_keys': incompatible['unexpected_keys']}
    print('Loaded all learned weights; frozen assets restored from local files', flush=True)
    destination = case / 'reconstruction_eval' / 'world_details' / f'step{args.step:06d}'
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    replay_max = 0.0
    selected_paths = paths[:args.limit] if args.limit else paths
    with torch.inference_mode(), torch.autocast('cuda', enabled=False):
        for i, path in enumerate(selected_paths, 1):
            seq = int(path.parents[2].name.split('_')[1])
            raw = load_pt(path)
            raw['camera_image_hw'] = camera_image_hw(raw)
            batch = move_to_device(prepare_demo_sample(raw, infer_text(raw, None), 'reconstruction'), device)
            batch = model._prepare_eval_batch(batch, 'reconstruction', mode=None)
            gtpath = Path(ecfg.common70_gt_root) / f'seq_{seq}.h5'
            gt_sample = load_eval_sample(gtpath)
            payload = load_pt(Path(ecfg.common70_geometry_cache) / f'seq_{seq}.pt')
            assert payload['schema'] == 'hot3d_original_beta_corrected_left_shapedirs_v1'
            assert payload['source_h5'] == str(gtpath) and payload['source_mtime_ns'] == gtpath.stat().st_mtime_ns
            gt = torch.as_tensor(payload['joints']).float().cpu()
            if gt.ndim == 5:
                gt = gt[0]
            length = int(batch['L'])
            assert len(gt) == length
            extrinsics = torch.as_tensor(gt_sample['T_w2c_raw']).float().cpu()
            if extrinsics.ndim == 3:
                extrinsics = extrinsics.unsqueeze(0)
            target = camera_points_to_c0(gt.unsqueeze(0), extrinsics)[0]
            protocol = valid_hand_mask(gt_sample, raw['bbx_xys'], length).cpu()
            pr = paper_rows[seq]
            with np.load(pr['mask_path'], allow_pickle=False) as archive:
                mask = torch.from_numpy(archive['common_valid'].copy()).bool()
                frozen_protocol = torch.from_numpy(archive['protocol_valid'].copy()).bool()
            assert torch.equal(protocol, frozen_protocol)
            assert mask.shape == protocol.shape and torch.all(mask <= protocol)
            assert int(mask.sum()) == pr['common_hand_frames']
            for name, out in predictions(model, batch).items():
                cam = score(geometry(model, out, batch)[0].cpu(), gt, protocol)
                ref = refs[seq, name]
                assert cam['n'] == ref['n']
                delta = max(abs(cam[k] - ref[k]) for k in ('abs_mm', 'root_mm', 'pa_mm', 'wrist_mm'))
                replay_max = max(replay_max, delta)
                assert delta < .01, (seq, name, 'camera replay mismatch', delta)
                # Decode native C0 directly. No per-frame GT extrinsics or GT orientation enters this prediction.
                decode = model.endecoder.decode(out['pred_x_start'].float())
                features, sources = prediction_rollout_features({'decode_dict': decode}, {}, device, 'pred')
                assert 'transl_c0' in features
                native = model.endecoder.mano_forward(hand_pose=features['hand_pose'], betas=features['betas'],
                    global_orient=features['global_orient_c0'], transl=features['transl_c0'])
                points = canonicalize_mano21_joints(native['joints'][0], native['verts'][0]).cpu()
                rows.append(dict(seq=seq, variant=name, camera=cam, camera_replay_max_error_mm=delta,
                    feature_sources=sources, common70=metric_scopes(points, target, protocol),
                    paper_mask=metric_scopes(points, target, mask)))
            report = dict(checkpoint=str(ckpt), step=args.step, complete=False,
                completed_sequences=i, expected_sequences=70, diagnostic_only=True, seed=17, cfg=1, eta=0,
                coordinate_source='decoded_native_c0', prediction_uses_time_varying_gt_extrinsics=False,
                paper_reference=str(PAPER), camera_replay_max_error_mm=replay_max,
                summary=summarize(rows), rows=rows)
            atomic_json(destination / 'progress.json', report)
            print(json.dumps({'step': args.step, 'completed': i, 'total': len(selected_paths),
                'camera_replay_max_mm': replay_max, 'gpu_peak_GiB': torch.cuda.max_memory_reserved()/1024**3}), flush=True)
            del batch
    if not args.limit:
        for metrics in report['summary'].values():
            for key in ('w_valid_hand_frames', 'wa_valid_hand_frames'):
                assert metrics['common70']['both'][key] == 17569
                assert metrics['paper_mask']['both'][key] == 16914
        report['complete'] = True
        report['evaluation_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        report['training_provenance'] = str(case / 'training_provenance.json')
        versions = list((case / 'tb_logs').glob('version_*'))
        assert len(versions) == 1, ('Ambiguous TensorBoard run', versions)
        from torch.utils.tensorboard import SummaryWriter
        with SummaryWriter(str(versions[0]), filename_suffix='.world_eval') as writer:
            for variant, scopes in report['summary'].items():
                for scope, hands in scopes.items():
                    for hand, metrics in hands.items():
                        for metric in ('w_mpjpe_mm', 'wa_mpjpe_mm'):
                            value = metrics[metric]
                            if value is not None:
                                writer.add_scalar(f'world_recon/{scope}/{variant}/{hand}/{metric}', value, args.step)
            writer.flush()
        atomic_json(case / 'reconstruction_eval' / f'world_step{args.step:06d}.json', report)
    print('COMPLETE ' + json.dumps(report['summary']), flush=True)


if __name__ == '__main__':
    main()
