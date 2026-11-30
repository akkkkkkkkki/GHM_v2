"""Matched HOT3D A/B/C artificial gaps, official-v7 GT, regression inference.

The manifest is prediction-independent. Each eligible clip/hand has the same
centre for nested 15/30/60-frame gaps. Only that hand is hidden in each trial.
Camera orientation + native C0 translation is used for EVERY condition, including
the clean control: a crop-camera decoder cannot use a held-out detector box.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
SCHEMA = "hot3d_fixed_gap_abc_official_v7_v1"
LENGTHS = (15, 30, 60)
ARMS = {"A": "regression_no_span", "B": "regression_span", "C": "dual_span"}
RUNS = BASE / "outputs/genhand_hot3d_ablation_20261107/runs"
SOURCE = BASE / "gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world"
V7 = BASE / "gen_hand_offline_data/gen_hand/mano_hand_transl_v7/hot3d/test"
FRONTEND = BASE / "outputs/shared_detector_eval/eval_out/shared_detector_frontend/shared_hawor_yolo_v2_direct_rgb/hot3d/test"
OUTPUT = BASE / "outputs/hot3d_fixed_gap_ablation_20261108"
METRICS = ("mpjpe_abs_mm", "pa_mpjpe_mm", "mpjpe_root_relative_mm", "wrist_l2_mm")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def identity(path):
    path = Path(path)
    st = path.stat()
    return {"path": str(path.absolute()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def load_pt(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError as exc:
        if "mmap" not in str(exc):
            raise
        return torch.load(path, map_location="cpu", weights_only=False)


def mask_hash(mask):
    return hashlib.sha256(mask.cpu().bool().numpy().tobytes()).hexdigest()


def choose_segments(eligible, seq, seed, context=5):
    """One nested family per hand; require all 60 hidden frames and anchors valid."""
    import torch
    eligible = torch.as_tensor(eligible, dtype=torch.bool)
    require(eligible.ndim == 2 and eligible.shape[1] == 2, "Expected (L,2) eligibility")
    families, excluded = [], []
    for hand in range(2):
        starts = [start for start in range(context, len(eligible) - 60 - context + 1)
                  if bool(eligible[start-context:start+60+context, hand].all())]
        if not starts:
            excluded.append({"seq": seq, "hand": hand, "reason": "no_60_frame_observed_valid_gap_with_context"})
            continue
        index = int(hashlib.sha256(f"{seed}:{seq}:{hand}".encode()).hexdigest(), 16) % len(starts)
        start60 = starts[index]
        families.append({"hand": hand, "candidate_count": len(starts), "segments": [
            {"gap": n, "start": start60 + (60-n)//2, "end": start60 + (60-n)//2+n}
            for n in LENGTHS]})
    return families, excluded


def protocol_masks(eligible, family, segment):
    import torch
    eligible = torch.as_tensor(eligible).bool()
    missing = torch.zeros_like(eligible)
    missing[segment["start"]:segment["end"], family["hand"]] = True
    require(int(missing.sum()) == segment["gap"] and bool(eligible[missing].all()), "Invalid frozen gap")
    same_hand = torch.zeros_like(eligible)
    same_hand[:, family["hand"]] = eligible[:, family["hand"]]
    return missing, {"missing": missing, "visible": same_hand & ~missing, "all": same_hand}


def build_manifest(args):
    import h5py
    import torch
    from script.eval_metrics.eval_hot3d_common70 import discover_common_clips
    from script.eval_metrics.shared_detector_protocol import load_overlay

    clips = discover_common_clips(args.source_root)
    rows, excluded = [], []
    for clip in clips:
        gt_path = args.v7_root / clip.path.name
        front = args.frontend_root / f"seq_{clip.seq}" / "hamer_detector.pt"
        box = args.frontend_root / f"seq_{clip.seq}" / "bbox_overlay.h5"
        with h5py.File(gt_path) as gt, h5py.File(clip.path) as src:
            require(int(gt.attrs['length']) == clip.length, f"GT length mismatch: {clip.seq}")
            require(gt.attrs.get('hot3d_left_gt_convention') == 'original_beta_corrected_left_shapedirs', "Need official-v7 GT")
            require(str(gt['meta'].attrs['hot3d_sequence_id']) == str(src['meta'].attrs['hot3d_sequence_id']), "Recording mismatch")
            for key in ('meta/raw_frame_ids', 'meta/raw_dataset_idxs'):
                if key in gt and key in src:
                    require((gt[key][...] == src[key][...]).all(), f"Frame alignment mismatch: {clip.seq}")
            valid = torch.from_numpy(gt['mask/hand_valid_mask'][...]).bool()
            # The camera condition must be the same trajectory as the scoring target.
            require(torch.allclose(torch.from_numpy(gt['T_w2c_raw'][...]), torch.from_numpy(src['T_w2c_raw'][...]), atol=1e-5, rtol=1e-5), f"Camera mismatch: {clip.seq}")
        bbox, bbox_mask = load_overlay(box)
        frontend = load_pt(front)
        features = torch.as_tensor(frontend['f_imgseq'])[:clip.length]
        feature_mask = torch.as_tensor(frontend['has_f_imgseq_mask']).bool()[:clip.length]
        require(bbox_mask.shape == valid.shape == feature_mask.shape, "Frontend mask shape mismatch")
        observed = bbox_mask & feature_mask & torch.isfinite(bbox).all(-1) & (bbox[..., 2] > 0)
        require(bool(torch.isfinite(features[observed]).all()), f"Nonfinite observed feature: {clip.seq}")
        eligible = valid & observed
        families, skips = choose_segments(eligible, clip.seq, args.seed, args.context)
        excluded.extend(skips)
        rows.append({"seq": clip.seq, "length": clip.length, "source_h5": str(clip.path), "gt_h5": str(gt_path),
                     "frontend": str(front), "bbox_overlay": str(box), "families": families,
                     "eligible": eligible.tolist(), "observed": observed.tolist(),
                     "observed_hash": mask_hash(observed),
                     "source_identity": [identity(p) for p in (clip.path, gt_path, front, box)]})
    count = sum(len(row['families']) for row in rows)
    require(count > 0, "No eligible gaps")
    manifest = {"schema": SCHEMA, "seed": args.seed, "context_frames": args.context, "gap_lengths": list(LENGTHS),
                "selection": "common70; eligible clip-hands require an observed, GT-valid 60-frame segment plus context",
                "common70_clips": len(rows), "eligible_clips": sum(bool(r['families']) for r in rows),
                "families_per_gap_length": count, "excluded_hands": excluded, "sequences": rows,
                "conditions": "Hide the target hand's crop features, bbox/CLIFF and wrist; other hand, source-frame-0 scene and camera trajectory retained. No GT MANO0, text or GT keypoints.",
                "decode": "predicted camera orientation/local pose/shape + native predicted C0 translation mapped by known camera extrinsics; same decoder for clean and missing conditions; no bbox decoder, GT pose, interpolation or diffusion sampling",
                "metrics": "official-v7 corrected-left GT; score fixed missing/visible/all supported frames of the target hand; all requested predictions must be finite"}
    manifest['sha256'] = digest(manifest)
    return manifest


def validate_manifest(manifest):
    expected = manifest['sha256']
    require(digest({k: v for k, v in manifest.items() if k != 'sha256'}) == expected, "Manifest content changed")
    require(manifest['schema'] == SCHEMA, "Wrong manifest schema")
    for row in manifest['sequences']:
        for saved in row['source_identity']:
            require(identity(saved['path']) == saved, f"Frozen source changed: {saved['path']}")


def controlled_sample(raw, bbox, features, observed, missing):
    """Clear values as well as existence flags; never mutate the input/GT object."""
    import torch
    from demo.common import normalize_sample_inplace
    sample = copy.deepcopy(raw)
    normalize_sample_inplace(sample)
    length = int(sample['length'])
    keep = observed.bool() & ~missing.bool()
    sample['f_imgseq'] = features[:length].float().clone()
    sample['bbx_xys'] = bbox[:length].float().clone()
    sample['f_imgseq'][~keep] = 0
    sample['bbx_xys'][~keep] = 0
    mask = sample.setdefault('mask', {})
    mask['has_bbx_mask'] = keep.clone()
    mask['has_f_imgseq_mask'] = keep.clone()
    # GT/source validity is used only by the independent scorer.
    mask['hand_valid_mask'] = torch.ones(length, 2, dtype=torch.bool)
    sample['kp2d'] = torch.zeros(length, 2, 21, 3)
    sample['wrist'] = torch.full((length, 2, 2), float('nan'))
    mask['has_wrist_mask'] = torch.zeros(length, 2, dtype=torch.bool)
    for key in ('mano_params_c', 'mano_params_w'):
        sample[key] = {k: torch.zeros_like(torch.as_tensor(v)) for k, v in sample[key].items()}
    for key in ('joints_3d_c', 'joints_3d_w'):
        if key in sample:
            sample[key] = torch.zeros_like(torch.as_tensor(sample[key]))
    for key in ('cond_kp2d', 'encoded_text', 'f_text', 'text_options', 'imgseq', 'full_imgseq', 'full_imgseq_features', 'mano0'):
        sample.pop(key, None)
    sample.pop('condition_mask', None)
    mask['has_mano'] = False
    mask['has_mano0_mask'] = torch.zeros(2, dtype=torch.bool)
    mask['mano0_valid_mask'] = torch.zeros(2, dtype=torch.bool)
    mask['has_text'] = False
    sample['has_text'] = torch.tensor(False)
    sample['caption'] = ['']
    sample['mode'] = 'reconstruction'
    return sample


def c0_translation_to_camera(transl_c0, extrinsics):
    import torch
    relative = extrinsics @ torch.linalg.inv(extrinsics[0])
    return torch.einsum('lij,lhj->lhi', relative[:, :3, :3], transl_c0) + relative[:, None, :3, 3]


def infer_joints(model, sample, expected_observed, device):
    import torch
    from demo.common import prepare_demo_sample, move_to_device
    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
    batch = move_to_device(prepare_demo_sample(sample, text='', mode='reconstruction'), device)
    with torch.inference_mode():
        model.prepare_batch(batch, mode=None)
        batch = model.create_condition_mask(batch, cond_mask_cfg=model.model_cfg.get('condition_mask', {}), mode=None, train=False)
        cm = batch['condition_mask']
        require(torch.equal(cm['has_f_imgseq_input_mask'][0].cpu(), expected_observed), "Model input support drift")
        require(not bool(cm['has_cliffcam_input_mask'][0].cpu()[~expected_observed].any()), "Hidden CLIFF input leaked")
        for key in ('mano0_input_mask', 'mano0_valid'):
            require(batch.get(key) is None or not bool(batch[key].any()), "MANO0 must be disabled")
        require(not bool(cm['has_wrist_input_mask'].any()), 'GT wrist must be disabled')
        output = model.pipeline.diffusion.forward_regression_test(batch)
        decoded = model.endecoder.decode(output['pred_x_start'])
        translation = c0_translation_to_camera(decoded['transl_c0'][0], batch['T_w2c_raw'][0]).unsqueeze(0)
        geom = model.endecoder.mano_forward(hand_pose=decoded['hand_pose'], betas=decoded['betas'],
                                          global_orient=decoded['global_orient_c'], transl=translation)
        joints = canonicalize_mano21_joints(geom['joints'][0].float().cpu(), geom['verts'][0].float().cpu())
    return joints


def score(pred, gt, mask):
    import torch
    from script.eval_metrics.model_metrics import masked_mean_l2_mm, masked_pa_mpjpe_mm, root_relative
    require(pred.shape == gt.shape and pred.shape[:2] == mask.shape, 'Prediction/GT/mask shape mismatch')
    count = int(mask.sum())
    require(count > 0, 'Empty scoring scope')
    require(bool(torch.isfinite(gt[mask]).all()), 'Nonfinite GT in frozen scope')
    require(bool(torch.isfinite(pred[mask]).all()), 'Nonfinite prediction: refusing to drop difficult frames')
    return {'hand_frames': count, 'mpjpe_abs_mm': masked_mean_l2_mm(pred, gt, mask),
            'pa_mpjpe_mm': masked_pa_mpjpe_mm(pred, gt, mask),
            'mpjpe_root_relative_mm': masked_mean_l2_mm(root_relative(pred), root_relative(gt), mask),
            'wrist_l2_mm': masked_mean_l2_mm(pred[:, :, 0], gt[:, :, 0], mask)}


def aggregate(rows):
    count = sum(r['hand_frames'] for r in rows)
    require(count > 0, 'No scores to aggregate')
    return {'hand_frames': count, 'cases': len(rows), **{
        k: sum(r[k]*r['hand_frames'] for r in rows)/count for k in METRICS}}


def model_spec(args, arm):
    import yaml
    from script.eval_metrics.run_consistency_infill_common70 import checkpoint_step
    # The current live H100 run is selected by the registry, never newest-dir heuristics.
    registry = read(ROOT / 'conf/experiment_tracking_20261107.json')
    group = next(g for g in registry['tracked_groups'] if g.get('experiment') == f'1107_hot3d_{ARMS[arm]}')
    run = args.runs_root / group['active_run_name']
    config = run / 'resolved_config.yaml'
    ckpt = run / f'checkpoints/matched_budget/step{args.step:08d}.ckpt'
    require(ckpt.is_file(), f'Need a persistent matched-step checkpoint: {ckpt}')
    require(checkpoint_step(ckpt) == args.step, f'Checkpoint step mismatch: {ckpt}')
    cfg = yaml.safe_load(config.read_text())
    expected_modes = ['regression', 'diffusion'] if arm == 'C' else ['regression']
    require(cfg['model']['model_cfg']['train_modes'] == expected_modes, 'Wrong training modes')
    spans = cfg['model']['model_cfg']['condition_mask']['f_imgseq_span_mask']
    require(all(spans[m]['drop_prob'] == (0.0 if arm == 'A' else 0.75) for m in expected_modes), 'Wrong span ablation')
    require(cfg['model']['model_cfg']['disable_mano0_in_reconstruction'], 'Reconstruction MANO0 policy drift')
    require(cfg['model']['model_cfg']['disable_kp2d_in_reconstruction'], 'Reconstruction kp2d policy drift')
    require(cfg['model']['model_cfg']['disable_wrist_in_reconstruction'], 'Reconstruction wrist policy drift')
    for key in ('online_imgseq', 'online_da3', 'full_image_condition'):
        require(not (cfg['model']['model_cfg'].get(key) or {}).get('enabled', False), f'{key} needs a separately specified gap protocol')
    require(cfg['train']['batch_size']*cfg['train']['accumulate_grad_batches']*cfg['runtime']['devices'] == 128,
            'Training batch budget differs')
    return {'arm': arm, 'step': args.step, 'checkpoint': identity(ckpt), 'config': identity(config),
            'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest()}


def validate_arm_configs(specs):
    import yaml
    from script.eval_metrics.run_consistency_infill_common70 import config_differences
    configs = {arm: yaml.safe_load(Path(spec['config']['path']).read_text()) for arm, spec in specs.items()}
    allowed = {'model.model_cfg.train_modes', 'runtime.devices', 'train.accumulate_grad_batches',
               'model.model_cfg.condition_mask.f_imgseq_span_mask.regression.drop_prob',
               'model.model_cfg.condition_mask.f_imgseq_span_mask.diffusion.drop_prob'}
    reference = configs['A']
    for arm in ('B', 'C'):
        changes = config_differences(reference, configs[arm])
        unexpected = [r['path'] for r in changes if r['path'] not in allowed]
        require(not unexpected, f'Unexpected A/{arm} training differences: {unexpected}')


def evaluate_arm(args, arm, manifest, spec):
    import torch
    from demo.common import compose_config, instantiate_model
    from dataset.hand_dataset import load_data
    from script.eval_metrics.shared_detector_protocol import load_overlay
    from script.eval_metrics.h5_sample import load_eval_sample
    from script.eval_metrics.rescore_hot3d333_official_v7 import load_or_decode_official_gt
    from script.eval_metrics.replay_hot3d_legacy_infill import check_checkpoint_keys
    from script.eval_metrics.inference_cache import inference_code_fingerprint

    code = inference_code_fingerprint('script/eval_metrics/eval_hot3d_fixed_gap_ablation.py', extra_relative_paths=(
        'script/eval_metrics/model_metrics.py', 'script/eval_metrics/cam_metrics.py',
        'script/eval_metrics/rescore_hot3d333_official_v7.py', 'dataset/hand_dataset.py',
        'script/eval_metrics/h5_sample.py', 'script/eval_metrics/shared_detector_protocol.py',
        'model/network/encoder_rope.py'))
    provenance = {'schema': SCHEMA, 'manifest_sha256': manifest['sha256'], 'model': spec, 'code': code}
    output = args.output_root / f'step{args.step:08d}' / arm
    output.mkdir(parents=True, exist_ok=True)
    audit = output / 'provenance.json'
    if audit.exists():
        require(read(audit) == provenance, f'Provenance changed; use a fresh --output-root: {output}')
    else:
        require(not any(output.iterdir()), f'Unmanaged output directory: {output}')
        atomic_json(audit, provenance)
    device = torch.device(args.device)
    ckpt = Path(spec['checkpoint']['path'])
    model = None
    all_rows = []
    for row in manifest['sequences']:
        if not row['families']:
            continue
        report_path = output / f"per_seq/seq_{row['seq']}.json"
        if report_path.exists():
            cached = read(report_path)
            require(cached['provenance_sha256'] == digest(provenance), 'Stale sequence result')
            all_rows.extend(cached['rows'])
            continue
        if model is None:
            require(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA requested but unavailable')
            config_args = argparse.Namespace(ckpt_path=ckpt, exp=None, text_local_files_only=True,
                scene_local_repo_path=str(ROOT/'checkpoint/dinov2'),
                scene_local_checkpoint_path=str(ROOT/'checkpoint/dinov2_vitl14_pretrain.pth'),
                text_local_pretrained_path=str(ROOT/'checkpoint/models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0'),
                text_cache_dir=str(ROOT/'checkpoint'))
            cfg = compose_config(config_args)
            require(config_args.resolved_config_path == spec['config']['path'], 'Loaded config differs from preflight')
            require(not (cfg.model.model_cfg.get('online_imgseq') or {}).get('enabled', False), 'Online features would bypass frozen masks')
            require(not (cfg.model.model_cfg.get('full_image_condition') or {}).get('enabled', False), 'Full-image inputs need a separately specified gap protocol')
            model, incompatible = instantiate_model(cfg, ckpt, device)
            check_checkpoint_keys(model, incompatible)
            torch.manual_seed(args.seed)
        raw = load_data(Path(row['source_h5']))
        bbox, _ = load_overlay(Path(row['bbox_overlay']))
        features = load_pt(Path(row['frontend']))['f_imgseq']
        observed = torch.tensor(row['observed'], dtype=torch.bool)
        eligible = torch.tensor(row['eligible'], dtype=torch.bool)
        empty = torch.zeros_like(observed)
        clean_sample = controlled_sample(raw, bbox, features, observed, empty)
        clean = infer_joints(model, clean_sample, observed, device)
        gt_sample = load_eval_sample(Path(row['gt_h5']))
        gt, _ = load_or_decode_official_gt(gt_sample, Path(row['gt_h5']),
            args.output_root/f"official_gt_geometry/seq_{row['seq']}.pt", torch.device('cpu'), ROOT/'assets/mano_v1_2')
        seq_rows, predictions = [], {'clean': clean}
        for family in row['families']:
            for segment in family['segments']:
                missing, scopes = protocol_masks(eligible, family, segment)
                sample = controlled_sample(raw, bbox, features, observed, missing)
                pred = infer_joints(model, sample, observed & ~missing, device)
                key = f"h{family['hand']}_gap{segment['gap']}"
                predictions[key] = pred
                for scope, mask in scopes.items():
                    seq_rows.append({'seq': row['seq'], 'hand': family['hand'], **segment, 'scope': scope,
                                     'masked': score(pred, gt, mask), 'clean': score(clean, gt, mask)})
        pred_path = output / f"predictions/seq_{row['seq']}.pt"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        temp = pred_path.with_suffix(f'.{os.getpid()}.tmp')
        torch.save({'provenance_sha256': digest(provenance), 'joints_cam': predictions}, temp)
        temp.replace(pred_path)
        atomic_json(report_path, {'provenance_sha256': digest(provenance), 'rows': seq_rows})
        all_rows.extend(seq_rows)
        print(f"[{arm}] seq={row['seq']} complete ({len(seq_rows)//3} gaps)", flush=True)
    expected = manifest['families_per_gap_length'] * len(LENGTHS) * 3
    require(len(all_rows) == expected, f'Incomplete evaluation: {len(all_rows)} / {expected}')
    summary = {}
    for gap in LENGTHS:
        summary[str(gap)] = {}
        for scope in ('missing', 'visible', 'all'):
            selected = [r for r in all_rows if r['gap'] == gap and r['scope'] == scope]
            masked = aggregate([r['masked'] for r in selected])
            clean = aggregate([r['clean'] for r in selected])
            summary[str(gap)][scope] = {'masked': masked, 'clean': clean,
                                      'masked_minus_clean': {k: masked[k]-clean[k] for k in METRICS}}
    atomic_json(output/'metrics.json', {'provenance': provenance, 'complete': True, 'summary': summary})
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def summarize(args, manifest):
    root = args.output_root/f'step{args.step:08d}'
    reports = {arm: read(root/arm/'metrics.json') for arm in ARMS if (root/arm/'metrics.json').exists()}
    if set(reports) != set(ARMS):
        print(f"[summary] waiting for arms {sorted(set(ARMS)-set(reports))}", flush=True)
        return
    for arm, report in reports.items():
        require(report['complete'] and report['provenance']['manifest_sha256'] == manifest['sha256'], 'Incompatible arm reports')
        require(report['provenance']['model']['arm'] == arm and report['provenance']['model']['step'] == args.step,
                'Arm/checkpoint-step mismatch')
    require(len({r['provenance']['code']['digest'] for r in reports.values()}) == 1, 'Arms used different inference code')
    contrasts = {}
    for label, first, second in [('mask_B_minus_A', 'B', 'A'), ('joint_C_minus_B', 'C', 'B')]:
        contrasts[label] = {str(gap): {scope: {k: reports[first]['summary'][str(gap)][scope]['masked'][k]
                - reports[second]['summary'][str(gap)][scope]['masked'][k] for k in METRICS}
                for scope in ('missing', 'visible', 'all')} for gap in LENGTHS}
    atomic_json(root/'comparison.json', {'schema': SCHEMA, 'manifest_sha256': manifest['sha256'], 'step': args.step,
                                        'arms': reports, 'contrasts_negative_is_better': contrasts})
    lines = [f'# HOT3D fixed gaps — matched {args.step} steps', '',
             'Official-v7 GT; deterministic regression for A/B/C. Camera orientation + native C0 translation decoder.',
             'These absolute errors are not the main-table crop-camera MPJPE. All lengths use the same eligible clip-hands.', '',
             '| Gap | Arm | Missing MPJPE | Missing PA | Clean on same missing frames | Missing increase | Visible MPJPE | Visible increase |',
             '|---:|---|---:|---:|---:|---:|---:|---:|']
    for gap in LENGTHS:
        for arm in ARMS:
            s = reports[arm]['summary'][str(gap)];m=s['missing'];v=s['visible']
            lines.append(f"| {gap} | {arm}: {ARMS[arm]} | {m['masked']['mpjpe_abs_mm']:.3f} | {m['masked']['pa_mpjpe_mm']:.3f} | {m['clean']['mpjpe_abs_mm']:.3f} | {m['masked_minus_clean']['mpjpe_abs_mm']:+.3f} | {v['masked']['mpjpe_abs_mm']:.3f} | {v['masked_minus_clean']['mpjpe_abs_mm']:+.3f} |")
    (root/'comparison.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f"[complete] {root/'comparison.md'}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step', type=int, default=50000)
    p.add_argument('--arms', choices=tuple(ARMS), nargs='+', default=list(ARMS))
    p.add_argument('--runs-root', type=Path, default=RUNS)
    p.add_argument('--source-root', type=Path, default=SOURCE)
    p.add_argument('--v7-root', type=Path, default=V7)
    p.add_argument('--frontend-root', type=Path, default=FRONTEND)
    p.add_argument('--output-root', type=Path, default=OUTPUT)
    p.add_argument('--seed', type=int, default=20261108)
    p.add_argument('--context', type=int, default=5)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--dry-run', action='store_true', help='Validate data, frozen protocol and checkpoint headers; no model/GPU load')
    p.add_argument('--summarize-only', action='store_true')
    return p


def main():
    args = parser().parse_args()
    require(args.context >= 1 and args.step > 0, 'Need positive context and optimizer step')
    manifest_path = args.output_root/'manifest.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
        validate_manifest(manifest)
        require(manifest['seed'] == args.seed and manifest['context_frames'] == args.context, 'Frozen protocol differs from requested settings')
        for row in manifest['sequences']:
            require(Path(row['gt_h5']).parent == args.v7_root and Path(row['frontend']).parent.parent == args.frontend_root,
                    'Frozen data paths differ from CLI; choose a new output directory')
            require(Path(row['source_h5']).parent.parent.parent == args.source_root, 'Frozen source root differs from CLI')
    else:
        manifest = build_manifest(args)
        atomic_json(manifest_path, manifest)
    specs = {arm: model_spec(args, arm) for arm in ARMS}
    validate_arm_configs(specs)
    atomic_json(args.output_root/f'step{args.step:08d}/preflight.json', {'manifest_sha256': manifest['sha256'], 'models': specs})
    print(f"[preflight] common70={manifest['common70_clips']}; eligible_clips={manifest['eligible_clips']}; cases/length={manifest['families_per_gap_length']}; excluded_hands={len(manifest['excluded_hands'])}; step={args.step}; arms={args.arms}", flush=True)
    if args.dry_run:
        print('[dry-run] inputs and checkpoint headers valid; no model or GPU execution', flush=True)
        return
    if not args.summarize_only:
        for arm in args.arms:
            evaluate_arm(args, arm, manifest, specs[arm])
    summarize(args, manifest)


if __name__ == '__main__':
    main()
