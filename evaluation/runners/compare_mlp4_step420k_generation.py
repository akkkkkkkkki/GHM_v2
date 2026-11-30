"""CPU rescore of archived MLP4 step420k, DDIM2, seed0 generation predictions."""
import argparse
import csv
import hashlib
import os
from pathlib import Path

from rebuttal_inference_20261106.common import ROOT, read, write, require, signature
from rebuttal_inference_20261106.dual_generation_cpu import digest
from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from script.rescore_reconstruction_generation_full62 import prepare, SOURCE, SELECTION, METHODS

OUTPUT = ROOT.parent / 'outputs/dual_vs_diffusion_mlp4_step420k_20261110'
LABELS = {METHODS[0]: 'diffusion_only', METHODS[1]: 'dual_mode'}
METRICS = ['MPJPE', 'PA_MPJPE', 'Min_Dist', 'GO', 'Abs_DTW', 'RA_MPJPE', 'Rel_DTW']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    import torch
    import yaml
    from hand_eval.generation.adapters import ManifestEntry, ManoDecoder, load_entry
    from hand_eval.generation.metrics import EvaluationConfig, evaluate_condition, closest_object_orientation_metrics
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    require(not torch.cuda.is_available(), 'CPU only')
    out = args.output
    manifest = prepare(SOURCE, SELECTION)
    records = read(SELECTION)['records']
    entries = {(e['method'], e['condition_id']): e for e in manifest['entries']}
    audit = []
    configs = {}
    for row in records:
        samples = []
        for method in METHODS:
            e = entries[method, row['condition_id']]
            p = Path(e['prediction_path'])
            info_path = p.with_name('input_sample.info.json')
            info = read(info_path)
            require(info['seed'] == 0 and info['mode'] == 'generation_wrist', 'Wrong seed/mode')
            require(info['guidance_scale'] == 1 and info['force_zero_noise'] is False, 'Wrong sampler')
            require(Path(info['sample_path']).resolve() == Path(row['h5']).resolve(), 'Wrong sample')
            log_path = p.parents[2] / 'logs/demo_generation_wrist.log'
            log = log_path.read_text()
            loaded = [line for line in log.splitlines() if line.startswith('Loading model from:')]
            require(len(loaded) == 1 and loaded[0].endswith('/step00420000.ckpt'), 'Wrong checkpoint step')
            require('Generation DDIM steps override: 2' in log, 'Wrong DDIM steps')
            cfg_path = Path(info['resolved_config_path'])
            cfg = yaml.safe_load(cfg_path.read_text())
            require(cfg['model']['pipeline']['model_cfg']['denoiser']['mlp_ratio'] == 4., 'Wrong architecture')
            modes = cfg['model']['model_cfg']['train_modes']
            require(modes == (['diffusion'] if method == METHODS[0] else ['regression', 'diffusion']), 'Wrong training mode')
            configs[method] = signature(cfg_path)
            sample = torch.load(p.with_name('sample.pt'), map_location='cpu', weights_only=False)
            sample_hash = digest(sample)
            samples.append(sample_hash)
            audit.append(dict(method=LABELS[method], condition_id=row['condition_id'], step=420000,
                seed=0, ddim=2, sample_sha256=sample_hash, prediction=signature(p),
                metadata=signature(info_path), log=signature(log_path), checkpoint_log=loaded[0]))
        require(samples[0] == samples[1], 'Archived raw inputs differ: ' + row['condition_id'])
    protocol = dict(architecture='MLP ratio 4', train_steps=420000, cfg=1, ddim=2, seeds=[0],
        mode='generation_wrist', mano0='Same initial MANO from HoloAssist HaMeR pseudo-GT',
        actions=62, videos=27, frames='full action resampled to 120 progress samples', aggregate_hand='right',
        execution='CPU rescoring of archived predictions; no new model inference',
        source_manifest=signature(SOURCE), selection=signature(SELECTION), configs=configs,
        all_raw_input_pairs_equal=True, go='Paper contact-aligned GO, independent closest-object windows, 20 frames',
        notes=['Single inference seed: diversity is unavailable and stochastic robustness is not established.',
            'The historical diffusion-only 420k weight is no longer retained; its archived predictions and inference logs remain.',
            'Same optimizer steps do not imply same training compute: dual mode trains two forward paths per update.',
            'The runs have different historical training-code fingerprints.'])
    write(out / 'protocol.json', protocol)
    write(out / 'input_audit.json', audit)
    write(out / 'comparison_manifest.json', manifest)
    decoder = ManoDecoder(ROOT / 'assets/mano_v1_2', device='cpu')
    rows = []
    for record in records:
        cid = record['condition_id']
        truth = None
        for method in METHODS:
            pred, truth = load_entry(ManifestEntry.from_mapping(entries[method, cid]), decoder,
                ground_truth_override=truth)
            result = evaluate_condition([pred], truth, EvaluationConfig(best_of=1, resample_frames=120,
                closest_frames=20, aggregate_hands='right'))
            detail = result['rollouts'][0]
            pose = detail['pose']['aggregate']; traj = detail['trajectory']['aggregate']
            go = closest_object_orientation_metrics(pred, truth, closest_frames=20,
                target_frames=120, hand_indices=(1,))
            values = dict(MPJPE=pose['mpjpe_mm'], PA_MPJPE=pose['pa_mpjpe_global_mm'],
                Min_Dist=traj['object_min_distance_error_mm'], GO=go['aggregate']['mean_deg'],
                Abs_DTW=traj['trajectory_dtw_mm'], RA_MPJPE=pose['mpjpe_ra_mm'],
                Rel_DTW=traj['trajectory_relative_dtw_mm'])
            require(all(np.isfinite(v) for v in values.values()), 'Missing/nonfinite metric')
            rows.append(dict(method=LABELS[method], condition_id=cid, video=record['source_video_group'], **values))
            write(out / 'details' / LABELS[method] / (cid + '.json'), dict(metrics=values,
                contact_aligned_go=go, evaluation=result))
        print('SCORED', cid, len(rows), '/124', flush=True)
    require(len(rows) == 124, 'Incomplete scoring')
    by = {(r['method'], r['condition_id']): r for r in rows}
    groups = sorted({r['source_video_group'] for r in records})
    draws = np.random.default_rng(20261110).integers(len(groups), size=(10000, len(groups)))
    summary = []
    for metric in METRICS:
        a = np.array([by['diffusion_only', r['condition_id']][metric] for r in records])
        b = np.array([by['dual_mode', r['condition_id']][metric] for r in records])
        chunks = [(a-b)[[r['source_video_group'] == g for r in records]] for g in groups]
        sums = np.array([v.sum() for v in chunks]); sizes = np.array([len(v) for v in chunks])
        ci = np.quantile(sums[draws].sum(1) / sizes[draws].sum(1), [.025, .975])
        summary.append(dict(metric=metric, unit='degree' if metric == 'GO' else 'mm',
            diffusion_only=float(a.mean()), dual_mode=float(b.mean()), gain=float((a-b).mean()),
            gain_percent=float((a-b).mean()/a.mean()*100), ci95_gain_low=float(ci[0]), ci95_gain_high=float(ci[1])))
    for name, data in [('comparison', summary), ('per_action', rows)]:
        with (out / (name + '.csv')).open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    write(out / 'comparison.json', dict(protocol=protocol, comparisons=summary))
    lines = ['MLP4 diffusion-only 与 dual-mode：同 420,000 optimizer steps',
        '有 wrist；DDIM=2，CFG=1，seed=0；62 actions / 27 个无训练重叠视频；右手，完整动作重采样到 120 帧。',
        '本次重新评分历史预测，没有重新运行模型生成；两侧保存的原始输入逐 action 一致。', '',
        'Metric              Diffusion-only     Dual-mode       Gain (%)      95% CI of gain']
    for r in summary:
        lines.append(f"{r['metric']:20s}{r['diffusion_only']:12.3f}{r['dual_mode']:15.3f}{r['gain_percent']:14.2f}      [{r['ci95_gain_low']:.3f}, {r['ci95_gain_high']:.3f}]")
    lines += ['', '所有误差越低越好；GO 为度，其余为 mm。Gain = single - dual，正值表示 dual 更好。',
        'PA-MPJPE 使用整条轨迹的一次相似对齐。GO 使用论文 contact-aligned 定义。',
        'Diffusion-only：只训练 diffusion 前向；对真实动作施加随机时间步的噪声，学习在条件下去噪恢复动作。',
        'Dual-mode：同一个共享网络同时训练 regression 与 diffusion，两种模式的损失都参与参数更新。',
        '此旧配置的 regression 从高噪声时间步的正态噪声直接预测动作，提供额外的直接回归监督；并非独立的第二个模型。',
        '本表两侧推理均使用相同 diffusion/DDIM 采样，因此比较的是加入 regression 训练后的生成表现。',
        '这不是“仅生成数据”与“仅重建数据”的比较：两者均保留原始多源数据和条件 mask。',
        '', *protocol['notes']]
    (out / 'report_zh.txt').write_text('\n'.join(lines) + '\n')
    # Standalone table fragment for reuse; no manuscript is modified.
    cols = ['MPJPE', 'PA_MPJPE', 'Min_Dist', 'GO', 'Abs_DTW', 'Rel_DTW']
    metrics_by = {r['metric']: r for r in summary}
    tex = [r'\begin{tabular}{lrrrrrrr}', r'\toprule',
        r'Method & Train steps & MPJPE $\downarrow$ & PA-MPJPE $\downarrow$ & Min-Dist. $\downarrow$ & GO $\downarrow$ & Abs. DTW $\downarrow$ & Rel. DTW $\downarrow$ \\', r'\midrule']
    for method, label in [('diffusion_only', 'Diffusion-only'), ('dual_mode', 'Dual-mode')]:
        tex.append(label + ' & 420K & ' + ' & '.join(f"{metrics_by[k][method]:.2f}" for k in cols) + r' \\')
    tex += [r'\bottomrule', r'\end{tabular}',
        '% MLP ratio 4; wrist-conditioned; CFG=1, DDIM=2, seed=0; 62 held-out actions.',
        '% Archived predictions rescored on CPU. Single seed; diversity unavailable.',
        '% Distances in mm, GO in degrees; PA uses one whole-sequence similarity alignment.']
    (out / 'table.tex').write_text('\n'.join(tex) + '\n')
    write(out / 'complete.json', dict(status='complete', archived_predictions=124, fresh_inference=False,
        training_step=420000, ddim=2, seed=0, identical_raw_inputs=True, valid_metric_rows=124,
        source=signature(Path(__file__)), metrics_source=signature(ROOT/'hand_eval/generation/metrics.py')))
    print('COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
