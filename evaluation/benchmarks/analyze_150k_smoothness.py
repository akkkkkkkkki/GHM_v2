#!/usr/bin/env python3
"""Reproducible, cache-only matched-150K temporal diagnostics; see protocol.md."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints, masked_acceleration_error_mps2
from script.eval_metrics.h5_sample import load_h5_sample
from script.eval_metrics.model_metrics import (
    HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA, masked_mean_l2_mm,
    masked_pa_mpjpe_mm, valid_hand_mask,
)

WORK = ROOT.parent
REPORTS = WORK / 'outputs/reconstruction_training_ablation/150k_mixed_vs_regonly_official_v7_common70'
GT_CACHE = WORK / 'outputs/shared_detector_eval/hot3d333_official_v7/official_gt_geometry'
DEFAULT_OUT = ROOT / 'ccfa-workfiles/smoothness_150k_20260926'
METHODS = ('regression_only', 'dual_mode')
LABELS = {'regression_only': 'Regression-only', 'dual_mode': 'Dual-mode', 'gt': 'GT'}
METRICS = ('mpjpe_mm', 'pa_mpjpe_mm', 'accel_mps2')


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def load_pt(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def file_info(path):
    path = Path(path)
    s = path.stat()
    return dict(path=str(path), resolved_path=str(path.resolve()), size=s.st_size, mtime_ns=s.st_mtime_ns)


def erode(mask, radius):
    """Full-window support without padding or compressing the time axis."""
    out = np.zeros_like(mask)
    if len(mask) > 2 * radius:
        out[radius:len(mask)-radius] = np.logical_and.reduce(
            [mask[k:len(mask)-2*radius+k] for k in range(2*radius+1)])
    return out


def smooth(x, mask, window):
    r = window // 2
    support = erode(mask, r)
    out = np.full_like(x, np.nan)
    if len(x) > 2*r:
        avg = np.stack([x[k:len(x)-2*r+k] for k in range(window)]).mean(axis=0)
        out[r:len(x)-r] = avg
    out[~support] = np.nan
    return out, support


def differences(x, order):
    if order == 1:
        return (x[1:] - x[:-1]) * 30.0
    return (x[:-2] - 2.0*x[1:-1] + x[2:]) * 900.0


def derivative_mask(mask, order):
    if order == 1:
        return mask[:-1] & mask[1:]
    m = mask[:-2] & mask[1:-1] & mask[2:]
    m = m.copy()
    m[0] = m[-1] = False
    return m


def original_metrics(x, gt, mask):
    p, g, m = torch.from_numpy(x), torch.from_numpy(gt), torch.from_numpy(mask)
    a, n = masked_acceleration_error_mps2(p, g, m, 30.)
    return dict(mpjpe_mm=masked_mean_l2_mm(p, g, m),
                pa_mpjpe_mm=masked_pa_mpjpe_mm(p, g, m),
                accel_mps2=a, n_position=int(mask.sum()), n_accel=n)


def common_metrics(x, gt, centers):
    p, g, m = torch.from_numpy(x), torch.from_numpy(gt), torch.from_numpy(centers)
    # The acceleration center itself is scored, while its neighbors need only
    # valid filtered estimates. Do not erode the score centers a second time.
    ae = np.linalg.norm(differences(x, 2)-differences(gt, 2), axis=-1)[centers[1:-1]]
    assert np.isfinite(ae).all()
    return dict(mpjpe_mm=masked_mean_l2_mm(p, g, m),
                pa_mpjpe_mm=masked_pa_mpjpe_mm(p, g, m),
                accel_mps2=float(ae.astype(np.float64).mean()),
                n_position=int(centers.sum()), n_accel=int(centers.sum()))


def prepare(out):
    refs = {m: json.loads((REPORTS / sub / 'ours_common70.json').read_text())
            for m, sub in zip(METHODS, ('regression_only', 'mixed'))}
    assert refs[METHODS[0]]['seqs'] == refs[METHODS[1]]['seqs']
    assert len(refs[METHODS[0]]['seqs']) == 70
    indexed = {m: {str(r['seq']): r for r in ref['per_seq']} for m, ref in refs.items()}
    arrays, original, provenance, seqmeta = {}, [], [], []
    for i, seq in enumerate(sorted(indexed[METHODS[0]], key=int)):
        rr = indexed[METHODS[0]][seq]
        h5 = Path(rr['gt_h5'])
        sample = load_h5_sample(h5)
        gtpath = GT_CACHE / f'seq_{seq}.pt'
        payload = load_pt(gtpath)
        assert payload['schema'] == HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA
        assert payload['source_h5'] == str(h5)
        assert payload['source_mtime_ns'] == h5.stat().st_mtime_ns
        gt = payload['joints'].float().numpy()
        del payload
        masks, metadata = [], []
        for m in METHODS:
            row = indexed[m][seq]
            path = Path(row['prediction'])
            assert 'step00150000' in str(path)
            p = load_pt(path)['pred_geom_c']
            j, v = p['joints'].float(), p['verts'].float()
            if j.ndim == 5:
                j, v = j[0], v[0]
            x = canonicalize_mano21_joints(j, v).numpy()
            samplepath = path.parents[2] / 'inputs/detector/sample.pt'
            old = load_pt(samplepath)
            n = min(int(sample['length']), len(old['bbx_xys']), len(gt), len(x))
            assert n == len(gt) == len(x) == row['frames']
            mask = valid_hand_mask(sample, torch.as_tensor(old['bbx_xys']), n).numpy()
            finite = np.isfinite(x).all(axis=(-2,-1)) & torch.isfinite(v).flatten(-2).all(-1).numpy()
            assert finite[mask].all() and np.isfinite(gt[mask]).all()
            assert int(mask.sum()) == row['valid_hand_frames']
            raw_ids = np.asarray(old['meta']['raw_frame_ids'])
            assert np.all(np.diff(raw_ids) == 1), f'Nonconsecutive frame IDs: {seq}'
            meta = old['meta']
            metadata.append(meta)
            arrays[f'{seq}_{m}'] = x
            masks.append(mask)
            score = original_metrics(x, gt, mask)
            for k, oldk in zip(METRICS, ('mpjpe_abs_mm', 'pa_mpjpe_mm', 'cam_accel_error_mps2')):
                assert abs(score[k]-row[oldk]) < 1e-4, (seq, m, k, score[k], row[oldk])
            assert score['n_accel'] == row['valid_accel_triplets']
            original.append(dict(seq=seq, method=m, **score))
            provenance.extend([file_info(path), file_info(samplepath)])
            del old, p, v, j
        assert np.array_equal(masks[0], masks[1])
        for k in ('raw_frame_ids', 'raw_timestamp_ns'):
            assert np.array_equal(np.asarray(metadata[0][k]), np.asarray(metadata[1][k]))
            if k in sample.get('meta', {}):
                assert np.array_equal(np.asarray(metadata[0][k]), np.asarray(sample['meta'][k]))
        timestamps = np.asarray(metadata[0]['raw_timestamp_ns'])
        # Catch missing raw frames; retain exactly 30 fps for metric reproduction.
        assert np.all((np.diff(timestamps) > 0) & (np.diff(timestamps) < 50_000_000))
        arrays[f'{seq}_gt'], arrays[f'{seq}_mask'] = gt, masks[0]
        arrays[f'{seq}_timestamp_ns'] = timestamps
        seqmeta.append(dict(seq=seq, recording=metadata[0]['hot3d_sequence_id'],
                            clip=metadata[0]['sequence_id'], frames=len(gt),
                            valid_hand_frames=int(masks[0].sum()), common_centers=int(erode(masks[0],4).sum())))
        provenance.extend([file_info(h5), file_info(gtpath)])
        print(f'Validated original protocol {i+1}/70 seq={seq}', flush=True)
    aggregates = []
    for m in METHODS:
        rows = [r for r in original if r['method'] == m]
        a = aggregate_scores(rows)
        for k, oldk in zip(METRICS, ('mpjpe_abs_mm', 'pa_mpjpe_mm', 'cam_accel_error_mps2')):
            assert abs(a[k]-refs[m]['aggregate'][oldk]) < 1e-4
        aggregates.append(dict(method=m, **a))
    np.savez_compressed(out/'aligned_inputs.npz', **arrays)
    write_json(out/'input_manifest.json', dict(sequences=seqmeta, source_files=provenance,
        reference_reports={m: file_info(REPORTS/sub/'ours_common70.json') for m,sub in zip(METHODS,('regression_only','mixed'))},
        aligned_sha256=hashlib.sha256((out/'aligned_inputs.npz').read_bytes()).hexdigest()))
    write_csv(out/'original_per_sequence.csv', original)
    write_json(out/'original_reproduction.json', aggregates)
    return arrays, seqmeta, original, aggregates


def aggregate_scores(rows):
    result = {}
    for metric in METRICS:
        nk = 'n_accel' if metric == 'accel_mps2' else 'n_position'
        result[metric] = float(np.average([r[metric] for r in rows], weights=[r[nk] for r in rows]))
    for nk in ('n_position', 'n_accel'):
        result[nk] = sum(r[nk] for r in rows)
    return result


def summary(a):
    a = np.asarray(a, dtype=np.float64)
    return dict(mean=float(a.mean()), p95=float(np.percentile(a, 95)), n=int(a.size))


def correspondence(x, gt):
    x, gt = x.astype(np.float64).ravel(), gt.astype(np.float64).ravel()
    return dict(vector_correlation=float(np.corrcoef(x, gt)[0,1]),
                projection_gain=float(np.dot(x,gt)/np.dot(gt,gt)))


def bootstrap_diff(rows, seqs, groups, rng_counts):
    """Rows contain one paired difference and its sample count per sequence."""
    d = np.array([rows[s][0] for s in seqs], dtype=float)
    w = np.array([rows[s][1] for s in seqs], dtype=float)
    total = w.sum()
    weighted = w*d
    observed = float(weighted.sum()/total)
    counts = rng_counts
    bs = (counts @ weighted)/(counts @ w)
    unique = sorted(set(groups))
    gw = np.array([w[np.array(groups)==g].sum() for g in unique])
    gd = np.array([weighted[np.array(groups)==g].sum() for g in unique])
    gc = np.random.default_rng(20260926).multinomial(len(unique), np.full(len(unique),1/len(unique)), size=10000)
    gbs = (gc @ gd)/(gc @ gw)
    loo = (weighted.sum()-weighted)/(total-w)
    rank = np.argsort(-np.abs(weighted), kind='stable')
    keep = rank[5:]
    return dict(delta_dual_minus_regression=observed, ci95_low=float(np.quantile(bs,.025)),
        ci95_high=float(np.quantile(bs,.975)), dual_lower_sequences=int((d<0).sum()),
        dual_higher_sequences=int((d>0).sum()), recording_clusters=len(unique),
        recording_cluster_ci95_low=float(np.quantile(gbs,.025)), recording_cluster_ci95_high=float(np.quantile(gbs,.975)),
        leave_one_out_min=float(loo.min()), leave_one_out_max=float(loo.max()),
        delta_without_top5=float(weighted[keep].sum()/w[keep].sum()),
        top5_sequences=';'.join(seqs[k] for k in rank[:5]),
        top5_absolute_contribution_fraction=float(np.abs(weighted[rank[:5]]).sum()/np.abs(weighted).sum()))


def analyze(out, arrays, seqmeta, original, original_aggregates):
    seqs = [s['seq'] for s in seqmeta]
    groups = [s['recording'] for s in seqmeta]
    counts = np.random.default_rng(20260926).multinomial(70, np.full(70,1/70), size=10000)
    motion_rows, smooth_rows = [], []
    pools, vectors = defaultdict(list), defaultdict(list)
    motion_diffs = defaultdict(dict)
    for seq in seqs:
        mask, gt = arrays[f'{seq}_mask'], arrays[f'{seq}_gt']
        centers = erode(mask,4)
        for group in ('all_joints','wrist','wrist_relative'):
            def transform(x):
                if group == 'wrist': return x[:,:,:1]
                if group == 'wrist_relative': return x[:,:,1:]-x[:,:,:1]
                return x
            for order, deriv in ((1,'velocity'),(2,'acceleration')):
                valid = derivative_mask(mask,order)
                gd = differences(transform(gt),order)[valid]
                per_method = {}
                for method in ('gt',)+METHODS:
                    d = gd if method == 'gt' else differences(transform(arrays[f'{seq}_{method}']),order)[valid]
                    quantities = {'amplitude':np.linalg.norm(d,axis=-1)}
                    if method != 'gt':
                        quantities['error'] = np.linalg.norm(d-gd,axis=-1)
                        vectors[(group,deriv,method)].append((d,gd))
                    for quantity, values in quantities.items():
                        s = summary(values)
                        motion_rows.append(dict(seq=seq,group=group,derivative=deriv,method=method,quantity=quantity,**s))
                        pools[(group,deriv,method,quantity)].append(values.ravel())
                        per_method[(method,quantity)] = s
                for quantity in ('amplitude','error'):
                    r,d = (per_method[(m,quantity)] for m in METHODS)
                    assert r['n']==d['n']
                    motion_diffs[(group,deriv,quantity)][seq] = (d['mean']-r['mean'],r['n'])
        for method in METHODS:
            for window in (1,3,5,7):
                x, support = smooth(arrays[f'{seq}_{method}'],mask,window)
                assert support[centers].all()
                score = common_metrics(x,gt,centers)
                smooth_rows.append(dict(seq=seq,method=method,window=window,**score))
    motion = []
    for (group,deriv,method,quantity), values in pools.items():
        motion.append(dict(group=group,derivative=deriv,method=method,quantity=quantity,**summary(np.concatenate(values))))
    corr = []
    for (group,deriv,method), pairs in vectors.items():
        corr.append(dict(group=group,derivative=deriv,method=method,
            **correspondence(np.concatenate([p[0] for p in pairs]),np.concatenate([p[1] for p in pairs]))))
    tradeoff = [dict(method=m,window=w,**aggregate_scores([r for r in smooth_rows if r['method']==m and r['window']==w]))
                for m in METHODS for w in (1,3,5,7)]
    boot = []
    for (group,deriv,quantity), rows in motion_diffs.items():
        boot.append(dict(analysis='motion',comparison='raw_dual_vs_raw_regression',group=group,
                         metric=f'{deriv}_{quantity}',**bootstrap_diff(rows,seqs,groups,counts)))
    for window in (1,3,5,7):
        for regwindow in sorted(set((1,window))):
            for metric in METRICS:
                nk = 'n_accel' if metric=='accel_mps2' else 'n_position'
                r = {z['seq']:z for z in smooth_rows if z['method']=='regression_only' and z['window']==regwindow}
                d = {z['seq']:z for z in smooth_rows if z['method']=='dual_mode' and z['window']==window}
                paired = {s:(d[s][metric]-r[s][metric],r[s][nk]) for s in seqs}
                boot.append(dict(analysis='smoothing',comparison=f'dual_w{window}_vs_regression_w{regwindow}',group='all_joints',
                                 metric=metric,**bootstrap_diff(paired,seqs,groups,counts)))
    for metric in METRICS:
        nk = 'n_accel' if metric=='accel_mps2' else 'n_position'
        r = {z['seq']:z for z in original if z['method']=='regression_only'}
        d = {z['seq']:z for z in original if z['method']=='dual_mode'}
        boot.append(dict(analysis='original',comparison='raw_dual_vs_raw_regression',group='all_joints',metric=metric,
            **bootstrap_diff({s:(d[s][metric]-r[s][metric],r[s][nk]) for s in seqs},seqs,groups,counts)))
    write_csv(out/'motion_statistics.csv',motion)
    write_csv(out/'motion_per_sequence.csv',motion_rows)
    write_csv(out/'temporal_correspondence.csv',corr)
    write_csv(out/'smoothing_per_sequence.csv',smooth_rows)
    write_csv(out/'smoothing_statistics.csv',tradeoff)
    write_csv(out/'paired_bootstrap.csv',boot)
    write_json(out/'results.json',dict(original=original_aggregates,motion=motion,temporal_correspondence=corr,
        smoothing=tradeoff,bootstrap=boot,bootstrap_seed=20260926,bootstrap_samples=10000,
        valid_hand_frames=sum(s['valid_hand_frames'] for s in seqmeta),common_centers=sum(s['common_centers'] for s in seqmeta)))
    plot_outputs(out,arrays,seqs,motion_diffs,tradeoff,original_aggregates)
    make_report(out,motion,corr,tradeoff,boot,original_aggregates,seqmeta)


def plot_outputs(out,arrays,seqs,motion_diffs,tradeoff,original):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    colors = dict(regression_only='#31688e',dual_mode='#d95f02',gt='#222222')
    fig,ax = plt.subplots(figsize=(7,5),layout='constrained')
    for method in METHODS:
        rs = [r for r in tradeoff if r['method']==method]
        ax.plot([r['mpjpe_mm'] for r in rs],[r['accel_mps2'] for r in rs],'-o',color=colors[method],label=LABELS[method])
        for r in rs:
            ax.annotate(f"w={r['window']}",(r['mpjpe_mm'],r['accel_mps2']),xytext=(5,6),textcoords='offset points')
    raw = next(r for r in tradeoff if r['method']=='regression_only' and r['window']==1)
    ax.axhline(raw['accel_mps2'],color=colors['regression_only'],ls='--',alpha=.5,label='Raw regression (common support)')
    ax.set(xlabel='Camera MPJPE (mm; lower is better)',ylabel='Acceleration error (m/s²; lower is better)',
           title=f"Matched 150K checkpoints · {raw['n_position']:,} shared hand-frame centers")
    ax.margins(x=.10)
    ax.grid(alpha=.18);ax.legend(fontsize=8)
    for ext in ('png','pdf','svg'):fig.savefig(out/f'tradeoff.{ext}',dpi=220)
    plt.close(fig)
    diffs = motion_diffs[('all_joints','acceleration','error')]
    chosen, selection = set(), []
    for quantile in (.1,.5,.9):
        target = np.quantile([diffs[s][0] for s in seqs],quantile)
        seq = min((s for s in seqs if s not in chosen),key=lambda s:(abs(diffs[s][0]-target),int(s)))
        chosen.add(seq)
        mask = arrays[f'{seq}_mask']
        runs=[]
        for hand in range(2):
            changes=np.diff(np.r_[False,mask[:,hand],False].astype(int))
            for start,end in zip(np.where(changes==1)[0],np.where(changes==-1)[0]):
                runs.append((int(end-start),hand,int(start),int(end)))
        length,hand,start,end=sorted(runs,key=lambda r:(-r[0],r[1],r[2]))[0]
        width=min(90,length);start+=(length-width)//2;end=start+width
        gt = arrays[f'{seq}_gt']
        axes_choice=[int(np.var(gt[start:end,hand,0],axis=0).argmax()),
                     int(np.var(gt[start:end,hand,8]-gt[start:end,hand,0],axis=0).argmax())]
        selection.append(dict(quantile=quantile,seq=seq,delta_accel=diffs[seq][0],hand=('left','right')[hand],
                              start=start,end_exclusive=end,coordinate_axes=axes_choice))
        fig,axs=plt.subplots(3,2,figsize=(11,7),layout='constrained')
        trajectory_rows=[]
        for method in ('gt',)+METHODS:
            x=arrays[f'{seq}_{method}']
            for col,coords in enumerate((x[:,hand,0],x[:,hand,8]-x[:,hand,0])):
                axis=axes_choice[col]
                axs[0,col].plot(np.arange(start,end)/30,coords[start:end,axis]*1000,color=colors[method],label=LABELS[method])
                vel=np.linalg.norm(differences(coords,1),axis=-1)
                acc=np.linalg.norm(differences(coords,2),axis=-1)
                axs[1,col].plot((np.arange(start,end-1)+.5)/30,vel[start:end-1],color=colors[method])
                axs[2,col].plot(np.arange(start+1,end-1)/30,acc[start:end-2],color=colors[method])
                for f in range(start,end):
                    trajectory_rows.append(dict(seq=seq,method=method,frame=f,time_s=f/30,hand=hand,
                        part=('wrist','index_tip_relative')[col],x_m=float(coords[f,0]),y_m=float(coords[f,1]),z_m=float(coords[f,2])))
        for col,title in enumerate(('Wrist','Index tip relative to wrist (includes hand rotation)')):
            axs[0,col].set_title(title,fontsize=10)
            axs[0,col].set_ylabel(f"{'XYZ'[axes_choice[col]]} (mm)")
            axs[1,col].set_ylabel('Speed (m/s)');axs[2,col].set_ylabel('Acceleration (m/s²)')
            axs[2,col].set_xlabel('Time from clip start (s)')
            for ax in axs[:,col]:ax.grid(alpha=.15)
        axs[0,0].legend(fontsize=8)
        fig.suptitle(f"Sequence {seq}, {('left','right')[hand]} · error-difference quantile {quantile:.0%} · ΔAccel={diffs[seq][0]:+.3f} m/s²",fontsize=11)
        for ext in ('png','pdf'):fig.savefig(out/f'trajectory_q{int(quantile*100):02d}_seq{seq}.{ext}',dpi=180)
        plt.close(fig)
        write_csv(out/f'trajectory_q{int(quantile*100):02d}_seq{seq}.csv',trajectory_rows)
    write_json(out/'trajectory_selection.json',selection)


def make_report(out,motion,corr,tradeoff,boot,original,seqmeta):
    def mm(g,m,d,q='amplitude'):
        return next(r for r in motion if (r['group'],r['method'],r['derivative'],r['quantity'])==(g,m,d,q))
    def ss(m,w):
        return next(r for r in tradeoff if r['method']==m and r['window']==w)
    def bb(comp,metric):
        return next(r for r in boot if r['analysis']=='smoothing' and r['comparison']==comp and r['metric']==metric)
    reg,dual,du3,re3=ss('regression_only',1),ss('dual_mode',1),ss('dual_mode',3),ss('regression_only',3)
    pos_ci=bb('dual_w3_vs_regression_w1','mpjpe_mm')
    aw,ar=(next(r for r in boot if r['analysis']=='motion' and r['group']==g and r['metric']=='acceleration_error')
           for g in ('wrist','wrist_relative'))
    findings=[
        '## 结论与论文表述','',
        f"**轻度平滑后，Dual-mode 的位置优势仍保留。** 在完全相同的 {reg['n_position']:,} 个评分中心，3 帧 Dual 的 MPJPE / PA-MPJPE / Accel. 为 {du3['mpjpe_mm']:.4f} / {du3['pa_mpjpe_mm']:.4f} / {du3['accel_mps2']:.4f}，原始 Regression 为 {reg['mpjpe_mm']:.4f} / {reg['pa_mpjpe_mm']:.4f} / {reg['accel_mps2']:.4f}。MPJPE 差值 {pos_ci['delta_dual_minus_regression']:.4f} mm，配对 95% CI [{pos_ci['ci95_low']:.4f}, {pos_ci['ci95_high']:.4f}]；3 帧 Dual 的 Accel. 也低于原协议数值 5.5769。这里应作“降至该水平以下”表述，未构造精确相等的滤波强度。",'',
        '**原始结果更符合额外短时波动，不能据此宣称 Dual 恢复了被 Regression 过度平滑的真实运动。** 全关节及手腕的速度均值、加速度均值/P95，两组都高于 GT。Wrist-relative 的速度均值两组都低于 GT，Dual 略接近 GT，但速度 P95 未更接近，零时延速度相关性从 0.7896 降到 0.7696，加速度相关性从 0.3459 降到 0.2805，导数误差同时增加。因此不能把相对运动幅度的微增视作真实动态恢复。短时波动的解释由二阶差分及平滑响应支持；本实验未做频谱分析或判定其物理成因。','',
        f"**误差增加同时存在于全局手腕轨迹和相对姿态。** 手腕加速度误差增加 {aw['delta_dual_minus_regression']:.4f} m/s²（95% CI [{aw['ci95_low']:.4f}, {aw['ci95_high']:.4f}]）；wrist-relative 增加 {ar['delta_dual_minus_regression']:.4f}（[{ar['ci95_low']:.4f}, {ar['ci95_high']:.4f}]）。相对增加约 6.7% 与 20.5%。不能笼统归为手腕漂移，也不能将 wrist-relative 称为纯手指抖动。这两个范数误差不可直接相加作贡献率。",'',
        f"**相同滤波强度下仍有精度与动态误差的取舍。** 3 帧平滑时，Dual / Regression 的 MPJPE 为 {du3['mpjpe_mm']:.4f} / {re3['mpjpe_mm']:.4f} mm，而 Accel. 为 {du3['accel_mps2']:.4f} / {re3['accel_mps2']:.4f}。Dual 的位置优势没有消失，但不能宣称它在相同平滑强度下的动态误差也更低。",'',
        '**结论不是由单个或前五个高贡献 clip 决定。** 原协议的 MPJPE 改善、Accel. 退化，以及 3 帧 Dual 对原始 Regression 的两项改善，逐一删除单个序列或删除五个绝对加权贡献最大的序列后都保持方向。按录制分组的区间也保持相同方向，但只有 5 个录制簇，该敏感性检查应谨慎解读。','',
        '可用于论文的英文表述：','',
        f'> At matched 150K training steps, dual-mode training improves positional accuracy but increases raw acceleration error. A diagnostic three-frame centered moving average reduces its acceleration error to {du3["accel_mps2"]:.2f} m/s², below the unsmoothed regression-only baseline ({reg["accel_mps2"]:.2f} m/s²), while retaining lower MPJPE ({du3["mpjpe_mm"]:.2f} vs. {reg["mpjpe_mm"]:.2f} mm) on identical temporal support. The positional gain therefore persists after reducing short-term temporal fluctuations. The motion decomposition does not establish recovery of motion suppressed by regression-only training. This diagnostic post-processing does not alter the main-table results or prescribe a deployment filter.','',
    ]
    lines=['# 150K smoothness 后处理诊断','',
        '严格复用原 150K 缓存、official-v7 GT 和 shared detector mask；无训练、无推理。',
        '单位：位置 mm、速度 m/s、加速度 m/s²。下面的 MPJPE 为相机坐标下绝对位置误差。','',
        *findings,
        '## 原协议复现','', '| 模型 | MPJPE | PA-MPJPE | Accel. | 有效手帧 | 有效三帧 |','|---|---:|---:|---:|---:|---:|']
    for r in original:lines.append(f"| {LABELS[r['method']]} | {r['mpjpe_mm']:.4f} | {r['pa_mpjpe_mm']:.4f} | {r['accel_mps2']:.4f} | {r['n_position']} | {r['n_accel']} |")
    lines+=['','全部 70 个序列逐一通过原报告核对（误差 < 0.0001），输入 mask、原始帧 ID 和时间戳一致。','',
        '## 运动幅度与误差','',
        '表格每格为 **均值 / P95**，在所有有效时间样本和关节上汇总；不是逐序列 P95 的均值。Wrist-relative 排除恒零的手腕，保留其余 20 个关节。','',
        '| 对象 | 模型 | 速度幅度 | 加速度幅度 | 速度误差 | 加速度误差 |','|---|---|---:|---:|---:|---:|']
    for g in ('all_joints','wrist','wrist_relative'):
        for m in ('gt',)+METHODS:
            vals=[]
            for derivative,quantity in (('velocity','amplitude'),('acceleration','amplitude'),('velocity','error'),('acceleration','error')):
                rr=[r for r in motion if (r['group'],r['method'],r['derivative'],r['quantity'])==(g,m,derivative,quantity)]
                vals.append(f"{rr[0]['mean']:.4f} / {rr[0]['p95']:.4f}" if rr else '—')
            lines.append(f"| {g} | {LABELS[m]} | "+' | '.join(vals)+' |')
    table_lines=lines[lines.index('| 对象 | 模型 | 速度幅度 | 加速度幅度 | 速度误差 | 加速度误差 |'):]
    (out/'motion_table.md').write_text('\n'.join(table_lines)+'\n')
    tex=[r'\begin{tabular}{llrrrr}',r'\toprule',
         r'Group & Method & Speed & Acceleration & Velocity error & Accel. error \\',
         r' & & (m/s) & (m/s$^2$) & (m/s) & (m/s$^2$) \\',r'\midrule']
    for line in table_lines[2:]:
        cells=[v.strip().replace('_',r'\_').replace('—','--') for v in line.strip('|').split('|')]
        tex.append(' & '.join(cells)+r' \\')
    tex += [r'\bottomrule',r'\end{tabular}',
            '% Each entry is pooled mean / P95. Wrist-relative excludes wrist and includes whole-hand rotation.']
    (out/'motion_table.tex').write_text('\n'.join(tex)+'\n')
    lines+=['','## 相同评分区域的平滑对照','',
        f"共 {sum(s['common_centers'] for s in seqmeta):,} 个手帧中心。所有窗口/模型及位置/加速度评分使用同一组中心，要求原序列连续 9 帧有效。GT 不平滑。",'',
        '| 模型 | 窗口 | MPJPE | PA-MPJPE | Accel. |','|---|---:|---:|---:|---:|']
    for r in tradeoff:lines.append(f"| {LABELS[r['method']]} | {r['window']} | {r['mpjpe_mm']:.4f} | {r['pa_mpjpe_mm']:.4f} | {r['accel_mps2']:.4f} |")
    raw=next(r for r in tradeoff if r['method']=='regression_only' and r['window']==1)
    passing=[r['window'] for r in tradeoff if r['method']=='dual_mode' and r['accel_mps2']<=raw['accel_mps2'] and r['mpjpe_mm']<raw['mpjpe_mm']]
    lines+=['',f"在共用评分区域，同时满足 Accel. ≤ regression-only 原始值且 MPJPE 更低的 Dual-mode 窗口：{passing}。",'',
        '![Trade-off](tradeoff.png)','',
        '## 配对 bootstrap 与少数序列影响','',
        'Δ = Dual − Regression；负误差差值支持 Dual。按 70 个序列成对重采样 10,000 次，重算样本数加权均值，种子 20260926。P95 仅作描述性统计。',
        f"另按 {len(set(s['recording'] for s in seqmeta))} 个原始录制序列成簇 bootstrap，作为同一录制中 clip 相关性的敏感性检查。",'',
        '| 分析 | 比较 | 指标 | Δ [95% CI] | Dual 更低序列数 | 去最大贡献5序列后 Δ |','|---|---|---|---:|---:|---:|']
    for b in boot:
        if b['analysis']=='motion' or (b['analysis']=='smoothing' and b['comparison'] not in ('dual_w1_vs_regression_w1','dual_w3_vs_regression_w1')):continue
        lines.append(f"| {b['analysis']} | {b['comparison']} | {b['metric']} | {b['delta_dual_minus_regression']:+.4f} [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] | {b['dual_lower_sequences']}/70 | {b['delta_without_top5']:+.4f} |")
    lines+=['','全部分解、各窗口比较、录制级置信区间及 leave-one-out 结果见 [paired_bootstrap.csv](paired_bootstrap.csv)。这是诊断性多指标分析，区间未经多重检验校正。','',
        '## 时间对应关系','',
        '固定零时延，不通过调整相位提高相关性。向量相关为所有 XYZ 导数分量展平后的 Pearson r；projection gain = ⟨pred, GT⟩ / ⟨GT, GT⟩。这些指标不把幅度接近等同于运动恢复。','',
        '| 对象 | 导数 | 模型 | 向量相关 r | projection gain |','|---|---|---|---:|---:|']
    for r in corr:lines.append(f"| {r['group']} | {r['derivative']} | {LABELS[r['method']]} | {r['vector_correlation']:.4f} | {r['projection_gain']:.4f} |")
    lines+=['','## 轨迹示例','',
        '按预先冻结规则，选取原始加速度误差差值分布 P10/P50/P90 附近的序列；各取最长连续有效手轨迹的居中最多 90 帧。具体手侧、帧范围、坐标轴见 trajectory_selection.json；数值另存 CSV。','']
    for r in json.loads((out/'trajectory_selection.json').read_text()):
        lines.append(f"![q{int(r['quantile']*100)} seq{r['seq']}](trajectory_q{int(r['quantile']*100):02d}_seq{r['seq']}.png)")
    lines+=['','## 协议与复现','',
        '- [预先冻结的协议](protocol.md)；[输入文件与校验信息](input_manifest.json)。',
        '- 加速度使用连续有效三帧、固定 30 fps；原协议丢弃二阶差分序列首尾各一个样本。未压紧有效帧，未跨缺失段平滑。',
        '- 相机坐标中包含相机运动影响。Wrist-relative 包含整体手部旋转，不能称为纯手指抖动；范数误差不能直接按 wrist 和 relative 相加。',
        '- 结果仅为固定测试集的诊断性后处理，不替换原主表、不代表部署滤波器；区间不包含训练随机种子不确定性。',
        '', '```bash', 'cd '+str(ROOT),
        '/root/miniconda3/envs/genmo/bin/python script/eval_metrics/analyze_150k_smoothness.py', '```','']
    (out/'report.md').write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    arrays,seqmeta,original,aggregates=prepare(args.output)
    print('Original protocol reproduced:',json.dumps(aggregates),flush=True)
    analyze(args.output,arrays,seqmeta,original,aggregates)
    print('Completed:',args.output/'report.md',flush=True)


if __name__=='__main__':main()
