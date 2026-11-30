#!/usr/bin/env python3
"""Read saved TensorBoard scalars and official-v7 reports; no model inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

TAGS = [
    'train/loss_step', 'train/regression/loss_step', 'train/diffusion/loss_step',
    'train/regression/simple_loss_step', 'train/diffusion/simple_loss_step',
    'train/regression/transl_c_loss_step', 'train/diffusion/transl_c_loss_step',
    'train/regression/cr_j3d_loss_step', 'train/diffusion/cr_j3d_loss_step',
    'train/regression/transl_c0_loss_step', 'train/diffusion/transl_c0_loss_step',
    'lr-AdamW/pg1', 'epoch',
]
METRICS = ['mpjpe_abs_mm','mpjpe_root_relative_mm','pa_mpjpe_mm','cam_rte_percent','cam_accel_error_mps2']
WINDOWS = [(0,1000),(1000,5000),(5000,10000),(10000,20000),(20000,30000),(40000,50000),
           (90000,100000),(100000,110000),(120000,130000),(140000,150000),
           (190000,200000),(290000,300000),(380000,390000),(570000,580000)]
SHORT = {'Full42':'Full dual s42 (8x16)', 'Full seed43':'Full dual s43 (4x32)',
         'Regression-only full data':'Full reg s42 (8x16)',
         'HOT3D A regression no span':'HOT3D A: reg, no span',
         'HOT3D B regression span':'HOT3D B: reg, span',
         'HOT3D C dual span':'HOT3D C: dual, span'}


def write_csv(path, rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def read_events(run):
    records={tag:{} for tag in TAGS}; info=[]; overwritten=defaultdict(int)
    for path in sorted(run.glob('tb_logs/**/events.out.tfevents.*')):
        count=0; first=None; last=None
        for event in LegacyEventFileLoader(str(path)).Load():
            for value in event.summary.value:
                if value.tag not in records or not value.HasField('simple_value'):continue
                count+=1; step=int(event.step); point=(float(event.wall_time),float(value.simple_value))
                if step in records[value.tag]:overwritten[value.tag]+=1
                if step not in records[value.tag] or point[0]>=records[value.tag][step][0]:records[value.tag][step]=point
                first=step if first is None else min(first,step);last=step if last is None else max(last,step)
        info.append({'path':str(path),'size_bytes':path.stat().st_size,'selected_events':count,'first_step':first,'last_step':last})
    return records,info,dict(overwritten)


def stat(values):
    a=np.asarray(values,dtype=float)
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'p10':float(np.quantile(a,.1)),'p90':float(np.quantile(a,.9)),
            'std':float(a.std()),'nonfinite':int((~np.isfinite(a)).sum())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    args=parser.parse_args();args.output_root.mkdir(parents=True,exist_ok=True)
    runs=json.loads(args.runs.read_text());all_events={};event_info={};configs={};eval_rows=[];eval_support={}
    scalar_rows=[];window_rows=[];bin_rows=[];lr_rows=[]
    for name,path in runs.items():
        run=Path(path); records,files,duplicates=read_events(run);all_events[name]=records
        cfg=yaml.safe_load((run/'resolved_config.yaml').read_text());configs[name]=cfg
        event_info[name]={'files':files,'duplicates_resolved_by_latest_wall_time':duplicates,
                          'training_config':cfg.get('train'),'runtime_config':cfg.get('runtime'),
                          'train_modes':cfg['model']['model_cfg']['train_modes'],
                          'sources':[s.get('name') for s in cfg['data']['train_sources']],
                          'config_sha256':hashlib.sha256((run/'resolved_config.yaml').read_bytes()).hexdigest()}
        for tag,points in records.items():
            for step,(wall,value) in sorted(points.items()):scalar_rows.append({'run':name,'tag':tag,'step':step,'wall_time':wall,'value':value})
            for lo,hi in WINDOWS:
                selected=[v for s,(_,v) in points.items() if lo<=s<hi]
                if selected:window_rows.append({'run':name,'tag':tag,'start_step':lo,'end_step_exclusive':hi,**stat(selected)})
            buckets=defaultdict(list)
            for step,(_,value) in points.items():buckets[step//1000].append(value)
            for bucket,values in sorted(buckets.items()):bin_rows.append({'run':name,'tag':tag,'start_step':bucket*1000,'end_step_exclusive':(bucket+1)*1000,**stat(values)})
        for milestone in [1000,5000,10000,30000,50000,100000,150000,300000,580000]:
            valid=[s for s in records['lr-AdamW/pg1'] if s<milestone]
            if valid and milestone- max(valid)<=1000:
                s=max(valid);ep=records['epoch'].get(s,(None,None))[1]
                lr_rows.append({'run':name,'milestone':milestone,'logged_step':s,'learning_rate':records['lr-AdamW/pg1'][s][1],'epoch':ep})
        for report_path in sorted(run.glob('auto_eval/official_v7/step_*/ours_common70.json')):
            report=json.loads(report_path.read_text());step=int(report_path.parent.name.removeprefix('step_'))
            if report.get('completed_sequences')!=70 or report.get('expected_sequences')!=70:raise ValueError(f'Incomplete report {report_path}')
            agg=report['aggregate'];support=sorted((str(r['seq']),r['frames'],r['valid_hand_frames'],r['per_hand']['left']['valid_hand_frames'],r['per_hand']['right']['valid_hand_frames']) for r in report['per_seq'])
            digest=hashlib.sha256(json.dumps(support).encode()).hexdigest();eval_support.setdefault(digest,[]).append((name,step))
            eval_rows.append({'run':name,'step':step,**{k:agg.get(k) for k in METRICS},'valid_hand_frames':agg['valid_hand_frames'],'support_count_sha256':digest,'report':str(report_path)})
        print(f'{name}: {len(records["train/loss_step"])} total-loss points, last step {max(records["train/loss_step"],default=None)}; {sum(r["run"]==name for r in eval_rows)} reports',flush=True)

    eval_rows.sort(key=lambda r:(r['run'],r['step']))
    summaries={}
    for name in runs:
        rows=[r for r in eval_rows if r['run']==name]; bounded=[r for r in rows if r['step']<=150000]
        if not rows:continue
        summaries[name]={'first_eval':rows[0],'last_eval':rows[-1],
                         'best_mpjpe_through150k':min(bounded,key=lambda r:r['mpjpe_abs_mm']) if bounded else None,
                         'best_pa_through150k':min(bounded,key=lambda r:r['pa_mpjpe_mm']) if bounded else None,
                         'best_mpjpe_all':min(rows,key=lambda r:r['mpjpe_abs_mm']),
                         'eval_windows':{}}
        for lo,hi in [(10000,50000),(60000,100000),(110000,150000),(100000,150000)]:
            selected=[r for r in rows if lo<=r['step']<=hi]
            if len(selected)<2:continue
            slopes={k:float(np.polyfit([r['step']/10000 for r in selected],[r[k] for r in selected],1)[0]) for k in METRICS if all(r[k] is not None for r in selected)}
            summaries[name]['eval_windows'][f'{lo}-{hi}']={'count':len(selected),'start':selected[0],'end':selected[-1],'slope_per10k':slopes}
    output={'created_utc':datetime.now(timezone.utc).isoformat(),'runs':runs,'events':event_info,'summaries':summaries,
            'support_count_groups':[{'sha256':k,'runs_and_steps':v} for k,v in eval_support.items()],
            'loss_windows':window_rows,'learning_rates':lr_rows,
            'notes':['All existing official_v7 results are used unchanged, per user instruction to defer the GT-conversion issue.',
                     'HOT3D C versus Full compares dual mode and span masking at matched global batch128 and optimizer steps. Full43 matches 4x32 packing but uses seed43; Full42 matches seed42 but uses8x16 packing.',
                     'Training losses are measured on different training distributions; their absolute scales do not compare generalization or optimization difficulty on a shared dataset.',
                     'Dual total loss sums regression and diffusion; do not compare it directly with regression-only total loss as if objectives were equal.',
                     'Logged minibatch values use TensorBoard step scalars, deduplicated by most recent wall time. Window means are descriptive, not population loss estimates.',
                     'HOT3D runs end at150k by budget; later behavior is unobserved. No claim of complete convergence follows from stopping.',
                     'Data quantity and source diversity change together. These runs do not isolate pure data-volume scaling.']}
    (args.output_root/'analysis.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    write_csv(args.output_root/'eval_curves.csv',eval_rows);write_csv(args.output_root/'loss_scalars.csv',scalar_rows)
    write_csv(args.output_root/'loss_windows.csv',window_rows);write_csv(args.output_root/'loss_bins_1k.csv',bin_rows);write_csv(args.output_root/'learning_rates.csv',lr_rows)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors={'HOT3D C dual span':'#D97706','Full42':'#2563EB','Full seed43':'#059669','HOT3D A regression no span':'#9333EA','HOT3D B regression span':'#DB2777','Regression-only full data':'#475569'}
    main_names=['HOT3D C dual span','Full42','Full seed43']
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for name in main_names:
        rows=[r for r in eval_rows if r['run']==name and r['step']<=150000]
        for ax,key,title in [(axes[0,0],'mpjpe_abs_mm','HOT3D test MPJPE'),(axes[0,1],'pa_mpjpe_mm','HOT3D test PA-MPJPE')]:
            ax.plot([r['step']/1000 for r in rows],[r[key] for r in rows],marker='o',ms=3,color=colors[name],label=SHORT[name]);ax.set_title(title);ax.set_ylabel('mm (lower is better)')
        for ax,tag,title in [(axes[1,0],'train/loss_step','Training total loss: 1k-step means'),(axes[1,1],'train/regression/loss_step','Training regression loss: 1k-step means')]:
            rows=[r for r in bin_rows if r['run']==name and r['tag']==tag and r['end_step_exclusive']<=150000]
            ax.plot([(r['start_step']+500)/1000 for r in rows],[r['mean'] for r in rows],color=colors[name],label=SHORT[name]);ax.set_title(title);ax.set_yscale('log');ax.set_ylabel('Loss on each run\'s own training data')
    for ax in axes.flat:ax.set_xlabel('Optimizer steps (k)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('HOT3D-only vs full-data dual-mode training | global batch 128\nSame step budget; seed / per-GPU batch differences retained in legend',fontsize=12)
    fig.savefig(args.output_root/'learning_curves.png',dpi=180);fig.savefig(args.output_root/'learning_curves.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for name in runs:
        rows=[r for r in eval_rows if r['run']==name]
        for ax,key in zip(axes,['mpjpe_abs_mm','pa_mpjpe_mm']):ax.plot([r['step']/1000 for r in rows],[r[key] for r in rows],color=colors[name],label=SHORT[name],lw=1.5)
    for ax,title in zip(axes,['MPJPE','PA-MPJPE']):ax.set_title(title);ax.set_xlabel('Optimizer steps (k)');ax.set_ylabel('mm');ax.axvline(150,color='grey',ls=':',lw=1);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Observed training trajectories; HOT3D-only stops at150k (no extrapolation)')
    fig.savefig(args.output_root/'all_runs.png',dpi=180);fig.savefig(args.output_root/'all_runs.pdf');plt.close(fig)
    print(f'Saved analysis, CSVs and PNG/PDF figures to {args.output_root}',flush=True)


if __name__=='__main__':main()
