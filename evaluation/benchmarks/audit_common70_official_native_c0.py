#!/usr/bin/env python3
"""Inventory no-kp2d auto-evals and re-score a shortlist's native C0 on v7 GT.

Writes isolated audit artifacts, never auto-eval keeper streams. Historical
refit native W/WA is used ONLY for shortlisting; final rows use v7 native W/WA.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def inventory(runs):
    import yaml
    result = []
    for path in sorted(runs.glob('*/auto_eval/official_v7/metrics.json')):
        run = path.parents[2]
        config = run / 'resolved_config.yaml'
        if run.is_symlink() or not config.is_file():
            continue
        cfg = yaml.safe_load(config.read_text())
        mc = cfg['model']['model_cfg']
        if mc.get('disable_kp2d_in_reconstruction') is not True:
            continue
        for row in read(path).get('reports', []):
            source = Path(row['source_refit_report'])
            if not source.is_file():
                continue
            src = read(source)
            native = src.get('comparison', {}).get('ours_native_c0_source')
            if not native or not Path(native).is_file():
                continue
            vals = row['metrics']['detected_only']['both']
            w = src['comparison']['scopes']['both']['world_grounded_shared_yolo']['ours_native_c0']
            metrics = [vals['mpjpe_mm'], vals['pa_mpjpe_mm'], w['w_mpjpe_mm'], w['wa_mpjpe_mm']]
            if not all(isinstance(x, (float, int)) and math.isfinite(x) for x in metrics):
                continue
            result.append(dict(
                run=run.name, step=row['step'], config=str(config),
                train_modes=mc.get('train_modes'), encode_type=cfg['model']['pipeline']['endecoder'].get('encode_type'),
                camera_condition_mode=mc.get('camera_condition_mode'), kp2d_disabled=True,
                official_report=row['report'], native_refit_report=native,
                camera_v7=row['metrics']['detected_only'],
                refit_native={h: src['comparison']['scopes'][h]['world_grounded_shared_yolo']['ours_native_c0'] for h in ('both','left','right')},
                shortlist_score=math.prod(x/y for x,y in zip(metrics, (24.507447,5.453016,44.024196,16.391394)))**0.25,
            ))
    return sorted(result, key=lambda x:x['shortlist_score'])


def aggregate(rows):
    result = {}
    for metric, weight in [('w_mpjpe_mm','w_valid_hand_frames'),('wa_mpjpe_mm','wa_valid_hand_frames')]:
        pairs=[(r[metric],r[weight]) for r in rows if r.get(metric) is not None and r.get(weight,0)>0]
        total=sum(w for _,w in pairs)
        result[metric]=sum(v*w for v,w in pairs)/total if total else None
        result[weight]=total
    result['valid_hand_frames']=sum(r['valid_hand_frames'] for r in rows)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT.parent/'outputs/runs')
    parser.add_argument('--output',type=Path,default=ROOT/'ccfa-workfiles/common70_official_native_c0_audit')
    parser.add_argument('--top',type=int,default=16)
    parser.add_argument('--representatives',action='store_true')
    parser.add_argument('--inventory-only',action='store_true')
    parser.add_argument('--only',help='Exact run basename, optionally followed by :step')
    parser.add_argument('--exclude-run', action='append', default=[], help='Exclude run names containing this string (repeatable)')
    parser.add_argument('--encode-type', help='Restrict the motion representation before shortlisting')
    parser.add_argument('--native-report',type=Path,help='Re-score one standalone native-C0 report instead of the auto-eval inventory')
    parser.add_argument('--protocol-official-report',type=Path,help='Completed common70 official-v7 report used only for sequence/frame-count validation')
    args=parser.parse_args()
    candidates=inventory(args.runs)
    candidates=[r for r in candidates if not any(s in r['run'] for s in args.exclude_run)
                and (not args.encode_type or r['encode_type']==args.encode_type)]
    write(args.output/'inventory.json',candidates)
    chosen=candidates[:args.top]
    if args.representatives:
        seen={r['run'] for r in chosen}
        for r in candidates:
            if r['run'] not in seen:
                chosen.append(r); seen.add(r['run'])
    if args.only:
        chosen=[r for r in candidates if args.only in (r['run'],f"{r['run']}:{r['step']}")]
    if args.native_report:
        if not args.protocol_official_report:
            parser.error('--native-report requires --protocol-official-report')
        chosen=[dict(
            run=args.native_report.stem,
            step=0,
            native_refit_report=str(args.native_report.resolve()),
            official_report=str(args.protocol_official_report.resolve()),
            camera_v7=None,
            standalone_native_report=True,
        )]
    write(args.output/'shortlist.json',chosen)
    print(f'inventory={len(candidates)} shortlist={len(chosen)}',flush=True)
    if args.inventory_only:
        return

    import torch
    import h5py
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from script.eval_metrics.c0_rollout_metrics import prediction_rollout_features, camera_points_to_c0
    from script.eval_metrics.model_metrics import _get_mano_endecoder, masked_world_mpjpe_metrics_mm, valid_hand_mask
    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
    endecoder=_get_mano_endecoder(ROOT/'assets/mano_v1_2',torch.device('cpu'))
    gt_root=ROOT.parent/'outputs/shared_detector_eval/hot3d333_official_v7/official_gt_geometry'
    gt_cache={}
    def gt(seq):
        if seq not in gt_cache:
            payload=torch.load(gt_root/f'seq_{seq}.pt',map_location='cpu',weights_only=False)
            source=Path(payload['source_h5'])
            assert 'mano_hand_transl_v7' in str(source)
            assert payload['schema']=='hot3d_original_beta_corrected_left_shapedirs_v1'
            assert source.stat().st_mtime_ns==payload['source_mtime_ns']
            with h5py.File(source) as f:
                extrinsics=torch.from_numpy(f['T_w2c_raw'][...]).float().unsqueeze(0)
                mask=torch.from_numpy(f['mask/hand_valid_mask'][...]).bool()
            joints=payload['joints'].float()
            points=camera_points_to_c0(joints.unsqueeze(0),extrinsics)[0]
            gt_cache[seq]=(points,mask,extrinsics,source)
        return gt_cache[seq]

    outputs=[]
    for ri,r in enumerate(chosen):
        out=args.output/'rescored'/r['run']/f"step_{r['step']}.json"
        if out.is_file():
            outputs.append(read(out));continue
        try:
            src=read(r['native_refit_report'])
            official=read(r['official_report'])
            assert official['completed_sequences']==70
            assert official['selection']=='common70'
            assert 'mano_hand_transl_v7' in official['gt_reference_root']
            rows=(src.get('shared_yolo') or src)['per_seq']
            assert [str(x['seq']) for x in rows]==[str(s) for s in official['seqs']]
            official_rows={str(x['seq']):x for x in official['per_seq']}
            evaluated=[]
            for si,row in enumerate(rows):
                seq=str(row['seq'])
                prediction=torch.load(row['prediction'],map_location='cpu',weights_only=False)
                features,sources=prediction_rollout_features(prediction,{},torch.device('cpu'),'pred')
                if 'transl_c0' not in features:
                    raise ValueError('Only direct transl_c0 decoding is supported in this audit')
                # No GT values enter this prediction decode.
                with torch.inference_mode():
                    geom=endecoder.mano_forward(hand_pose=features['hand_pose'],betas=features['betas'],global_orient=features['global_orient_c0'],transl=features['transl_c0'])
                pred=canonicalize_mano21_joints(geom['joints'][0],geom['verts'][0]).detach().cpu()
                target,valid,extrinsics,gt_h5=gt(seq)
                sample=torch.load(row['sample'],map_location='cpu',weights_only=False)
                boxes=torch.as_tensor(sample['bbx_xys']).float()
                if boxes.ndim==4: boxes=boxes[0]
                length=min(len(pred),len(target),len(boxes))
                assert length==official_rows[seq]['frames']
                mask=valid_hand_mask({'mask':{'hand_valid_mask':valid[:length]}},boxes[:length],length)
                assert int(mask.sum())==official_rows[seq]['protocol_valid_hand_frames']
                assert torch.isfinite(pred[:length][mask]).all()
                result=dict(seq=seq,prediction=row['prediction'],gt_h5=str(gt_h5),feature_sources=sources,valid_hand_frames=int(mask.sum()),**masked_world_mpjpe_metrics_mm(pred[:length],target[:length],mask))
                result['per_hand']={}
                for hand,idx in [('left',0),('right',1)]:
                    hm=torch.zeros_like(mask);hm[:,idx]=mask[:,idx]
                    result['per_hand'][hand]=dict(valid_hand_frames=int(hm.sum()),**masked_world_mpjpe_metrics_mm(pred[:length],target[:length],hm))
                evaluated.append(result)
                if (si+1)%20==0: print(f'[{ri+1}/{len(chosen)}] {r["run"]} {r["step"]}: {si+1}/70',flush=True)
            assert len(evaluated)==70
            native={'both':aggregate(evaluated),**{h:aggregate([x['per_hand'][h] for x in evaluated]) for h in ['left','right']}}
            result=dict(r,native_v7=native,per_seq=evaluated,gt_target='official_v7_original_beta_corrected_left_shapedirs',prediction_route='direct_offset_aware_mano_decode_in_c0',prediction_uses_time_varying_gt_extrinsics=False)
            if r['camera_v7'] is not None:
                vals=[r['camera_v7']['both']['mpjpe_mm'],r['camera_v7']['both']['pa_mpjpe_mm'],native['both']['w_mpjpe_mm'],native['both']['wa_mpjpe_mm']]
                # Reference constants only set units: equal log weight to the four metrics.
                result['balanced_score']=math.prod(x/y for x,y in zip(vals,(24.507447,5.453016,44.024196,16.391394)))**.25
            write(out,result); outputs.append(result)
            print('COMPLETE',r['run'],r['step'],native['both'],flush=True)
        except Exception as exc:
            print('FAILED',r['run'],r['step'],repr(exc),flush=True)
            write(args.output/'failures'/f'{r["run"]}_{r["step"]}.json',dict(candidate=r,error=repr(exc)))
    # Include previous successful batches in final ranking.
    eligible={(r['run'],r['step']) for r in candidates}
    if args.native_report:
        eligible={(r['run'],r['step']) for r in chosen}
    outputs=[read(p) for p in (args.output/'rescored').glob('*/*.json')]
    outputs=[r for r in outputs if (r['run'],r['step']) in eligible]
    outputs.sort(key=lambda x:x.get('balanced_score', float('inf')))
    write(args.output/'ranking.json',outputs)
    for r in outputs[:20]:
        print(r['run'],r['step'],'cam',None if r['camera_v7'] is None else r['camera_v7']['both'],'native',r['native_v7']['both'],flush=True)


if __name__=='__main__':
    main()
