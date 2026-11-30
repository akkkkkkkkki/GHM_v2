#!/usr/bin/env python3
"""Compare decoded v6-refit and official v7 targets on identical test support."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.decompose_camera_reconstruction import load_pt, unbatch, write_csv
from script.eval_metrics.diagnose_camera_position_bias import fields
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.h5_sample import load_h5_sample
from script.eval_metrics.model_metrics import _get_mano_endecoder, load_mano_params, geom_from_params, valid_hand_mask, HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair-manifest", type=Path, required=True)
    p.add_argument("--legacy-root", type=Path, required=True)
    p.add_argument("--pre-camera-root", type=Path)
    p.add_argument("--gt-cache-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads(args.pair_manifest.read_text())
    source = {m: {str(r["seq"]): r for r in json.loads(Path(path).read_text())["per_seq"]} for m, path in manifest.items()}
    seqs = sorted(next(iter(source.values())), key=int)
    if any(set(v) != set(seqs) for v in source.values()):
        raise ValueError("Sequence set mismatch")
    endecoder = _get_mano_endecoder(ROOT / "assets/mano_v1_2", torch.device("cpu"))
    target_arrays, metrics, per_clip, target_clip_rows = {}, {}, [], []
    for ix, seq in enumerate(seqs, 1):
        row = next(iter(source.values()))[seq]
        gt_path = Path(row["gt_h5"])
        legacy_path = args.legacy_root / f"seq_{seq}.h5"
        official = load_h5_sample(gt_path)
        legacy = load_h5_sample(legacy_path)
        if official.get("join_key") != legacy.get("join_key") or official["meta"]["sequence_id"] != legacy["meta"]["sequence_id"]:
            raise ValueError("Target sequences do not match")
        if not np.array_equal(official["meta"]["raw_frame_ids"], legacy["meta"]["raw_frame_ids"]):
            raise ValueError("Target frames do not match")
        if not legacy.get("hot3d_left_beta_refit_complete", False):
            raise ValueError("Incomplete refit package")
        cache = load_pt(args.gt_cache_root / f"seq_{seq}.pt")
        if cache["schema"] != HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA or cache["source_h5"] != str(gt_path) or cache["source_mtime_ns"] != gt_path.stat().st_mtime_ns:
            raise ValueError("Invalid official GT cache")
        gt = unbatch(cache["joints"], 4).double()
        old_geom = geom_from_params(endecoder, load_mano_params(legacy["mano_params_c"], torch.device("cpu")))
        old = canonicalize_mano21_joints(old_geom["joints"], old_geom["verts"]).double()
        target_delta = (old[..., 0, :] - gt[..., 0, :]).numpy() * 1000
        transl_delta = (np.asarray(legacy["mano_params_c"]["transl"]) - np.asarray(official["mano_params_c"]["transl"])) * 1000
        target_components = {"decoded_wrist_shift": target_delta, "mano_transl_shift": transl_delta}
        world_projected_gt = None
        if args.pre_camera_root is not None:
            before = load_h5_sample(args.pre_camera_root / f"seq_{seq}.h5")
            if before.get("join_key") != official.get("join_key") or not np.array_equal(before["meta"]["raw_frame_ids"], official["meta"]["raw_frame_ids"]):
                raise ValueError("Pre-camera target correspondence differs")
            before_geom = geom_from_params(endecoder, load_mano_params(before["mano_params_c"], torch.device("cpu")))
            raw_legacy_geom = geom_from_params(endecoder, load_mano_params(official["mano_params_c"], torch.device("cpu")))
            original_legacy_root = raw_legacy_geom['joints'][...,0,:].double()
            before_root = before_geom['joints'][...,0,:].double()
            target_components.update({
                "legacy_shapedirs_shift": (original_legacy_root-gt[...,0,:]).numpy()*1000,
                "beta_refit_shift": (before_root-original_legacy_root).numpy()*1000,
                "camera_from_world_shift": (old[...,0,:]-before_root).numpy()*1000,
            })
            recovered = sum(target_components[k] for k in ('legacy_shapedirs_shift','beta_refit_shift','camera_from_world_shift'))
            if not np.allclose(recovered,target_delta,atol=1e-8,rtol=0):raise ValueError("Target decomposition does not add up")
            world_corrected = geom_from_params(endecoder, load_mano_params(official['mano_params_w'],torch.device('cpu')),corrected_left=True)
            world_legacy = geom_from_params(endecoder, load_mano_params(official['mano_params_w'],torch.device('cpu')))
            world_refit = geom_from_params(endecoder, load_mano_params(legacy['mano_params_w'],torch.device('cpu')))
            extrinsics = torch.as_tensor(official['T_w2c_raw']).double()
            def to_camera(points):
                return torch.einsum('fij,fhkj->fhki',extrinsics[:,:3,:3],points.double())+extrinsics[:,None,None,:3,3]
            world_projected_gt = to_camera(canonicalize_mano21_joints(world_corrected['joints'],world_corrected['verts']))
            legacy_projected = to_camera(world_legacy['joints'])[...,0,:]
            refit_projected = to_camera(world_refit['joints'])[...,0,:]
            corrected_projected = world_projected_gt[...,0,:]
            delta_world = world_corrected['joints'][...,0,:].double()-world_legacy['joints'][...,0,:].double()
            delta_camera = gt[...,0,:]-original_legacy_root
            pivot_correction = torch.einsum('fij,fhj->fhi',extrinsics[:,:3,:3],delta_world)-delta_camera
            target_components.update({
                'legacy_world_camera_residual': (legacy_projected-original_legacy_root).numpy()*1000,
                'v7_world_camera_residual': (corrected_projected-gt[...,0,:]).numpy()*1000,
                'refit_world_camera_residual': (refit_projected-old[...,0,:]).numpy()*1000,
                'refit_world_vs_corrected_world': (refit_projected-corrected_projected).numpy()*1000,
                'pivot_formula_residual': (corrected_projected-gt[...,0,:]-pivot_correction).numpy()*1000,
            })
        reference = None
        for model, rows in source.items():
            row = rows[seq]; pred_path = Path(row["prediction"]); payload = load_pt(pred_path)
            input_path = pred_path.parents[2] / "inputs/detector/sample.pt"
            if not input_path.exists():input_path = Path(payload["sample_path"])
            inp = load_pt(input_path); bbox = unbatch(inp["bbx_xys"], 3)
            mask = valid_hand_mask(official, bbox, row["frames"])
            if int(mask.sum()) != row["valid_hand_frames"]:raise ValueError("Scoring support differs")
            if reference is None:
                reference = mask
                for hand, h in (("left",0),("right",1)):
                    for scope in (hand,"both"):
                        for component,array in target_components.items():
                            target_arrays.setdefault(scope,{}).setdefault(component,[]).append(array[:,h][mask[:,h]])
                    if mask[:,h].any():
                        target_clip_rows.append({"seq":seq,"hand":hand,"recording":official['meta'].get('hot3d_sequence_id'),"valid_hand_frames":int(mask[:,h].sum()),**{f"{component}_{k}":v for component,array in target_components.items() for k,v in fields(array[:,h][mask[:,h]]).items()}})
            elif not torch.equal(reference,mask):raise ValueError("Paired support differs")
            geom = payload["pred_geom_c"]
            pred = canonicalize_mano21_joints(unbatch(geom["joints"],4),unbatch(geom["verts"],4)).double()
            targets=[("official_v7",gt),("legacy_v6_refit",old)]
            if world_projected_gt is not None:targets.append(('official_world_projected_diagnostic',world_projected_gt))
            for target, truth in targets:
                errors = torch.linalg.vector_norm(pred-truth,dim=-1).numpy()*1000
                signed = (pred[...,0,:]-truth[...,0,:]).numpy()*1000
                for hand,h in (("left",0),("right",1)):
                    selection=mask[:,h].numpy()
                    if not selection.any():continue
                    selected = {"wrist_l2_mm":errors[:,h,0][selection],"mpjpe_mm":errors[:,h].mean(-1)[selection],"wrist_x_bias_mm":signed[:,h,0][selection]}
                    per_clip.append({"model":model,"target":target,"seq":seq,"recording":official["meta"].get("hot3d_sequence_id"),"hand":hand,"valid_hand_frames":int(selection.sum()),**{k:float(v.mean()) for k,v in selected.items()}})
                    for scope in (hand,"both"):
                        for key,value in selected.items():metrics.setdefault((model,target,scope),{}).setdefault(key,[]).append(value)
        if ix%10==0 or ix==len(seqs):print(f"[{ix}/{len(seqs)}] decoded v6-refit targets and rescored both models",flush=True)
    target_summary=[]
    for hand,components in target_arrays.items():
        target_summary.append({"hand":hand,**{f"{component}_{k}":v for component,values in components.items() for k,v in fields(np.concatenate(values)).items()}})
    summary=[{"model":model,"target":target,"hand":hand,"valid_hand_frames":sum(len(v) for v in values['wrist_l2_mm']),**{k:float(np.concatenate(v).mean()) for k,v in values.items()}} for (model,target,hand),values in metrics.items()]
    args.output_root.mkdir(parents=True,exist_ok=True)
    output={"source_reports":manifest,"legacy_target_root":str(args.legacy_root),"pre_camera_root":str(args.pre_camera_root) if args.pre_camera_root else None,"completed_sequences":len(seqs),"target_shifts":target_summary,"summary":summary,"notes":["The v6-refit counterpart TEST files use the training target convention; this does not mean these test clips appeared in training.","Both models were rescored on the same official valid/detector support; only the target geometry changes.","Primary paper results remain the official-v7 scores. Legacy scores are diagnostics only.","When enabled, target-shift vectors decompose into legacy-shapedirs decoding, beta refit, and camera-from-world processing; their signed vectors add exactly."]}
    (args.output_root/'results.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    write_csv(args.output_root/'target_shifts.csv',target_summary);write_csv(args.output_root/'summary.csv',summary);write_csv(args.output_root/'per_clip.csv',per_clip)
    write_csv(args.output_root/'target_shifts_per_clip.csv',target_clip_rows)
    print(json.dumps({"target_shifts":target_summary,"summary":[r for r in summary if r['hand']=='both']},indent=2),flush=True)


if __name__=='__main__':main()
