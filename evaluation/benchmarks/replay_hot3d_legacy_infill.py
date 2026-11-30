"""Replay the frozen legacy W=60.36 protocol with a different checkpoint.

Reuse the old, already strict-cleared input samples verbatim. Do not regenerate
the common manifest or filter it using the new model's prediction quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LEGACY = Path("hot3d_diffusion_inpaint_abs_single_anchor/gtsidecar_hawor_visibility/"
              "epoch29-val_loss_total1310.0735/ddim2_seed1234")
MANIFEST = ROOT / "reports" / LEGACY / "hawor/all_predictable_total/common_right_manifest.json"
OLD_SOURCE = ROOT / "outputs" / LEGACY / "diffusion_inpaint_source/run"
OLD_ROLLOUT = ROOT / "outputs" / LEGACY / "c0_abs_all_predictable/run"
SOURCE_NAME = "ours_diffusion_inpaint_all"
ROLLOUT_NAME = "ours_diffusion_inpaint_c0_abs_all_predictable"
GT_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v7")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pred_dir(run, seq, name):
    return run / "hot3d/test" / f"seq_{seq}" / "predictions" / name


def audit_input(sample, row):
    import torch

    assert int(sample["length"]) == row["length"]
    assert sample["meta"]["sequence_id"] == row["sequence_id"]
    missing = torch.as_tensor(sample["strict_missing_mask"]).bool()
    assert not torch.as_tensor(sample["f_imgseq"])[missing].any()
    assert not torch.as_tensor(sample["bbx_xys"])[missing].any()
    assert not torch.as_tensor(sample["kp2d"])[missing].any()
    for key in ("has_bbx_mask", "has_f_imgseq_mask"):
        assert not torch.as_tensor(sample["mask"][key])[missing].any()
    for gap in row["segments"]:
        start, end, side = gap["start"], gap["end_exclusive"], gap["side_index"]
        assert side == 1 and end - start == gap["length"] <= 60
        assert missing[start:end, side].all()
        anchor = gap["left_anchor"] if gap["left_anchor"] is not None else gap["right_anchor"]
        assert anchor is not None and not missing[anchor, side]
    return int(missing.sum())


def check_checkpoint_keys(model, incompatible):
    # Recovery checkpoints deliberately omit frozen MANO assets and DINOv2;
    # instantiate_model has already loaded these from the configured local files.
    allowed = ("pipeline.endecoder.mano_layer_", "pipeline.endecoder.anatomy_axis_layers.",
               "pipeline.scene_encoder.rgb_encoder.", "scene_encoder.rgb_encoder.")
    params = dict(model.named_parameters(remove_duplicate=False))
    invalid = [key for key in incompatible["missing_keys"]
               if not key.startswith(allowed) or (key in params and params[key].requires_grad)]
    if invalid or incompatible["unexpected_keys"]:
        raise RuntimeError(f"Checkpoint architecture mismatch: missing={invalid}, "
                           f"unexpected={incompatible['unexpected_keys']}")
    print(f"[checkpoint] trainable weights complete; "
          f"{len(incompatible['missing_keys'])} frozen asset entries loaded externally", flush=True)


def infer(args, rows):
    import torch
    from demo.common import compose_config, instantiate_model, load_pt
    from script.eval_metrics.diffusion_steps import configure_model_diffusion_steps
    from script.eval_metrics.run_hot3d_diffusion_inpaint_model import prediction_current, run_one

    pending = []
    for row in rows:
        seq = row["seq"]
        source = pred_dir(OLD_SOURCE, seq, SOURCE_NAME)
        old_meta = read(source / "diffusion_inpaint_meta.json")
        assert old_meta["protocol"] == "regression_x0_clamped_ddim_inpaint"
        assert old_meta["diffusion_steps"] == 2 and old_meta["seed"] == 1234 + int(seq)
        sample = load_pt(source / "sample.pt")
        cleared = audit_input(sample, row)
        signature = sha256(source / "sample.pt")
        dest = pred_dir(args.out / "source/run", seq, SOURCE_NAME)
        replay_path = dest / "legacy_replay_audit.json"
        if (prediction_current(dest, args.ckpt, diffusion_steps=2,
                               seed=old_meta["seed"], force=False)
                and replay_path.is_file()
                and read(replay_path)["sample_sha256"] == signature):
            print(f"[reuse] seq_{seq}", flush=True)
            continue
        pending.append((row, source, dest, old_meta, signature, cleared))
    if not pending:
        return
    cfg_args = argparse.Namespace(
        exp=None, ckpt_path=args.ckpt,
        scene_local_repo_path=str(ROOT / "checkpoint/dinov2"),
        scene_local_checkpoint_path=str(ROOT / "checkpoint/dinov2_vitl14_pretrain.pth"),
        text_local_pretrained_path=str(ROOT / "checkpoint/models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"),
        text_cache_dir=str(ROOT / "checkpoint"), text_local_files_only=True,
    )
    model, incompatible = instantiate_model(compose_config(cfg_args), args.ckpt, torch.device(args.device))
    write(args.out / "checkpoint_load.json", incompatible)
    check_checkpoint_keys(model, incompatible)
    configure_model_diffusion_steps(model, 2)
    for i, (row, source, dest, old_meta, signature, cleared) in enumerate(pending, 1):
        torch.manual_seed(old_meta["seed"])
        run_one(model, source, dest, torch.device(args.device), args.ckpt,
                diffusion_steps=2, seed=old_meta["seed"])
        current = read(dest / "diffusion_inpaint_meta.json")
        assert current["audit"]["known_hand_frames"] == old_meta["audit"]["known_hand_frames"]
        assert current["audit"]["known_x0_max_abs_error"] == 0
        assert sha256(source / "sample.pt") == signature
        write(dest / "legacy_replay_audit.json", {
            "seq": row["seq"], "source_sample": str(source / "sample.pt"),
            "sample_sha256": signature, "cleared_hand_frames": cleared,
            "old_known_hand_frames": old_meta["audit"]["known_hand_frames"],
            "new_known_hand_frames": current["audit"]["known_hand_frames"],
            "manifest_sha256": sha256(MANIFEST),
        })
        print(f"[replay {i}/{len(pending)}] seq_{row['seq']}", flush=True)


def score(args, rows):
    from script.eval_metrics.build_hot3d_c0_abs_single_anchor import build_one
    from script.eval_metrics.probe_hot3d_invisible_masks import RawManoRuntime

    runtime = RawManoRuntime(ROOT / "assets/mano_v1_2")
    for row in rows:
        result = build_one(
            row=row, manifest_path=MANIFEST,
            source_run=args.out / "source/run", source_prediction_name=SOURCE_NAME,
            output_run=args.out / "rollout/run", output_prediction_name=ROLLOUT_NAME,
            direction="all_predictable", runtime=runtime, force=False,
        )
        assert result["emitted_hand_frames"] == row["selected_frames"]
        assert not result["skipped_segments"]
    for label, run in (("old_rescored", OLD_ROLLOUT), ("current", args.out / "rollout/run")):
        command = [
            sys.executable, str(ROOT / "script/eval_metrics/probe_hot3d_invisible_masks.py"),
            "--run-root", str(run), "--prediction-name", ROLLOUT_NAME,
            "--gt-h5-root", str(GT_ROOT), "--anchored-manifest", str(MANIFEST),
            "--anchored-report-only", "--gt-cache-dir", str(args.out / "gt_cache"),
            "--out-json", str(args.out / f"{label}_worldmetrics.json"),
        ]
        print("[score] " + " ".join(command), flush=True)
        with (args.out / f"{label}_score.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    old = read(args.out / "old_rescored_worldmetrics.json")["aggregate"]["anchored_anchor_all"]
    new = read(args.out / "current_worldmetrics.json")["aggregate"]["anchored_anchor_all"]
    archived = read(ROOT / "reports" / LEGACY / "hawor/all_predictable_total/ours_worldmetrics.json")["aggregate"]["anchored_anchor_all"]
    for key in ("c0_w_mpjpe_mm", "c0_wa_mpjpe_mm", "mpjpe_abs_mm", "pa_mpjpe_mm"):
        assert abs(old[key] - archived[key]) < 0.01, (key, old[key], archived[key])
    for result in (old, new):
        assert result["hand_frames"] == result["evaluable_hand_frames"] == 1485
        assert result["aligned_evaluable_hand_frames"] == 1485
        assert result["segments"] == result["aligned_segments"] == 108
    summary = {"checkpoint": str(args.ckpt), "manifest": str(MANIFEST),
               "manifest_sha256": sha256(MANIFEST), "sequence_count": len(rows),
               "input": "identical archived strict-cleared GT-aug HaMeR samples",
               "inference": "regression-clamped DDIM-2, per-sequence seed 1234+seq",
               "rollout": "absolute transl_c0, left-preferred single predicted GO anchor; no fusion",
               "old_archived": archived, "old_rescored": old, "current": new}
    write(args.out / "comparison.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--phase", choices=("infer", "score", "all"), default="all")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.ckpt, args.out = args.ckpt.resolve(), args.out.resolve()
    assert args.ckpt.is_file()
    if args.out == OLD_SOURCE or OLD_SOURCE in args.out.parents or args.out == OLD_ROLLOUT or OLD_ROLLOUT in args.out.parents:
        raise ValueError("Never write into the archived experiment")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = read(MANIFEST)
    assert (manifest["sequence_count"], manifest["selected_segments"], manifest["selected_frames"]) == (79, 108, 1485)
    rows = manifest["sequences"]
    if args.limit is not None:
        if args.phase != "infer" or args.limit <= 0:
            parser.error("--limit is only for a positive-size inference smoke test")
        rows = rows[:args.limit]
    if args.phase in ("infer", "all"):
        infer(args, rows)
    if args.phase in ("score", "all"):
        score(args, rows)


if __name__ == "__main__":
    main()
