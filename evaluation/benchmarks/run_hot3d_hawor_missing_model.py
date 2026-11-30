from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import compose_config, instantiate_model  # noqa: E402
from dataset.hand_dataset import (  # noqa: E402
    load_external_visual_sidecar,
    preserve_reference_visual_condition,
)
from script.eval_metrics.direct_regression import resolve_device, run_one  # noqa: E402
from script.eval_metrics.materialize_reconstruction_samples import (  # noqa: E402
    DEFAULT_EGODEX_RAW_ROOT,
    materialize_one,
)


DEFAULT_CHECKPOINT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/outputs/runs/"
    "cam0_rel_c0_vel_mix_120_6_hamer_gtaug50_yolo50_pred_cam_direct_20260726_162539/"
    "checkpoints/epoch64-val_loss_total591.6783.ckpt"
)
DEFAULT_PACKAGES_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5_hamer_v4"
)


def resolve_hot3d_visual_sidecar(
    root: Path,
    split: str,
    seq: str,
) -> Path:
    candidates = (
        root / "hot3d" / split / f"hot3dclip_{seq}.h5",
        root / split / f"hot3dclip_{seq}.h5",
        root / f"hot3dclip_{seq}.h5",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"No HOT3D visual sidecar for seq={seq}, split={split}. Tried:\n{tried}"
    )


def attach_visual_sidecar(sample_path: Path, sidecar_path: Path) -> dict[str, int]:
    sample = torch.load(sample_path, map_location="cpu", weights_only=False)
    sidecar = load_external_visual_sidecar(sidecar_path)
    length = int(sample["length"])
    preserve_reference_visual_condition(sample)
    mask = sample.setdefault("mask", {})
    sidecar_mask = sidecar.get("mask")
    if not isinstance(sidecar_mask, dict):
        raise TypeError(f"Visual sidecar has no mask mapping: {sidecar_path}")

    for key in ("f_imgseq", "bbx_xys"):
        if key not in sidecar:
            raise KeyError(f"Visual sidecar has no {key}: {sidecar_path}")
        value = torch.as_tensor(sidecar[key]).clone()
        if value.ndim < 1 or int(value.shape[0]) != length:
            raise ValueError(
                f"Visual sidecar {key} length mismatch for {sample_path}: "
                f"sample={length}, sidecar={tuple(value.shape)}, path={sidecar_path}"
            )
        sample[key] = value

    for key in ("has_f_imgseq_mask", "has_bbx_mask"):
        if key not in sidecar_mask:
            raise KeyError(f"Visual sidecar has no mask/{key}: {sidecar_path}")
        value = torch.as_tensor(sidecar_mask[key]).bool().clone()
        if value.shape != (length, 2):
            raise ValueError(
                f"Visual sidecar mask/{key} must have shape {(length, 2)}, "
                f"got {tuple(value.shape)} in {sidecar_path}"
            )
        mask[key] = value

    sample["contains_f_imgseq"] = True
    sample["visual_condition_source"] = str(sidecar_path)
    torch.save(sample, sample_path)
    return {
        "f_imgseq_valid": int(mask["has_f_imgseq_mask"].sum().item()),
        "bbx_valid": int(mask["has_bbx_mask"].sum().item()),
    }


def strict_clear_missing_conditions(
    sample_path: Path,
    missing_frames: list[dict[str, object]],
) -> dict[str, int]:
    sample = torch.load(sample_path, map_location="cpu", weights_only=False)
    length = int(sample["length"])
    missing = torch.zeros(length, 2, dtype=torch.bool)
    for frame in missing_frames:
        frame_offset = int(frame["frame_offset"])
        side_index = int(frame["side_index"])
        if not (0 <= frame_offset < length and 0 <= side_index < 2):
            raise IndexError(
                f"Invalid missing slot ({frame_offset}, {side_index}) for {sample_path}"
            )
        missing[frame_offset, side_index] = True

    mask = sample.setdefault("mask", {})
    required = {
        "sample": [key for key in ("f_imgseq", "bbx_xys", "kp2d") if key not in sample],
        "mask": [
            key
            for key in ("has_f_imgseq_mask", "has_bbx_mask")
            if key not in mask
        ],
    }
    if required["sample"] or required["mask"]:
        raise RuntimeError(
            "Strict missing clear requires visual conditioning before masking; "
            f"missing sample keys={required['sample']}, mask keys={required['mask']} "
            f"in {sample_path}. Pass --visual-sidecar-root for sidecar-based packages."
        )
    f_imgseq = torch.as_tensor(sample["f_imgseq"]).clone()
    f_imgseq[missing] = 0
    sample["f_imgseq"] = f_imgseq
    has_f_imgseq = torch.as_tensor(mask["has_f_imgseq_mask"]).bool().clone()
    has_f_imgseq[missing] = False
    mask["has_f_imgseq_mask"] = has_f_imgseq

    bbx_xys = torch.as_tensor(sample["bbx_xys"]).clone()
    bbx_xys[missing] = 0
    sample["bbx_xys"] = bbx_xys
    has_bbx = torch.as_tensor(mask["has_bbx_mask"]).bool().clone()
    has_bbx[missing] = False
    mask["has_bbx_mask"] = has_bbx

    # A confidence channel makes the derived per-hand kp2d and wrist conditions
    # explicitly unavailable without invalidating the MANO supervision target.
    kp2d = torch.as_tensor(sample["kp2d"]).clone()
    if kp2d.shape[-1] == 2:
        confidence = torch.ones(*kp2d.shape[:-1], 1, dtype=kp2d.dtype)
        kp2d = torch.cat([kp2d, confidence], dim=-1)
    elif kp2d.shape[-1] < 3:
        raise ValueError(f"Unexpected kp2d shape {tuple(kp2d.shape)} in {sample_path}")
    kp2d[..., :2] = torch.where(
        missing[..., None, None],
        torch.zeros_like(kp2d[..., :2]),
        kp2d[..., :2],
    )
    kp2d[..., 2] = torch.where(
        missing[..., None],
        torch.zeros_like(kp2d[..., 2]),
        kp2d[..., 2],
    )
    sample["kp2d"] = kp2d

    sample["strict_missing_mask"] = missing
    sample["strict_missing_protocol"] = {
        "name": "hawor_projected_lt2_no_hand_visual",
        "cleared": [
            "f_imgseq",
            "has_f_imgseq_mask",
            "bbx_xys",
            "has_bbx_mask",
            "kp2d",
            "derived_wrist",
        ],
    }
    torch.save(sample, sample_path)
    return {
        "missing": int(missing.sum().item()),
        "f_imgseq_nonzero_after": int(
            (missing & (f_imgseq.abs().sum(dim=-1) > 0)).sum().item()
        ),
        "has_f_imgseq_after": int((missing & has_f_imgseq).sum().item()),
        "has_bbx_after": int((missing & has_bbx).sum().item()),
        "kp2d_conf_after": int(
            (missing[..., None] & (kp2d[..., 2] > 0)).sum().item()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Ours on every sequence in a HaWoR-style HOT3D missing manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT_DIR / "reports/hot3d_hawor_missing_manifest.json",
    )
    parser.add_argument("--ckpt-path", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--packages-root", type=Path, default=DEFAULT_PACKAGES_ROOT)
    parser.add_argument(
        "--visual-sidecar-root",
        type=Path,
        help=(
            "Optional HOT3D visual-condition sidecar root. Attaches f_imgseq, "
            "bbx_xys, and their masks before strict missing-frame clearing."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT_DIR / "outputs/hot3d_hawor_missing_eval",
    )
    parser.add_argument("--run-name", default="epoch64_hawor_missing")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--strict-clear-missing",
        action="store_true",
        help=(
            "Clear per-hand f_imgseq, bbox/CLIFF, kp2d, and derived wrist "
            "conditions at every manifest missing slot."
        ),
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    if args.shard_count < 1:
        raise ValueError("shard-count must be at least 1")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_by_seq = {
        str(row["seq"]): row for row in manifest["sequences"]
    }
    seqs = list(manifest_by_seq)
    if args.limit is not None:
        seqs = seqs[: args.limit]
    seqs = [
        seq
        for index, seq in enumerate(seqs)
        if index % args.shard_count == args.shard_index
    ]
    if not seqs:
        raise ValueError(f"No target sequences in {args.manifest}")

    args.ckpt_path = args.ckpt_path.expanduser().resolve()
    args.packages_root = args.packages_root.expanduser().resolve()
    if args.visual_sidecar_root is not None:
        args.visual_sidecar_root = args.visual_sidecar_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.egodex_raw_root = DEFAULT_EGODEX_RAW_ROOT
    args.out_root = args.output_root / "eval_out"
    args.text = None
    args.config_name = "config"
    args.exp = ""
    torch.manual_seed(args.seed)

    materialized: list[tuple[str, Path, Path]] = []
    strict_totals = {
        "missing": 0,
        "f_imgseq_nonzero_after": 0,
        "has_f_imgseq_after": 0,
        "has_bbx_after": 0,
        "kp2d_conf_after": 0,
    }
    for index, seq in enumerate(seqs, start=1):
        torch.manual_seed(args.seed + int(seq))
        data_dir = materialize_one(args, "hot3d", "test", seq, args.run_name)
        if args.visual_sidecar_root is not None:
            sidecar_path = resolve_hot3d_visual_sidecar(
                args.visual_sidecar_root,
                "test",
                seq,
            )
            attach_visual_sidecar(data_dir / "sample.pt", sidecar_path)
        if args.strict_clear_missing:
            strict_stats = strict_clear_missing_conditions(
                data_dir / "sample.pt",
                manifest_by_seq[seq]["frames"],
            )
            for key, value in strict_stats.items():
                strict_totals[key] += value
        prediction_dir = (
            args.output_root
            / "run"
            / "hot3d"
            / "test"
            / f"seq_{seq}"
            / "predictions"
            / "ours_infill_all"
        )
        prediction_path = prediction_dir / "predict_output.pt"
        if args.force or not prediction_path.is_file():
            materialized.append((seq, data_dir, prediction_dir))
        if index % 25 == 0 or index == len(seqs):
            print(
                f"[prepare {index}/{len(seqs)}] pending_predictions={len(materialized)}",
                flush=True,
            )

    if args.strict_clear_missing:
        print(f"[strict-clear audit] {strict_totals}", flush=True)
        if any(
            strict_totals[key]
            for key in (
                "f_imgseq_nonzero_after",
                "has_f_imgseq_after",
                "has_bbx_after",
                "kp2d_conf_after",
            )
        ):
            raise RuntimeError(
                f"Strict missing condition audit failed: {strict_totals}"
            )

    if not materialized:
        print("All requested predictions already exist.", flush=True)
        return

    device = resolve_device(args.device)
    config_args = argparse.Namespace(
        exp=None,
        ckpt_path=args.ckpt_path,
        scene_local_repo_path=str(ROOT_DIR / "checkpoint/dinov2"),
        scene_local_checkpoint_path=str(
            ROOT_DIR / "checkpoint/dinov2_vitl14_pretrain.pth"
        ),
        text_local_pretrained_path=str(
            ROOT_DIR
            / "checkpoint/models--t5-3b/snapshots/"
            "bed96aab9ee46012a5046386105ee5fd0ac572f0"
        ),
        text_cache_dir=str(ROOT_DIR / "checkpoint"),
        text_local_files_only=True,
    )
    model, _ = instantiate_model(
        compose_config(config_args),
        args.ckpt_path,
        device,
    )
    for index, (seq, data_dir, prediction_dir) in enumerate(materialized, start=1):
        torch.manual_seed(args.seed + int(seq))
        run_one(model, data_dir, prediction_dir, device, None)
        print(
            f"[predict {index}/{len(materialized)}] seq_{seq}",
            flush=True,
        )

    print(f"run_root={args.output_root / 'run'}", flush=True)


if __name__ == "__main__":
    main()
