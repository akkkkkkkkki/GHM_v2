#!/usr/bin/env python3
"""Prepare HaMeR motion observations for the Dyn-HaMR HMP infill benchmark.

The frozen HOT3D infill manifest defines which hand frames are observable and
which gaps are targets.  This adapter decodes the already-cached HaMeR token
for observable frames of both hands into MANO rotations and shape.  It
does not read target ground truth and does not rerun RGB inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_MANIFEST = Path(
    "/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill/protocols/"
    "hot3d_test_right_shared_yolo_offimage_v3.json"
)
DEFAULT_OUTPUT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill/"
    "dynhamr_hmp_shared_yolo_v1/inputs"
)
DEFAULT_HAMER_ROOT = ROOT / "thirdparty/hamer"
DEFAULT_HAMER_CKPT = DEFAULT_HAMER_ROOT / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
SCHEMA = "dynhamr_hmp_hot3d_input_v1"
SCRIPT_PATH = Path(__file__).resolve()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_npz(path: Path, **values: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **values)
    temporary.replace(path)


def row_mask(row: dict[str, Any], key: str) -> torch.Tensor:
    length = int(row["length"])
    result = torch.zeros(length, 2, dtype=torch.bool)
    indices = row[key]
    for side_index, side in enumerate(("left", "right")):
        values = torch.as_tensor(indices.get(side, []), dtype=torch.long)
        if values.numel():
            if int(values.min()) < 0 or int(values.max()) >= length:
                raise ValueError(f"seq_{row['seq']} {key}.{side} is out of range")
            result[values, side_index] = True
    return result


def target_mask(row: dict[str, Any]) -> torch.Tensor:
    result = torch.zeros(int(row["length"]), 2, dtype=torch.bool)
    for segment in row["segments"]:
        result[
            int(segment["start"]): int(segment["end_exclusive"]),
            int(segment["side_index"]),
        ] = True
    return result


def selected_rows(manifest: dict[str, Any], seqs: list[str] | None, limit: int | None):
    rows = list(manifest["sequences"])
    if seqs:
        requested = {str(value).removeprefix("seq_") for value in seqs}
        rows = [row for row in rows if str(row["seq"]) in requested]
        found = {str(row["seq"]) for row in rows}
        missing = sorted(requested - found)
        if missing:
            raise KeyError(f"Unknown sequence ids: {missing}")
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No sequences selected")
    return rows


def validate_row(row: dict[str, Any], checkpoint: Path) -> dict[str, int]:
    observed = row_mask(row, "observed_indices")
    target = target_mask(row)
    if bool((observed & target).any()):
        raise RuntimeError(f"seq_{row['seq']} leaks target frames into observations")
    frontend_path = Path(row["frontend"])
    if not frontend_path.is_file():
        raise FileNotFoundError(frontend_path)
    frontend = torch.load(frontend_path, map_location="cpu", weights_only=False)
    cached_checkpoint = Path(str(frontend.get("checkpoint", ""))).expanduser().resolve()
    if cached_checkpoint != checkpoint.resolve():
        raise RuntimeError(
            f"seq_{row['seq']} token checkpoint is {cached_checkpoint}, "
            f"requested {checkpoint.resolve()}"
        )
    length = int(row["length"])
    support = (
        torch.as_tensor(frontend["has_bbx_mask"]).bool()[:length]
        & torch.as_tensor(frontend["has_f_imgseq_mask"]).bool()[:length]
    )
    if bool((observed & ~support).any()):
        raise RuntimeError(f"seq_{row['seq']} observation support differs from HaMeR cache")
    two_sided = [segment for segment in row["segments"] if segment["context"] == "two_sided"]
    return {
        "observed_left": int(observed[:, 0].sum()),
        "observed_right": int(observed[:, 1].sum()),
        "target_left": int(target[:, 0].sum()),
        "target_right": int(target[:, 1].sum()),
        "two_sided_gaps": len(two_sided),
        "two_sided_frames": sum(int(segment["length"]) for segment in two_sided),
    }


def load_hamer_model(checkpoint: Path, hamer_root: Path, device: torch.device):
    from script.eval_metrics.shared_hamer_frontend import add_hamer_to_path

    add_hamer_to_path(hamer_root)
    import hamer.configs as hamer_configs

    hamer_configs.CACHE_DIR_HAMER = str(hamer_root / "_DATA")
    from hamer.models import load_hamer

    model, _cfg = load_hamer(str(checkpoint), init_renderer=False)
    return model.to(device).eval()


def prepare_row(
    row: dict[str, Any],
    *,
    model: Any,
    device: torch.device,
    batch_size: int,
    output_dir: Path,
    manifest_path: Path,
    checkpoint: Path,
    force: bool,
) -> None:
    from script.eval_metrics.hamer_tokenout import decode_token_out

    seq = str(row["seq"])
    out_path = output_dir / f"seq_{seq}.npz"
    audit_path = output_dir / f"seq_{seq}.json"
    frontend_path = Path(row["frontend"]).resolve()
    identity = {
        "schema": SCHEMA,
        "seq": seq,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "frontend": str(frontend_path),
        "frontend_size": frontend_path.stat().st_size,
        "frontend_mtime_ns": frontend_path.stat().st_mtime_ns,
        "hamer_checkpoint": str(checkpoint),
        "hamer_checkpoint_size": checkpoint.stat().st_size,
        "hamer_checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
        "adapter_sha256": sha256(SCRIPT_PATH),
    }
    if not force and out_path.is_file() and audit_path.is_file():
        try:
            if read_json(audit_path) == identity:
                print(f"[dynhamr-prepare] seq_{seq}: current", flush=True)
                return
        except (OSError, json.JSONDecodeError):
            pass

    frontend = torch.load(frontend_path, map_location="cpu", weights_only=False)
    length = int(row["length"])
    observed = row_mask(row, "observed_indices")
    target = target_mask(row)
    feature = torch.as_tensor(frontend["f_imgseq"]).float()[:length]
    prediction_mask = torch.as_tensor(frontend["prediction_mask"]).bool()[:length]
    translation = torch.as_tensor(
        frontend["prediction"]["pred_transl"]
    ).float()[:length]
    usable = observed & prediction_mask & torch.isfinite(translation).all(-1)
    usable &= torch.isfinite(feature).all(-1) & (feature.abs().sum(-1) > 0)
    if not torch.equal(usable, observed):
        missing = torch.nonzero(observed & ~usable).tolist()
        raise RuntimeError(f"seq_{seq} lacks HaMeR values at observed frames {missing[:20]}")

    local_rotmat = torch.full((length, 2, 16, 3, 3), float("nan"), dtype=torch.float32)
    betas = torch.full((length, 2, 10), float("nan"), dtype=torch.float32)
    slots = torch.nonzero(observed)
    for start in range(0, slots.shape[0], batch_size):
        batch = slots[start: start + batch_size]
        frame_indices, side_indices = batch[:, 0], batch[:, 1]
        with torch.no_grad():
            params, _pred_cam, _ief_iters = decode_token_out(
                model, feature[frame_indices, side_indices].to(device)
            )
        root = params["global_orient"][:, 0].detach().cpu().float()
        pose = params["hand_pose"].detach().cpu().float()
        shape = params["betas"].detach().cpu().float()
        local_rotmat[frame_indices, side_indices, 0] = root
        local_rotmat[frame_indices, side_indices, 1:] = pose
        betas[frame_indices, side_indices] = shape

    finite = torch.isfinite(local_rotmat).flatten(2).all(-1)
    finite &= torch.isfinite(betas).all(-1) & torch.isfinite(translation).all(-1)
    if not torch.equal(finite & observed, observed):
        raise RuntimeError(f"seq_{seq} decoded HaMeR parameters are non-finite")
    translation = torch.where(
        observed[..., None], translation, torch.full_like(translation, float("nan"))
    )
    atomic_npz(
        out_path,
        local_rotmat=local_rotmat.numpy(),
        transl_c=translation.numpy(),
        betas=betas.numpy(),
        observed=observed.numpy(),
        target=target.numpy(),
    )
    atomic_json(audit_path, identity)
    print(
        f"[dynhamr-prepare] seq_{seq}: observed_left={int(observed[:, 0].sum())} "
        f"observed_right={int(observed[:, 1].sum())} "
        f"targets_left={int(target[:, 0].sum())} targets_right={int(target[:, 1].sum())}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--hamer-checkpoint", type=Path, default=DEFAULT_HAMER_CKPT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seq", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.manifest = args.manifest.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.hamer_root = args.hamer_root.expanduser().resolve()
    args.hamer_checkpoint = args.hamer_checkpoint.expanduser().resolve()
    if not args.hamer_checkpoint.is_file():
        raise FileNotFoundError(args.hamer_checkpoint)
    manifest = read_json(args.manifest)
    rows = selected_rows(manifest, args.seq, args.limit)
    totals = {
        key: 0
        for key in (
            "observed_left",
            "observed_right",
            "target_left",
            "target_right",
            "two_sided_gaps",
            "two_sided_frames",
        )
    }
    for row in rows:
        stats = validate_row(row, args.hamer_checkpoint)
        for key, value in stats.items():
            totals[key] += value
    print(
        f"[dynhamr-prepare] checked {len(rows)} sequences: "
        + " ".join(f"{key}={value}" for key, value in totals.items()),
        flush=True,
    )
    if args.check_only:
        return
    infill_rows = [
        row
        for row in rows
        if any(segment["context"] == "two_sided" for segment in row["segments"])
    ]
    if not infill_rows:
        print("[dynhamr-prepare] no two-sided gaps selected", flush=True)
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model = load_hamer_model(args.hamer_checkpoint, args.hamer_root, device)
    for row in infill_rows:
        prepare_row(
            row,
            model=model,
            device=device,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
            manifest_path=args.manifest,
            checkpoint=args.hamer_checkpoint,
            force=args.force,
        )


if __name__ == "__main__":
    main()
