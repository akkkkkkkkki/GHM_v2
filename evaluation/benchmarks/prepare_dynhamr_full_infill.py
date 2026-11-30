#!/usr/bin/env python3
"""Prepare masked shared-HaMeR observations for Dyn-HaMR full refinement."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WORKSPACE = ROOT.parent
DEFAULT_MANIFEST = WORKSPACE / (
    "outputs/hot3d_fair_infill/protocols/"
    "hot3d_test_right_shared_yolo_offimage_v3.json"
)
DEFAULT_OUTPUT = WORKSPACE / (
    "outputs/hot3d_fair_infill/dynhamr_full_shared_yolo_v1/inputs"
)
DEFAULT_HAMER_ROOT = ROOT / "thirdparty/hamer"
DEFAULT_HAMER_CKPT = DEFAULT_HAMER_ROOT / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
SCHEMA = "dynhamr_full_hot3d_input_v1"
SCRIPT_PATH = Path(__file__).resolve()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def atomic_npz(path: Path, **values: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **values)
    tmp.replace(path)


def row_mask(row: dict[str, Any], key: str) -> torch.Tensor:
    result = torch.zeros(int(row["length"]), 2, dtype=torch.bool)
    for side_index, side in enumerate(("left", "right")):
        indices = torch.as_tensor(row[key].get(side, []), dtype=torch.long)
        if indices.numel():
            result[indices, side_index] = True
    return result


def target_mask(row: dict[str, Any]) -> torch.Tensor:
    result = torch.zeros(int(row["length"]), 2, dtype=torch.bool)
    for segment in row["segments"]:
        result[
            int(segment["start"]):int(segment["end_exclusive"]),
            int(segment["side_index"]),
        ] = True
    return result


def selected_rows(manifest: dict[str, Any], seqs: list[str] | None, limit: int | None):
    rows = list(manifest["sequences"])
    if seqs:
        wanted = {str(value).removeprefix("seq_") for value in seqs}
        rows = [row for row in rows if str(row["seq"]) in wanted]
        found = {str(row["seq"]) for row in rows}
        if wanted - found:
            raise KeyError(f"Unknown sequence ids: {sorted(wanted - found)}")
    if limit is not None:
        rows = rows[:limit]
    rows = [
        row for row in rows
        if any(segment["context"] == "two_sided" for segment in row["segments"])
    ]
    if not rows:
        raise ValueError("No selected sequence has a two-sided gap")
    return rows


def load_hamer_model(checkpoint: Path, hamer_root: Path, device: torch.device):
    from script.eval_metrics.shared_hamer_frontend import add_hamer_to_path

    add_hamer_to_path(hamer_root)
    import hamer.configs as hamer_configs

    hamer_configs.CACHE_DIR_HAMER = str(hamer_root / "_DATA")
    from hamer.models import load_hamer

    model, _cfg = load_hamer(str(checkpoint), init_renderer=False)
    return model.to(device).eval()


def camera_inputs(path: Path, length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Camera calibration/trajectory is benchmark input. No MANO/GT dataset
    # fields are read here.
    with h5py.File(path, "r") as handle:
        K = np.asarray(handle["K_fullimg"], dtype=np.float32)
        T_w2c = np.asarray(handle["T_w2c_raw"][:length], dtype=np.float32)
        image_shape = np.asarray(handle["first_img"].shape[:2], dtype=np.int64)
    if K.shape == (3, 3):
        K = np.repeat(K[None], length, axis=0)
    if K.shape != (length, 3, 3) or T_w2c.shape != (length, 4, 4):
        raise ValueError(f"Bad camera shapes K={K.shape}, T_w2c={T_w2c.shape}")
    if not np.isfinite(K).all() or not np.isfinite(T_w2c).all():
        raise ValueError(f"Non-finite camera data in {path}")
    return K, T_w2c, image_shape


def prepare_row(
    row: dict[str, Any],
    *,
    model: Any,
    checkpoint: Path,
    device: torch.device,
    batch_size: int,
    manifest_path: Path,
    output_dir: Path,
    force: bool,
) -> None:
    from script.eval_metrics.hamer_tokenout import decode_token_out

    seq = str(row["seq"])
    out_path = output_dir / f"seq_{seq}.npz"
    audit_path = output_dir / f"seq_{seq}.json"
    frontend_path = Path(row["frontend"]).resolve()
    source_path = Path(row["source_h5"]).resolve()
    identity = {
        "schema": SCHEMA,
        "seq": seq,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "frontend": file_identity(frontend_path),
        "camera_source": file_identity(source_path),
        "hamer_checkpoint": file_identity(checkpoint),
        "adapter_sha256": sha256(SCRIPT_PATH),
        "gt_fields_read": [],
        "camera_fields_read": ["K_fullimg", "T_w2c_raw", "first_img.shape"],
    }
    if not force and out_path.is_file() and audit_path.is_file():
        try:
            if read_json(audit_path) == identity:
                print(f"[dynhamr-full-prepare] seq_{seq}: current", flush=True)
                return
        except (OSError, json.JSONDecodeError):
            pass

    length = int(row["length"])
    observed = row_mask(row, "observed_indices")
    target = target_mask(row)
    if bool((observed & target).any()):
        raise RuntimeError(f"seq_{seq}: target frames leak into observations")
    frontend = torch.load(frontend_path, map_location="cpu", weights_only=False)
    support = (
        torch.as_tensor(frontend["has_bbx_mask"]).bool()[:length]
        & torch.as_tensor(frontend["has_f_imgseq_mask"]).bool()[:length]
        & torch.as_tensor(frontend["prediction_mask"]).bool()[:length]
    )
    if bool((observed & ~support).any()):
        missing = (observed & ~support).nonzero().tolist()
        raise RuntimeError(f"seq_{seq}: shared frontend lacks observed slots {missing[:20]}")
    cached_checkpoint = Path(str(frontend.get("checkpoint", ""))).resolve()
    if cached_checkpoint != checkpoint.resolve():
        raise RuntimeError(
            f"seq_{seq}: frontend checkpoint {cached_checkpoint} != {checkpoint.resolve()}"
        )

    feature = torch.as_tensor(frontend["f_imgseq"]).float()[:length]
    transl_c = torch.as_tensor(frontend["prediction"]["pred_transl"]).float()[:length]
    joints_c = torch.as_tensor(
        frontend["prediction"]["pred_geom_c"]["joints"]
    ).float()[:length]
    local_rotmat = torch.full((length, 2, 16, 3, 3), float("nan"))
    betas = torch.full((length, 2, 10), float("nan"))
    slots = observed.nonzero(as_tuple=False)
    for start in range(0, slots.shape[0], batch_size):
        batch = slots[start:start + batch_size]
        params, _pred_cam, _ief_iters = decode_token_out(
            model, feature[batch[:, 0], batch[:, 1]].to(device)
        )
        local_rotmat[batch[:, 0], batch[:, 1], 0] = (
            params["global_orient"][:, 0].detach().cpu().float()
        )
        local_rotmat[batch[:, 0], batch[:, 1], 1:] = (
            params["hand_pose"].detach().cpu().float()
        )
        betas[batch[:, 0], batch[:, 1]] = params["betas"].detach().cpu().float()

    K, T_w2c, image_shape = camera_inputs(source_path, length)
    K_t = torch.from_numpy(K)
    depth = joints_c[..., 2:3]
    projected = joints_c[..., :2] / depth
    projected[..., 0] = projected[..., 0] * K_t[:, None, None, 0, 0] + K_t[:, None, None, 0, 2]
    projected[..., 1] = projected[..., 1] * K_t[:, None, None, 1, 1] + K_t[:, None, None, 1, 2]
    joints2d = torch.full((length, 2, 21, 3), float("nan"))
    joints2d[..., :2] = projected
    joints2d[..., 2] = observed[..., None].float()

    finite = (
        torch.isfinite(local_rotmat).flatten(2).all(-1)
        & torch.isfinite(betas).all(-1)
        & torch.isfinite(transl_c).all(-1)
        & torch.isfinite(joints_c).flatten(2).all(-1)
    )
    if bool((observed & ~finite).any()):
        raise RuntimeError(f"seq_{seq}: non-finite decoded observation")

    # Dyn-HaMR mirrors the whole right-MANO output for a left hand after MANO.
    # Negating the left input translation x preserves HaMeR's convention:
    # mirror(local geometry) + camera translation.
    transl_dyn = transl_c.clone()
    transl_dyn[:, 0, 0] *= -1.0
    local_rotmat[~observed] = float("nan")
    betas[~observed] = float("nan")
    transl_dyn[~observed] = float("nan")
    joints2d[~observed] = float("nan")

    atomic_npz(
        out_path,
        local_rotmat=local_rotmat.numpy(),
        transl_c=transl_dyn.numpy(),
        betas=betas.numpy(),
        joints2d=joints2d.numpy(),
        observed=observed.numpy(),
        target=target.numpy(),
        K_fullimg=K,
        T_w2c_raw=T_w2c,
        image_shape=image_shape,
    )
    atomic_json(audit_path, identity)
    print(
        f"[dynhamr-full-prepare] seq_{seq}: "
        f"left={int(observed[:, 0].sum())} right={int(observed[:, 1].sum())}",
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
    for key in ("manifest", "output_dir", "hamer_root", "hamer_checkpoint"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    manifest = read_json(args.manifest)
    rows = selected_rows(manifest, args.seq, args.limit)
    for path in (args.manifest, args.hamer_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    missing_sources = [
        str(path)
        for row in rows
        for path in (Path(row["frontend"]), Path(row["source_h5"]))
        if not path.is_file()
    ]
    print(
        f"[dynhamr-full-prepare] checked sequences={len(rows)} "
        f"missing_sources={len(missing_sources)}",
        flush=True,
    )
    if missing_sources:
        raise FileNotFoundError(missing_sources[:20])
    if args.check_only:
        return
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Full preparation requires an available CUDA device")
    torch.cuda.set_device(device)
    model = load_hamer_model(args.hamer_checkpoint, args.hamer_root, device)
    for row in rows:
        prepare_row(
            row,
            model=model,
            checkpoint=args.hamer_checkpoint,
            device=device,
            batch_size=args.batch_size,
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            force=args.force,
        )


if __name__ == "__main__":
    main()
