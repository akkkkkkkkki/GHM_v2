"""
用来给dexycb这个数据集的h5补真是的相机外参。来可视化的时候把world坐标系的mano 渲染到相机坐标系
 bash evaluate_ckpt.sh \
    --ckpt-path /inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/outputs/runs/oakink2clip_20260521_112803/checkpoints/last.ckpt \
    --h5-path /inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble_hdf5/dexycb/test/seq_130.h5 \
    --mode generation \
    --sensitivity-mode generation \
    --render-world-raw-overlay --exp dexycb_noisy2d 
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
HANDINFRA_DIR = ROOT_DIR / "third_party" / "HandInfra"
if str(HANDINFRA_DIR) not in sys.path:
    sys.path.insert(0, str(HANDINFRA_DIR))

from dataset.config_helpers import build_dexycb_cfg  # noqa: E402
from dataset.dexycb import DEXYCB  # noqa: E402


DEFAULT_DATA_ROOT = Path("/inspire/dataset/dexycb/v1/dexycb")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patch existing DexYCB HDF5 packages with raw world-to-camera extrinsics.",
    )
    parser.add_argument("--h5-root", type=Path, required=True, help="HDF5 file or directory.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split", choices=["train", "test", "val"], default="test")
    parser.add_argument("--setup", type=str, default="s0")
    parser.add_argument("--commit", action="store_true", help="Write T_w2c_raw. Default is dry-run.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing T_w2c_raw dataset.")
    parser.add_argument("--max-files", type=int, default=None)
    return parser.parse_args()


def iter_h5_files(path: Path, max_files: int | None) -> list[Path]:
    path = path.expanduser()
    if path.is_file():
        files = [path]
    else:
        files = sorted(path.glob("*.h5"))
    if max_files is not None:
        files = files[: max(0, int(max_files))]
    return files


def decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def read_meta_attrs(h5_file: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if "meta" in h5_file:
        meta_obj = h5_file["meta"]
        for key, value in meta_obj.attrs.items():
            meta[key] = decode_attr(value)
    for key, value in h5_file.attrs.items():
        if key not in meta:
            meta[key] = decode_attr(value)
    return meta


def build_dataset(split: str, data_root: Path, setup: str) -> DEXYCB:
    cfg = build_dexycb_cfg(
        split=split,
        data_root=str(data_root),
        data_mode="3d_hpo",
        setup=setup,
        filter_invisible_hand=False,
        load_obj_on_init=False,
        adjust_first_frame=False,
        depth_source="da3",
    )
    # The sequence wrapper does extra visualization/export bookkeeping during
    # construction. Patching raw extrinsics only needs seq_info/seq2idxs and
    # frame-level DexYCB accessors, so avoid those write-heavy side effects.
    original_first_frame_mark = DEXYCB._first_frame_mark
    original_build_annot_info = DEXYCB._build_annot_info
    original_export_da3_json = DEXYCB.export_da3_json

    def _skip_first_frame_mark(self: DEXYCB) -> None:
        self.points = {}

    def _skip_build_annot_info(self: DEXYCB) -> None:
        self.annot_info = {}

    def _skip_export_da3_json(self: DEXYCB, path: str | Path | None = None) -> Path:
        return Path(path) if path is not None else Path(self.da3_json_path)

    DEXYCB._first_frame_mark = _skip_first_frame_mark
    DEXYCB._build_annot_info = _skip_build_annot_info
    DEXYCB.export_da3_json = _skip_export_da3_json
    try:
        dataset = DEXYCB(cfg, export_packages=False)
    finally:
        DEXYCB._first_frame_mark = original_first_frame_mark
        DEXYCB._build_annot_info = original_build_annot_info
        DEXYCB.export_da3_json = original_export_da3_json
    dataset.light_weight_init = False
    return dataset


def build_clip_index(dataset: DEXYCB) -> dict[str, dict[str, Any]]:
    index = {}
    for clip_meta in dataset.seq_info:
        clip_key = str(clip_meta.get("clip_key", ""))
        if clip_key:
            index[clip_key] = clip_meta
    return index


def compute_raw_extrinsics(dataset: DEXYCB, clip_meta: dict[str, Any]) -> np.ndarray:
    seq_idx = int(clip_meta["seq_idx"])
    dataset_idxs = dataset.seq2idxs[seq_idx]
    if not dataset_idxs:
        return np.empty((0, 4, 4), dtype=np.float32)

    # DexYCB uses a fixed calibrated camera for every frame in one clip.
    # Reading calibration yaml once per clip is enough and avoids thousands of
    # repeated filesystem reads when patching a whole split.
    mat = np.asarray(dataset.get_extr_cam_world(dataset_idxs[0]), dtype=np.float32)
    return np.repeat(mat[None], len(dataset_idxs), axis=0).astype(np.float32)


def clip_frame_ids(clip_meta: dict[str, Any]) -> np.ndarray:
    frame_ids = clip_meta.get("frame_ids")
    if frame_ids is None:
        return np.arange(int(clip_meta["length"]), dtype=np.int64)
    return np.asarray(frame_ids, dtype=np.int64)


def write_clip_frame_metadata(
    h5_file: Any,
    clip_meta: dict[str, Any],
    *,
    overwrite: bool,
) -> str:
    frame_ids = clip_frame_ids(clip_meta)
    meta_group = h5_file.require_group("meta")

    if "raw_frame_ids" in meta_group:
        if overwrite:
            del meta_group["raw_frame_ids"]
            raw_frame_ids_status = "raw_frame_ids overwritten"
        else:
            raw_frame_ids_status = "raw_frame_ids exists"
    else:
        raw_frame_ids_status = "raw_frame_ids written"

    if "raw_frame_ids" not in meta_group:
        meta_group.create_dataset("raw_frame_ids", data=frame_ids, compression="gzip", chunks=True)

    frame_start = int(frame_ids[0]) if frame_ids.size else 0
    frame_end = int(frame_ids[-1]) if frame_ids.size else -1
    meta_group.attrs["first_frame_offset"] = frame_start
    meta_group.attrs["raw_frame_start"] = frame_start
    meta_group.attrs["raw_frame_end"] = frame_end
    meta_group.attrs["raw_frame_count"] = int(frame_ids.size)
    h5_file.attrs["has_raw_frame_ids"] = True
    return f"frame_ids={frame_start}..{frame_end} {raw_frame_ids_status}"


def patch_one(
    path: Path,
    *,
    dataset: DEXYCB,
    clip_index: dict[str, dict[str, Any]],
    commit: bool,
    overwrite: bool,
) -> tuple[str, str]:
    import h5py

    mode = "r+" if commit else "r"
    with h5py.File(path, mode) as f:
        if "T_w2c_raw" in f and not overwrite:
            return "skip", "T_w2c_raw already exists"

        meta = read_meta_attrs(f)
        clip_key = str(meta.get("clip_key", ""))
        if not clip_key:
            return "skip", "missing meta.clip_key"
        if clip_key not in clip_index:
            return "skip", f"clip_key not found in dataset cache: {clip_key}"

        clip_meta = clip_index[clip_key]
        expected_len = int(f.attrs.get("length", meta.get("length", 0)))
        raw = compute_raw_extrinsics(dataset, clip_meta)
        frame_ids = clip_frame_ids(clip_meta)
        if expected_len != int(raw.shape[0]):
            return "skip", f"length mismatch h5={expected_len}, raw={raw.shape[0]}"
        if expected_len != int(frame_ids.shape[0]):
            return "skip", f"length mismatch h5={expected_len}, frame_ids={frame_ids.shape[0]}"

        diff_parts = []
        if "T_w2c" in f:
            existing = np.asarray(f["T_w2c"][...], dtype=np.float32)
            if existing.shape == raw.shape:
                delta = np.abs(existing - raw)
                diff_parts.append(
                    f"T_w2c_norm_vs_raw_mean={float(delta.mean()):.6g} "
                    f"max={float(delta.max()):.6g}"
                )
            else:
                diff_parts.append(f"T_w2c shape {existing.shape} != raw {raw.shape}")
        else:
            diff_parts.append("no T_w2c")
        if "T_w2c_raw" in f:
            existing_raw = np.asarray(f["T_w2c_raw"][...], dtype=np.float32)
            if existing_raw.shape == raw.shape:
                delta = np.abs(existing_raw - raw)
                diff_parts.append(
                    f"T_w2c_raw_delta_mean={float(delta.mean()):.6g} "
                    f"max={float(delta.max()):.6g}"
                )
            else:
                diff_parts.append(f"T_w2c_raw shape {existing_raw.shape} != raw {raw.shape}")
        else:
            diff_parts.append("no T_w2c_raw")

        if commit:
            if "T_w2c_raw" in f:
                del f["T_w2c_raw"]
            f.create_dataset("T_w2c_raw", data=raw, compression="gzip", chunks=True)
            f.attrs["has_T_w2c_raw"] = True
            frame_summary = write_clip_frame_metadata(f, clip_meta, overwrite=overwrite)
        else:
            frame_start = int(frame_ids[0]) if frame_ids.size else 0
            frame_end = int(frame_ids[-1]) if frame_ids.size else -1
            frame_summary = f"frame_ids={frame_start}..{frame_end}"

        status = "patched" if commit else "dry-run"
        detail = f"clip_key={clip_key} shape={tuple(raw.shape)} {frame_summary} {'; '.join(diff_parts)}"
        return status, detail


def main() -> None:
    args = parse_args()
    files = iter_h5_files(args.h5_root, args.max_files)
    if not files:
        raise RuntimeError(f"No .h5 files found under {args.h5_root}")

    dataset = build_dataset(args.split, args.data_root, args.setup)
    clip_index = build_clip_index(dataset)
    print(f"[patch] loaded DexYCB split={args.split} clips={len(clip_index)}", flush=True)

    counts: dict[str, int] = {}
    for idx, path in enumerate(files, start=1):
        try:
            status, detail = patch_one(
                path,
                dataset=dataset,
                clip_index=clip_index,
                commit=args.commit,
                overwrite=args.overwrite,
            )
        except Exception as exc:
            status, detail = "error", str(exc)
        counts[status] = counts.get(status, 0) + 1
        print(f"[{idx}/{len(files)}] [{status}] {path} | {detail}", flush=True)

    print(f"summary: {counts}", flush=True)
    if not args.commit:
        print("Dry run only. Re-run with --commit to write T_w2c_raw.", flush=True)
    if counts.get("error", 0) > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
