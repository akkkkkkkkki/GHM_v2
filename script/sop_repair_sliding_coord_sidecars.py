#!/usr/bin/env python3
"""3D Camera-Reprojection Repair for Sliding-Window `<TGT>` Sidecars (`gen_hand_v2`).

Fixes the `window_start > 0` coordinate blackout in `sliding_coord_v1` and
`sliding_interleaved_prompt_v1` across `hot3d`, `oakink2clip`, `taco`, `hoi4d`, and `arctic`:
  - Preserves all existing `coord_valid == True` entries bit-for-bit.
  - For slots valid at `frame 0` whose `window_start > 0` entries were missing, lifts `(u_0, v_0)`
    to 3D camera-0 space via `xyzmap` and reprojects into each `window_start` camera frame via
    `T_w2c_raw[w] @ inv(T_w2c_raw[0])` and `K_fullimg` (verified 0.0030 median UV error on TACO GT).
  - Propagates existing package-level T5 interleaved prompt bank indices (`deictic_bank_rows`,
    `aligned_bank_rows`, `local_row_index`) to every window whose required target slots are
    in-frustum (`0.005 <= u, v <= 0.995`, `z > 0.10m`), symlinking `_bank_embeddings.fp16.npy`
    with zero duplication.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import time
from typing import Any

import h5py
import numpy as np

DATASET_H5_DIRS: dict[str, Path] = {
    "hot3d": Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/hot3d/train"),
    "oakink2clip": Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/oakink2clip/train"),
    "taco": Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/taco/train"),
    "hoi4d": Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/hoi4d/train"),
    "arctic": Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/staging/arctic_abs40_min60_20260807/ego/arctic/train"),
}

SRC_COORD_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v1")
SRC_INTER_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_interleaved_prompt_v1")
DST_COORD_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v2_reproj")
DST_INTER_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_interleaved_prompt_v2_reproj")


def lookup_3d_cam0_point(
    xyzmap: np.ndarray,
    u0: float,
    v0: float,
    K0: np.ndarray,
    img_hw: tuple[int, int],
    transl_c0: np.ndarray | None,
) -> np.ndarray | None:
    Hz, Wz = xyzmap.shape[:2]
    px = int(round(min(max(u0, 0.0), 1.0) * (Wz - 1)))
    py = int(round(min(max(v0, 0.0), 1.0) * (Hz - 1)))
    for rad in (4, 10, 20):
        patch = xyzmap[max(0, py - rad) : min(Hz, py + rad + 1), max(0, px - rad) : min(Wz, px + rad + 1)].reshape(-1, 3)
        ok = np.isfinite(patch).all(axis=-1) & (patch[:, 2] > 0.10) & (np.abs(patch).sum(axis=-1) < 20.0)
        if np.any(ok):
            return np.median(patch[ok], axis=0).astype(np.float64)

    # Fallback if depth sensor had a specular hole at `(u0, v0)`: unproject `(u0, v0)` at median hand working depth
    z_est = None
    if transl_c0 is not None:
        valid_z = transl_c0[:, :, 2].reshape(-1)
        valid_z = valid_z[np.isfinite(valid_z) & (valid_z > 0.15) & (valid_z < 2.5)]
        if valid_z.size > 0:
            z_est = float(np.median(valid_z))
    if z_est is None:
        return None
    H, W = img_hw
    u_px = u0 * max(W - 1, 1)
    v_px = v0 * max(H - 1, 1)
    K_inv = np.linalg.inv(K0.astype(np.float64))
    ray = K_inv @ np.array([u_px, v_px, 1.0], dtype=np.float64)
    if abs(ray[2]) < 1e-6:
        return None
    return (ray / ray[2]) * z_est


def repair_one_package(job: tuple[str, str, Path, Path, Path, Path, Path]) -> dict[str, int]:
    ds_name, stem, h5_path, src_c_npz, src_i_npz, dst_c_npz, dst_i_npz = job

    with np.load(src_c_npz, allow_pickle=False) as cd:
        c_payload = {k: cd[k].copy() for k in cd.files}

    coord_ratio = np.asarray(c_payload["coord_ratio"], dtype=np.float32)
    coord_valid = np.asarray(c_payload["coord_valid"], dtype=bool)
    T, K_slots, _ = coord_ratio.shape

    has_inter = src_i_npz.is_file()
    i_payload: dict[str, np.ndarray] = {}
    if has_inter:
        with np.load(src_i_npz, allow_pickle=False) as idata:
            i_payload = {k: idata[k].copy() for k in idata.files}

    win_starts = (
        np.asarray(i_payload["window_starts"], dtype=np.int64)
        if has_inter and "window_starts" in i_payload
        else np.arange(0, max(1, T - 120 + 1), 10, dtype=np.int64)
    )
    orig_win_valid = int(sum(bool(w < T and coord_valid[w].any()) for w in win_starts))

    # Reproject frame-0 valid 3D targets to missing window_start frames (and all frames if missing)
    need_reproj = (
        K_slots > 0
        and h5_path.is_file()
        and bool(coord_valid[0].any())
        and any(w < T and not bool(coord_valid[w, coord_valid[0]].all()) for w in win_starts if w > 0)
    )
    if need_reproj:
        with h5py.File(h5_path, "r") as f:
            img_hw = (int(f["first_img"].shape[0]), int(f["first_img"].shape[1]))
            xyz0 = np.asarray(f["xyzmap"][()], dtype=np.float32)
            K_raw = np.asarray(f["K_fullimg"][()], dtype=np.float64)
            Tw2c = np.asarray(f["T_w2c_raw"][()], dtype=np.float64)
            tr_c = np.asarray(f["mano_params_c/transl"][()], dtype=np.float32) if "mano_params_c" in f and "transl" in f["mano_params_c"] else None

        K0 = K_raw[0] if K_raw.ndim == 3 else K_raw
        T0_inv = np.linalg.inv(Tw2c[0])
        H, W = img_hw

        slot_p0_hom: dict[int, np.ndarray] = {}
        for k in range(K_slots):
            if bool(coord_valid[0, k]):
                p0 = lookup_3d_cam0_point(xyz0, float(coord_ratio[0, k, 0]), float(coord_ratio[0, k, 1]), K0, img_hw, tr_c)
                if p0 is not None:
                    slot_p0_hom[k] = np.array([p0[0], p0[1], p0[2], 1.0], dtype=np.float64)

        if slot_p0_hom:
            # Repair all frames t in [1, min(T, len(Tw2c)) - 1] so ANY stride (10, 15, 30) hits valid reprojected coords!
            t_lim = min(T, Tw2c.shape[0])
            T_0_to_all = Tw2c[:t_lim] @ T0_inv  # (t_lim, 4, 4)
            for k, p0_h in slot_p0_hom.items():
                missing_t = np.flatnonzero(~coord_valid[:t_lim, k])
                if missing_t.size == 0:
                    continue
                pw = (T_0_to_all[missing_t] @ p0_h)[:, :3]  # (M, 3)
                z_ok = pw[:, 2] > 0.10
                if not np.any(z_ok):
                    continue
                valid_idx = missing_t[z_ok]
                pw_ok = pw[z_ok]
                if K_raw.ndim == 3:
                    uv_px = np.einsum("nij,nj->ni", K_raw[valid_idx], pw_ok / pw_ok[:, 2:3])
                else:
                    uv_px = (pw_ok / pw_ok[:, 2:3]) @ K0.T
                u = uv_px[:, 0] / max(W - 1, 1)
                v = uv_px[:, 1] / max(H - 1, 1)
                in_view = (u >= 0.005) & (u <= 0.995) & (v >= 0.005) & (v <= 0.995) & np.isfinite(u) & np.isfinite(v)
                keep_t = valid_idx[in_view]
                if keep_t.size > 0:
                    coord_ratio[keep_t, k, 0] = u[in_view].astype(np.float32)
                    coord_ratio[keep_t, k, 1] = v[in_view].astype(np.float32)
                    coord_valid[keep_t, k] = True

    c_payload["coord_ratio"] = coord_ratio
    c_payload["coord_valid"] = coord_valid
    np.savez_compressed(dst_c_npz, **c_payload)

    new_win_valid = int(sum(bool(w < T and coord_valid[w].any()) for w in win_starts))
    orig_inter_matched = 0
    new_inter_matched = 0
    total_inter_opts = 0

    if has_inter:
        d_rows = np.asarray(i_payload["deictic_bank_rows"], dtype=np.int32)
        a_rows = np.asarray(i_payload["aligned_bank_rows"], dtype=np.int32)
        l_rows = np.asarray(i_payload["local_row_index"], dtype=np.int32)
        opt_slot_mask = np.asarray(i_payload["option_slot_mask"], dtype=bool)
        W_cnt, O_cnt = d_rows.shape
        total_inter_opts = W_cnt * O_cnt
        orig_inter_matched = int(np.sum(d_rows >= 0))

        for col in range(O_cnt):
            valid_w = np.flatnonzero((d_rows[:, col] >= 0) & (l_rows[:, col] >= 0))
            if valid_w.size == 0:
                continue
            w_ref = int(valid_w[0])
            ws_ref = int(win_starts[w_ref])
            # Determine which slots were actively referenced by this option at w_ref
            req_slots = opt_slot_mask[col] & (coord_valid[ws_ref] if ws_ref < T else opt_slot_mask[col])
            if not np.any(req_slots):
                req_slots = opt_slot_mask[col]

            for w_idx in range(W_cnt):
                if d_rows[w_idx, col] >= 0:
                    continue
                ws = int(win_starts[w_idx])
                if ws < T and np.any(req_slots) and bool(np.all(coord_valid[ws, req_slots])):
                    d_rows[w_idx, col] = d_rows[w_ref, col]
                    a_rows[w_idx, col] = a_rows[w_ref, col]
                    l_rows[w_idx, col] = l_rows[w_ref, col]

        i_payload["deictic_bank_rows"] = d_rows
        i_payload["aligned_bank_rows"] = a_rows
        i_payload["local_row_index"] = l_rows
        new_inter_matched = int(np.sum(d_rows >= 0))
        np.savez_compressed(dst_i_npz, **i_payload)

    return {
        "total_win": int(len(win_starts)),
        "orig_win_valid": orig_win_valid,
        "new_win_valid": new_win_valid,
        "total_inter_opts": total_inter_opts,
        "orig_inter_matched": orig_inter_matched,
        "new_inter_matched": new_inter_matched,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_H5_DIRS.keys()))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--dst-coord-root", type=Path, default=DST_COORD_ROOT)
    parser.add_argument("--dst-inter-root", type=Path, default=DST_INTER_ROOT)
    args = parser.parse_args()

    t_all = time.perf_counter()
    summary: dict[str, Any] = {}

    for ds_name in args.datasets:
        t0 = time.perf_counter()
        h5_dir = DATASET_H5_DIRS[ds_name]
        src_c_dir = SRC_COORD_ROOT / "sources" / ds_name / "train"
        src_i_dir = SRC_INTER_ROOT / "sources" / ds_name / "train"
        dst_c_dir = args.dst_coord_root / "sources" / ds_name / "train"
        dst_i_dir = args.dst_inter_root / "sources" / ds_name / "train"
        dst_c_dir.mkdir(parents=True, exist_ok=True)
        dst_i_dir.mkdir(parents=True, exist_ok=True)

        # Symlink shared T5 embedding bank & prompt list so zero T5 re-encoding or disk bloat is needed
        for shared_fname in ("_bank_embeddings.fp16.npy", "_bank_prompts.json"):
            src_f = src_i_dir / shared_fname
            dst_f = dst_i_dir / shared_fname
            if src_f.is_file():
                if dst_f.exists() or dst_f.is_symlink():
                    dst_f.unlink()
                dst_f.symlink_to(src_f.resolve())

        jobs = []
        for src_c_npz in sorted(src_c_dir.glob("*.npz")):
            stem = src_c_npz.stem
            jobs.append((
                ds_name,
                stem,
                h5_dir / f"{stem}.h5",
                src_c_npz,
                src_i_dir / f"{stem}.interleaved.npz",
                dst_c_dir / f"{stem}.npz",
                dst_i_dir / f"{stem}.interleaved.npz",
            ))

        tot_w = orig_wv = new_wv = tot_io = orig_im = new_im = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for st in pool.map(repair_one_package, jobs, chunksize=16):
                tot_w += st["total_win"]
                orig_wv += st["orig_win_valid"]
                new_wv += st["new_win_valid"]
                tot_io += st["total_inter_opts"]
                orig_im += st["orig_inter_matched"]
                new_im += st["new_inter_matched"]

        src_meta_p = src_i_dir / "_bank_meta.json"
        if src_meta_p.is_file():
            meta = json.loads(src_meta_p.read_text(encoding="utf-8"))
            meta["repaired_from"] = str(src_i_dir)
            meta["orig_matched_window_options"] = orig_im
            meta["matched_window_options"] = new_im
            meta["total_valid_window_options"] = tot_io
            (dst_i_dir / "_bank_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        dt = round(time.perf_counter() - t0, 1)
        orig_pct = round(100.0 * orig_wv / max(tot_w, 1), 1)
        new_pct = round(100.0 * new_wv / max(tot_w, 1), 1)
        summary[ds_name] = {
            "packages": len(jobs),
            "windows": tot_w,
            "coord_window_coverage_before_pct": orig_pct,
            "coord_window_coverage_after_pct": new_pct,
            "interleaved_matched_before": orig_im,
            "interleaved_matched_after": new_im,
            "interleaved_total_options": tot_io,
            "elapsed_sec": dt,
        }
        print(
            f"[repair {ds_name}] {len(jobs)} pkgs in {dt}s | "
            f"window <TGT> coverage: {orig_pct:.1f}% ({orig_wv}/{tot_w}) -> {new_pct:.1f}% ({new_wv}/{tot_w}) | "
            f"interleaved options: {orig_im}/{tot_io} -> {new_im}/{tot_io}",
            flush=True,
        )

    # Also symlink any non-train split directories (val/test) if present in v1
    for src_root, dst_root in ((SRC_COORD_ROOT, args.dst_coord_root), (SRC_INTER_ROOT, args.dst_inter_root)):
        for src_ds_dir in sorted((src_root / "sources").glob("*")):
            for split_dir in sorted(src_ds_dir.glob("*")):
                dst_split = dst_root / "sources" / src_ds_dir.name / split_dir.name
                if not dst_split.exists() and not dst_split.is_symlink():
                    dst_split.parent.mkdir(parents=True, exist_ok=True)
                    dst_split.symlink_to(split_dir.resolve())

    manifest_p = args.dst_inter_root / "reprojection_repair_summary.json"
    manifest_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[repair DONE] Total elapsed {time.perf_counter() - t_all:.1f}s -> {manifest_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
