from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.model_metrics import batch_similarity_transform  # noqa: E402

HAND_NAMES = ("left", "right")
DEFAULT_SEQS = ("46", "63", "65", "80", "99", "109", "132", "199", "208", "254", "341", "346")
DEFAULT_IMAGE_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed")


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def project_points(points: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    points = points.float()
    z = points[..., 2].clamp(min=1e-6)
    u = intrinsics[0, 0] * points[..., 0] / z + intrinsics[0, 2]
    v = intrinsics[1, 1] * points[..., 1] / z + intrinsics[1, 2]
    return torch.stack([u, v], dim=-1)


def image_path_for_frame(sample: dict[str, Any], image_root: Path, frame_idx: int) -> Path:
    meta = sample.get("meta", {})
    sequence_id = str(meta["sequence_id"])
    timestamp = int(meta["raw_timestamp_ns"][frame_idx].item())
    return image_root / sequence_id / "undistort_images" / "camera-rgb" / f"{timestamp}.png"


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def public_row(row: dict[str, Any], rank: int | None = None) -> dict[str, Any]:
    keys = (
        "seq",
        "frame_idx",
        "raw_frame_id",
        "timestamp_ns",
        "hand",
        "mpjpe_abs_mm",
        "mpjpe_root_mm",
        "pa_mpjpe_mm",
        "mpvpe_abs_mm",
        "mpvpe_root_mm",
        "transl_l2_mm",
        "root_l2_mm",
        "bbx_size",
    )
    result = {key: row.get(key) for key in keys}
    if rank is not None:
        result = {"rank": rank, **result}
    return result


def load_rows(eval_root: Path, seqs: list[str], mano_assets_root: str) -> list[dict[str, Any]]:
    endecoder = MANOEnDecoder(mano_assets_root=mano_assets_root).cpu().eval()
    rows: list[dict[str, Any]] = []

    for seq in seqs:
        data_dir = eval_root / f"seq_{seq}" / ".work" / "regression_direct"
        sample_path = data_dir / "sample.pt"
        prediction_path = data_dir / "predict_output.pt"
        sample = torch_load(sample_path)
        prediction = torch_load(prediction_path)

        pred_joints = prediction["pred_geom_c"]["joints"].cpu().float()
        pred_verts = prediction["pred_geom_c"]["verts"].cpu().float()
        pred_transl = prediction["pred_mano_params_c"]["transl"].cpu().float()
        length = min(
            int(sample.get("length", sample["bbx_xys"].shape[0])),
            sample["bbx_xys"].shape[0],
            pred_joints.shape[0],
        )

        gt_params = {
            "hand_pose": sample["mano_params_c"]["pose"][:length].unsqueeze(0),
            "betas": sample["mano_params_c"]["shape"][:length].unsqueeze(0),
            "global_orient": sample["mano_params_c"]["global_orient"][:length].unsqueeze(0),
            "transl": sample["mano_params_c"]["transl"][:length].unsqueeze(0),
        }
        with torch.no_grad():
            gt_geom = endecoder.mano_forward(**gt_params)
        gt_joints = gt_geom["joints"][0].cpu().float()
        gt_verts = gt_geom["verts"][0].cpu().float()
        gt_transl = sample["mano_params_c"]["transl"][:length].cpu().float()

        hand_valid = sample["mask"]["hand_valid_mask"][:length].bool()
        bbox_valid = sample["bbx_xys"][:length, :, 2] > 0
        valid = hand_valid & bbox_valid
        meta = sample.get("meta", {})
        raw_frame_ids = meta.get("raw_frame_ids") if isinstance(meta, dict) else None
        timestamps = meta.get("raw_timestamp_ns") if isinstance(meta, dict) else None

        for frame_idx in range(length):
            for hand_idx, hand_name in enumerate(HAND_NAMES):
                if not bool(valid[frame_idx, hand_idx]):
                    continue
                pred_j = pred_joints[frame_idx, hand_idx]
                gt_j = gt_joints[frame_idx, hand_idx]
                pred_v = pred_verts[frame_idx, hand_idx]
                gt_v = gt_verts[frame_idx, hand_idx]
                pred_j_root = pred_j - pred_j[:1]
                gt_j_root = gt_j - gt_j[:1]
                pred_j_pa = batch_similarity_transform(pred_j.unsqueeze(0), gt_j.unsqueeze(0))[0]
                rows.append(
                    {
                        "seq": seq,
                        "frame_idx": frame_idx,
                        "raw_frame_id": int(raw_frame_ids[frame_idx].item()) if raw_frame_ids is not None else None,
                        "timestamp_ns": int(timestamps[frame_idx].item()) if timestamps is not None else None,
                        "hand": hand_name,
                        "mpjpe_abs_mm": torch.linalg.norm(pred_j - gt_j, dim=-1).mean().item() * 1000.0,
                        "mpjpe_root_mm": torch.linalg.norm(pred_j_root - gt_j_root, dim=-1).mean().item() * 1000.0,
                        "pa_mpjpe_mm": torch.linalg.norm(pred_j_pa - gt_j, dim=-1).mean().item() * 1000.0,
                        "mpvpe_abs_mm": torch.linalg.norm(pred_v - gt_v, dim=-1).mean().item() * 1000.0,
                        "mpvpe_root_mm": torch.linalg.norm(
                            (pred_v - pred_j[:1]) - (gt_v - gt_j[:1]),
                            dim=-1,
                        ).mean().item()
                        * 1000.0,
                        "transl_l2_mm": torch.linalg.norm(pred_transl[frame_idx, hand_idx] - gt_transl[frame_idx, hand_idx]).item()
                        * 1000.0,
                        "root_l2_mm": torch.linalg.norm(pred_j[0] - gt_j[0]).item() * 1000.0,
                        "bbx_size": float(sample["bbx_xys"][frame_idx, hand_idx, 2].item()),
                        "sample_path": str(sample_path),
                        "prediction_path": str(prediction_path),
                    }
                )
    return rows


def enrich_for_drawing(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], torch.Tensor, torch.Tensor]:
    sample = torch_load(Path(row["sample_path"]))
    prediction = torch_load(Path(row["prediction_path"]))
    frame_idx = int(row["frame_idx"])
    hand_idx = HAND_NAMES.index(row["hand"])
    endecoder = MANOEnDecoder(mano_assets_root="assets/mano_v1_2").cpu().eval()
    gt_params = {
        "hand_pose": sample["mano_params_c"]["pose"][frame_idx : frame_idx + 1].unsqueeze(0),
        "betas": sample["mano_params_c"]["shape"][frame_idx : frame_idx + 1].unsqueeze(0),
        "global_orient": sample["mano_params_c"]["global_orient"][frame_idx : frame_idx + 1].unsqueeze(0),
        "transl": sample["mano_params_c"]["transl"][frame_idx : frame_idx + 1].unsqueeze(0),
    }
    with torch.no_grad():
        gt_geom = endecoder.mano_forward(**gt_params)
    gt_joints = gt_geom["joints"][0, 0, hand_idx].cpu().float()
    pred_joints = prediction["pred_geom_c"]["joints"][frame_idx, hand_idx].cpu().float()
    return sample, prediction, gt_joints, pred_joints


def draw_case(row: dict[str, Any], out_path: Path, image_root: Path, mano_assets_root: str) -> None:
    sample, _prediction, gt_joints, pred_joints = enrich_for_drawing(row)
    frame_idx = int(row["frame_idx"])
    hand_idx = HAND_NAMES.index(row["hand"])
    intrinsics = sample["K_fullimg"].float()
    image_path = image_path_for_frame(sample, image_root, frame_idx)
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    gt_uv = project_points(gt_joints, intrinsics).numpy()
    pred_uv = project_points(pred_joints, intrinsics).numpy()
    cx, cy, size = [float(x) for x in sample["bbx_xys"][frame_idx, hand_idx].tolist()]
    half = 0.5 * size
    bbox = [cx - half, cy - half, cx + half, cy + half]

    finite_points: list[tuple[float, float]] = []
    for uv in (gt_uv, pred_uv):
        for x, y in uv:
            if math.isfinite(float(x)) and math.isfinite(float(y)):
                finite_points.append((float(x), float(y)))

    xs = [bbox[0], bbox[2]] + [x for x, _ in finite_points if -width <= x <= 2 * width]
    ys = [bbox[1], bbox[3]] + [y for _, y in finite_points if -height <= y <= 2 * height]
    margin = max(50.0, 0.35 * size)
    x1, x2 = max(0.0, min(xs) - margin), min(float(width), max(xs) + margin)
    y1, y2 = max(0.0, min(ys) - margin), min(float(height), max(ys) + margin)
    max_side = 760.0
    if (x2 - x1) > max_side or (y2 - y1) > max_side:
        side = min(max_side, max(size * 2.2, 360.0))
        x1, x2 = max(0.0, cx - side / 2), min(float(width), cx + side / 2)
        y1, y2 = max(0.0, cy - side / 2), min(float(height), cy + side / 2)

    crop = image.crop((int(x1), int(y1), int(x2), int(y2)))
    draw = ImageDraw.Draw(crop)

    def shifted(point: Any) -> tuple[float, float]:
        return float(point[0]) - x1, float(point[1]) - y1

    bbox_shifted = [bbox[0] - x1, bbox[1] - y1, bbox[2] - x1, bbox[3] - y1]
    draw.rectangle(bbox_shifted, outline=(40, 160, 255), width=3)
    skeleton = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (0, 5),
        (5, 6),
        (6, 7),
        (7, 8),
        (0, 9),
        (9, 10),
        (10, 11),
        (11, 12),
        (0, 13),
        (13, 14),
        (14, 15),
        (15, 16),
        (0, 17),
        (17, 18),
        (18, 19),
        (19, 20),
    )
    for color, uv in (((40, 220, 80), gt_uv), ((255, 50, 80), pred_uv)):
        for a, b in skeleton:
            xa, ya = shifted(uv[a])
            xb, yb = shifted(uv[b])
            if (
                -50 <= xa <= crop.size[0] + 50
                and -50 <= ya <= crop.size[1] + 50
                and -50 <= xb <= crop.size[0] + 50
                and -50 <= yb <= crop.size[1] + 50
            ):
                draw.line((xa, ya, xb, yb), fill=color, width=3)
        for joint_idx, point in enumerate(uv):
            x, y = shifted(point)
            if -8 <= x <= crop.size[0] + 8 and -8 <= y <= crop.size[1] + 8:
                radius = 6 if joint_idx == 0 else 4
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(0, 0, 0))

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except OSError:
        font = None
        small = None
    title = (
        f"seq {row['seq']} frame {row['frame_idx']} {row['hand']}  "
        f"abs {row['mpjpe_abs_mm']:.1f} root {row['mpjpe_root_mm']:.1f} "
        f"trans {row['transl_l2_mm']:.1f} mm"
    )
    text_bbox = draw.textbbox((0, 0), title, font=font)
    draw.rectangle((0, 0, min(crop.size[0], text_bbox[2] + 12), 54), fill=(0, 0, 0))
    draw.text((6, 5), title, fill=(255, 255, 255), font=font)
    draw.text((6, 31), "green=GT  red=Ours pred  blue=bbox", fill=(230, 230, 230), font=small)
    crop.save(out_path)


def make_contact_sheet(image_paths: list[Path], out_path: Path) -> None:
    thumbs = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        image.thumbnail((360, 300))
        canvas = Image.new("RGB", (360, 300), (20, 20, 20))
        canvas.paste(image, ((360 - image.size[0]) // 2, (300 - image.size[1]) // 2))
        thumbs.append(canvas)
    columns = 3
    rows = math.ceil(len(thumbs) / columns)
    sheet = Image.new("RGB", (columns * 360, rows * 300), (30, 30, 30))
    for index, image in enumerate(thumbs):
        sheet.paste(image, ((index % columns) * 360, (index // columns) * 300))
    sheet.save(out_path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = (
        "rank",
        "seq",
        "frame_idx",
        "raw_frame_id",
        "timestamp_ns",
        "hand",
        "mpjpe_abs_mm",
        "mpjpe_root_mm",
        "pa_mpjpe_mm",
        "mpvpe_abs_mm",
        "mpvpe_root_mm",
        "transl_l2_mm",
        "root_l2_mm",
        "bbx_size",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(rows, 1):
            writer.writerow(public_row(row, rank))


def write_markdown(
    path: Path,
    eval_root: Path,
    top_rows: list[dict[str, Any]],
    top_rows_by_hand: dict[str, list[dict[str, Any]]],
    max_rows: list[dict[str, Any]],
    image_paths: list[Path],
    hand_image_paths: dict[str, list[Path]],
) -> None:
    header = (
        "Rank",
        "Seq",
        "Frame",
        "Raw frame",
        "Hand",
        "MPJPE abs",
        "MPJPE root",
        "PA-MPJPE",
        "MPVPE abs",
        "MPVPE root",
        "Transl. L2",
        "Root L2",
        "Bbox",
    )
    keys = (
        "rank",
        "seq",
        "frame_idx",
        "raw_frame_id",
        "hand",
        "mpjpe_abs_mm",
        "mpjpe_root_mm",
        "pa_mpjpe_mm",
        "mpvpe_abs_mm",
        "mpvpe_root_mm",
        "transl_l2_mm",
        "root_l2_mm",
        "bbx_size",
    )

    def table(rows: list[dict[str, Any]]) -> list[str]:
        lines = ["| " + " | ".join(header) + " |"]
        lines.append("| " + " | ".join(["---:"] * 4 + ["---"] + ["---:"] * 8) + " |")
        for rank, row in enumerate(rows, 1):
            public = public_row(row, rank)
            lines.append("| " + " | ".join(fmt(public[key]) for key in keys) + " |")
        return lines

    lines = [
        "# HOT3D Ours Epoch174 Top Error Frames",
        "",
        f"- Eval root: `{eval_root}`",
        "- Ranking metric: per-hand per-frame `MPJPE abs` in camera space, unit: mm.",
        "- `frame_idx` is local index inside the 150-frame eval sample; `raw_frame_id` / `timestamp_ns` identify the original HOT3D frame.",
        "- Visualization: green = GT projected joints, red = Ours projected joints, blue = eval bbox.",
        "",
        "## Top 20 By MPJPE Abs",
        "",
        *table(top_rows[:20]),
        "",
        "## Max Frame Per Seq And Hand",
        "",
        *table(max_rows),
        "",
    ]
    for hand_name in HAND_NAMES:
        lines.extend(
            [
                f"## Top 20 {hand_name.capitalize()} By MPJPE Abs",
                "",
                *table(top_rows_by_hand[hand_name][:20]),
                "",
            ]
        )
    lines.extend(
        [
        "## Top 12 Visualizations",
        "",
        "![top12 contact sheet](figures/top12_contact_sheet.png)",
        "",
        ]
    )
    for hand_name in HAND_NAMES:
        lines.extend(
            [
                f"### Top {hand_name.capitalize()} Visualizations",
                "",
                f"![top12 {hand_name} contact sheet](figures/top12_{hand_name}_contact_sheet.png)",
                "",
            ]
        )
        for index, image_path in enumerate(hand_image_paths[hand_name], 1):
            lines.append(f"{index}. `{image_path.name}`")
        lines.append("")
    lines.extend(
        [
    ]
    )
    for index, image_path in enumerate(image_paths, 1):
        lines.append(f"{index}. `{image_path.name}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Find and visualize HOT3D Ours per-frame top error cases.")
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--seq", action="append", help="Sequence id. Defaults to the epoch174 12-seq set.")
    parser.add_argument("--top-csv-n", type=int, default=50)
    parser.add_argument("--top-fig-n", type=int, default=12)
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seqs = args.seq or list(DEFAULT_SEQS)
    out_dir = args.out_dir
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.eval_root.resolve(), seqs, args.mano_assets_root)
    rows_sorted = sorted(rows, key=lambda row: row["mpjpe_abs_mm"], reverse=True)
    rows_by_hand = {
        hand_name: sorted(
            [row for row in rows if row["hand"] == hand_name],
            key=lambda row: row["mpjpe_abs_mm"],
            reverse=True,
        )
        for hand_name in HAND_NAMES
    }
    max_rows = []
    for seq in seqs:
        for hand in HAND_NAMES:
            candidates = [row for row in rows if row["seq"] == seq and row["hand"] == hand]
            if candidates:
                max_rows.append(max(candidates, key=lambda row: row["mpjpe_abs_mm"]))
    max_rows = sorted(max_rows, key=lambda row: (int(row["seq"]), row["hand"]))

    write_csv(out_dir / "top50_by_mpjpe_abs.csv", rows_sorted[: args.top_csv_n])
    for hand_name in HAND_NAMES:
        write_csv(out_dir / f"top20_{hand_name}_by_mpjpe_abs.csv", rows_by_hand[hand_name][:20])
    write_csv(out_dir / "max_per_seq_hand.csv", max_rows)
    payload = {
        "eval_root": str(args.eval_root.resolve()),
        "num_valid_hand_frames": len(rows),
        "ranking_metric": "mpjpe_abs_mm",
        "per_frame": [public_row(row) for row in rows],
        "top50_by_mpjpe_abs": [public_row(row, rank) for rank, row in enumerate(rows_sorted[: args.top_csv_n], 1)],
        "top20_by_hand": {
            hand_name: [public_row(row, rank) for rank, row in enumerate(rows_by_hand[hand_name][:20], 1)]
            for hand_name in HAND_NAMES
        },
        "max_per_seq_hand": [public_row(row, rank) for rank, row in enumerate(max_rows, 1)],
    }
    (out_dir / "frame_errors.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    image_paths = []
    for rank, row in enumerate(rows_sorted[: args.top_fig_n], 1):
        image_path = (
            fig_dir
            / f"top_{rank:02d}_seq{row['seq']}_f{row['frame_idx']:03d}_{row['hand']}_abs{row['mpjpe_abs_mm']:.1f}.png"
        )
        draw_case(row, image_path, args.image_root, args.mano_assets_root)
        image_paths.append(image_path)
    make_contact_sheet(image_paths, fig_dir / "top12_contact_sheet.png")

    hand_image_paths: dict[str, list[Path]] = {}
    for hand_name in HAND_NAMES:
        hand_image_paths[hand_name] = []
        for rank, row in enumerate(rows_by_hand[hand_name][: args.top_fig_n], 1):
            image_path = (
                fig_dir
                / f"top_{hand_name}_{rank:02d}_seq{row['seq']}_f{row['frame_idx']:03d}_abs{row['mpjpe_abs_mm']:.1f}.png"
            )
            draw_case(row, image_path, args.image_root, args.mano_assets_root)
            hand_image_paths[hand_name].append(image_path)
        make_contact_sheet(hand_image_paths[hand_name], fig_dir / f"top12_{hand_name}_contact_sheet.png")

    write_markdown(
        out_dir / "README.md",
        args.eval_root.resolve(),
        rows_sorted[:20],
        {hand_name: rows_by_hand[hand_name][:20] for hand_name in HAND_NAMES},
        max_rows,
        image_paths,
        hand_image_paths,
    )

    print(f"wrote {out_dir / 'README.md'}")
    print(f"wrote {out_dir / 'top50_by_mpjpe_abs.csv'}")
    print(f"wrote {out_dir / 'max_per_seq_hand.csv'}")
    print(f"wrote {out_dir / 'frame_errors.json'}")
    print(f"wrote {fig_dir / 'top12_contact_sheet.png'}")
    for rank, row in enumerate(rows_sorted[:5], 1):
        print(
            rank,
            f"seq={row['seq']}",
            f"frame={row['frame_idx']}",
            f"hand={row['hand']}",
            f"abs={row['mpjpe_abs_mm']:.2f}",
            f"root={row['mpjpe_root_mm']:.2f}",
            f"trans={row['transl_l2_mm']:.2f}",
        )


if __name__ == "__main__":
    main()
