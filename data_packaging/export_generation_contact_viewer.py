#!/usr/bin/env python3
'''Export generation caches to a static interactive C0 contact viewer.'''

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import load_pt  # noqa: E402
from script.export_c0_rollout_first_pointcloud_rerun import (  # noqa: E402
    decode_scene,
)
from script.export_generation_dir_rerun import (  # noqa: E402
    requested_sequence_ids,
    selected_caches,
)
from script.render_c0_rollout_first_pointcloud import (  # noqa: E402
    focus_geometry_points,
    load_first_pointcloud,
)


ASSET_DIR = ROOT_DIR / 'script/assets/generation_contact_viewer'
DTYPE_NAMES = {
    np.dtype(np.float32): 'float32',
    np.dtype(np.uint8): 'uint8',
    np.dtype(np.uint32): 'uint32',
}


@dataclass
class BinaryWriter:
    path: Path

    def __post_init__(self) -> None:
        self.payload = bytearray()
        self.arrays: dict[str, dict[str, Any]] = {}

    def add(self, name: str, value: Any, dtype: Any) -> None:
        array = np.ascontiguousarray(value, dtype=dtype)
        while len(self.payload) % max(array.dtype.itemsize, 4):
            self.payload.append(0)
        offset = len(self.payload)
        raw = array.tobytes(order='C')
        self.payload.extend(raw)
        self.arrays[name] = {
            'dtype': DTYPE_NAMES[array.dtype],
            'shape': list(array.shape),
            'offset': offset,
            'nbytes': len(raw),
        }

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(self.payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Export generation caches to a browser-native fixed-C0 pointcloud '
            'viewer with MANO contact-distance heatmaps.'
        )
    )
    parser.add_argument(
        'input_dir',
        type=Path,
        help='Evaluation run, seq directory, or .work/generation cache.',
    )
    parser.add_argument('--task', choices=('generation', 'generation_wrist'), default='generation')
    parser.add_argument('--seq', nargs='+', default=None)
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument('--max-display-points', type=int, default=50000)
    parser.add_argument('--fps', type=float, default=30.0)
    parser.add_argument('--scene-crop-margin', type=float, default=0.25)
    parser.add_argument('--min-camera-z', type=float, default=0.02)
    parser.add_argument('--max-camera-z', type=float, default=3.0)
    parser.add_argument(
        '--exclude-gt-hand-radius-mm',
        type=float,
        default=8.0,
        help=(
            'Remove first-frame xyz points within this distance of the GT hand '
            'surface before contact queries; 0 disables removal.'
        ),
    )
    parser.add_argument('--mano-assets-root', type=Path, default=ROOT_DIR / 'assets/mano_v1_2')
    parser.add_argument('--force', action='store_true')
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.max_display_points < 1:
        raise ValueError('--max-display-points must be positive')
    if args.fps <= 0:
        raise ValueError('--fps must be positive')
    if args.exclude_gt_hand_radius_mm < 0:
        raise ValueError('--exclude-gt-hand-radius-mm cannot be negative')
    if args.max_camera_z < 0:
        raise ValueError('--max-camera-z cannot be negative')
    for asset in ('viewer.html', 'viewer.js', 'viewer.css'):
        if not (ASSET_DIR / asset).is_file():
            raise FileNotFoundError(ASSET_DIR / asset)


def as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return as_text(value[0]) if value else None
    if hasattr(value, 'detach'):
        value = value.detach().cpu().tolist()
    text = str(value).strip()
    return text or None


def scene_text(sample: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    prediction_text = as_text(prediction.get('text'))
    sample_caption = as_text(sample.get('caption')) or as_text(sample.get('text'))
    options = sample.get('text_options')
    if not isinstance(options, (list, tuple)):
        options = []
    text_options = [text for value in options if (text := as_text(value))]
    primary = prediction_text or sample_caption or '(no text condition saved)'
    return {
        'primary': primary,
        'prediction': prediction_text,
        'sample_caption': sample_caption,
        'options': text_options,
    }


def slug(value: str) -> str:
    result = re.sub(r'[^A-Za-z0-9_.+-]+', '_', value).strip('_')
    return result or 'sequence'


def full_pointcloud(
    sample: dict[str, Any],
    pred_verts: np.ndarray,
    active_hands: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    focus = focus_geometry_points(pred_verts, active_hands)
    point_args = SimpleNamespace(
        min_camera_z=args.min_camera_z,
        max_camera_z=args.max_camera_z,
        scene_crop_margin=args.scene_crop_margin,
        max_points=0,
    )
    return load_first_pointcloud(sample, focus, point_args)


def exclude_initial_hand_points(
    points: np.ndarray,
    colors: np.ndarray | None,
    gt_verts: np.ndarray | None,
    valid: np.ndarray,
    radius_m: float,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    if radius_m <= 0 or gt_verts is None:
        return points, colors, 0
    surfaces = [gt_verts[0, hand] for hand in range(2) if valid[0, hand]]
    if not surfaces:
        return points, colors, 0
    surface = np.concatenate(surfaces, axis=0)
    distance, _ = cKDTree(surface).query(points, k=1, workers=-1)
    keep = distance > radius_m
    removed = int((~keep).sum())
    return points[keep], colors[keep] if colors is not None else None, removed


def downsample_points(
    points: np.ndarray,
    colors: np.ndarray | None,
    limit: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    if points.shape[0] <= limit:
        return points, colors
    rng = np.random.default_rng(17)
    keep = np.sort(rng.choice(points.shape[0], size=limit, replace=False))
    return points[keep], colors[keep] if colors is not None else None


def contact_distances(
    scene_points: np.ndarray,
    pred_verts: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    if not scene_points.size:
        raise ValueError('No scene points remain for contact-distance queries')
    result = np.full(pred_verts.shape[:-1], np.nan, dtype=np.float32)
    tree = cKDTree(scene_points)
    for hand in range(2):
        frame_indices = np.flatnonzero(valid[:, hand])
        if not frame_indices.size:
            continue
        query = pred_verts[frame_indices, hand].reshape(-1, 3)
        distance, _ = tree.query(query, k=1, workers=-1)
        result[frame_indices, hand] = distance.reshape(frame_indices.size, -1)
    return result


def scene_bounds(points: np.ndarray, pred_verts: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    chunks = [points]
    selected = pred_verts[valid]
    if selected.size:
        chunks.append(selected.reshape(-1, 3))
    all_points = np.concatenate(chunks, axis=0)
    minimum = np.nanmin(all_points, axis=0)
    maximum = np.nanmax(all_points, axis=0)
    center = (minimum + maximum) * 0.5
    span = max(float(np.max(maximum - minimum)), 0.10)
    return {
        'min': minimum.tolist(),
        'max': maximum.tolist(),
        'center': center.tolist(),
        'span': span,
    }


def camera_metadata(sample: dict[str, Any]) -> dict[str, Any]:
    intrinsic = np.asarray(sample.get('K_fullimg'), dtype=np.float32)
    if intrinsic.ndim == 3:
        intrinsic = intrinsic[0]
    first_img = np.asarray(sample.get('first_img'))
    if first_img.ndim == 4:
        first_img = first_img[0]
    if intrinsic.shape != (3, 3) or first_img.ndim != 3:
        return {
            'position': [0.0, 0.0, 0.0],
            'look_direction': [0.0, 0.0, 1.0],
            'up': [0.0, -1.0, 0.0],
            'vertical_fov_deg': 52.0,
        }
    height, width = first_img.shape[:2]
    fy = float(intrinsic[1, 1])
    vertical_fov_deg = float(np.degrees(2.0 * np.arctan2(height * 0.5, fy)))
    return {
        'position': [0.0, 0.0, 0.0],
        'look_direction': [0.0, 0.0, 1.0],
        'up': [0.0, -1.0, 0.0],
        'vertical_fov_deg': vertical_fov_deg,
        'image_width': int(width),
        'image_height': int(height),
        'intrinsic': intrinsic.tolist(),
    }


def export_scene(
    name: str,
    cache_dir: Path,
    out_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    scene_slug = slug(name)
    binary_path = out_dir / 'data' / f'{scene_slug}.bin'
    manifest_path = out_dir / 'data' / f'{scene_slug}.json'
    if not args.force and binary_path.is_file() and manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding='utf-8'))
        print(f'[contact-viewer] reuse {manifest_path}', flush=True)
        return catalog_row(payload, manifest_path, binary_path)
    if not args.force and (binary_path.exists() or manifest_path.exists()):
        raise FileExistsError(
            f'Incomplete cached viewer output at {manifest_path} / {binary_path}; '
            'pass --force to replace it'
        )

    scene_args = SimpleNamespace(
        c0_anchor_source='gt',
        mano_assets_root=str(args.mano_assets_root.expanduser().resolve()),
        show_gt=True,
        frame_stride=1,
        max_frames=0,
        max_points=1,
        scene_crop_margin=args.scene_crop_margin,
        min_camera_z=args.min_camera_z,
        max_camera_z=args.max_camera_z,
    )
    scene = decode_scene(name, cache_dir, scene_args)
    sample = load_pt(cache_dir / 'sample.pt')
    prediction = load_pt(cache_dir / 'predict_output.pt')
    points, colors, point_meta = full_pointcloud(
        sample,
        scene.pred_verts,
        scene.active_hands,
        args,
    )
    points, colors, removed = exclude_initial_hand_points(
        points,
        colors,
        scene.gt_verts,
        scene.valid,
        args.exclude_gt_hand_radius_mm / 1000.0,
    )
    distance = contact_distances(points, scene.pred_verts, scene.valid)
    display_points, display_colors = downsample_points(
        points,
        colors,
        args.max_display_points,
    )
    if display_colors is None:
        display_colors_u8 = np.full((display_points.shape[0], 3), 145, dtype=np.uint8)
    else:
        display_colors_u8 = np.clip(display_colors * 255.0, 0, 255).round().astype(np.uint8)

    writer = BinaryWriter(binary_path)
    writer.add('point_positions', display_points, np.float32)
    writer.add('point_colors', display_colors_u8, np.uint8)
    writer.add('pred_vertices', scene.pred_verts, np.float32)
    writer.add('pred_joints', scene.pred_joints, np.float32)
    writer.add('contact_distance_m', distance, np.float32)
    writer.add('valid', scene.valid.astype(np.uint8), np.uint8)
    writer.add('left_faces', scene.faces[0], np.uint32)
    writer.add('right_faces', scene.faces[1], np.uint32)
    if scene.gt_verts is not None and scene.gt_joints is not None:
        writer.add('gt_vertices', scene.gt_verts, np.float32)
        writer.add('gt_joints', scene.gt_joints, np.float32)
    writer.write()

    text = scene_text(sample, prediction)
    payload = {
        'schema': 'gen_hand_generation_contact_viewer_v1',
        'name': name,
        'task': args.task,
        'cache_dir': str(cache_dir),
        'coordinate_space': 'raw_camera_frame_0',
        'coordinate_transform': 'sample.T_w2c_raw[0]',
        'units': 'meters',
        'length': int(scene.pred_verts.shape[0]),
        'fps': float(args.fps),
        'hands': ['left', 'right'],
        'active_hands': scene.active_hands.astype(bool).tolist(),
        'text': text,
        'binary': binary_path.name,
        'arrays': writer.arrays,
        'bounds': scene_bounds(display_points, scene.pred_verts, scene.valid),
        'camera': camera_metadata(sample),
        'pointcloud': {
            **point_meta,
            'contact_query_points_after_hand_exclusion': int(points.shape[0]),
            'display_points': int(display_points.shape[0]),
            'excluded_gt_hand_radius_mm': float(args.exclude_gt_hand_radius_mm),
            'excluded_points': removed,
        },
        'contact': {
            'kind': 'nearest_euclidean_distance_to_filtered_first_frame_xyzmap',
            'distance_array': 'contact_distance_m',
            'default_threshold_mm': 8.0,
            'caveat': (
                'Distances are to static frame-0 geometry, not to later moving-object geometry.'
            ),
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return catalog_row(payload, manifest_path, binary_path)


def catalog_row(
    payload: dict[str, Any],
    manifest_path: Path,
    binary_path: Path,
) -> dict[str, Any]:
    return {
        'name': payload['name'],
        'manifest': f'data/{manifest_path.name}',
        'binary': f'data/{binary_path.name}',
        'text': payload['text']['primary'],
        'frames': payload['length'],
        'display_points': int(payload['pointcloud']['display_points']),
        'contact_query_points': int(
            payload['pointcloud']['contact_query_points_after_hand_exclusion']
        ),
    }


def write_index(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    cards = []
    for row in rows:
        href = f"viewer.html?scene={row['manifest']}"
        cards.append(
            '<a class="card" href="' + href + '">'
            '<strong>' + row['name'] + '</strong>'
            '<span>' + str(row['frames']) + ' frames · '
            + str(row['display_points']) + ' displayed points</span>'
            '<p>' + html_escape(row['text']) + '</p></a>'
        )
    html = '''<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Generation C0 Contact Viewer</title><link rel="stylesheet" href="viewer.css"></head>
<body class="index"><main><h1>Generation C0 Contact Viewer</h1>
<p>Fixed first-frame point cloud · C0 MANO · contact-distance heatmap</p>
<section class="cards">''' + '\n'.join(cards) + '''</section></main></body></html>'''
    (out_dir / 'index.html').write_text(html, encoding='utf-8')


def html_escape(value: str) -> str:
    return (
        value.replace('&', '&amp;')
        .replace('<', '&lt;')
        .replace('>', '&gt;')
        .replace('"', '&quot;')
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    input_dir = args.input_dir.expanduser().resolve()
    requested = requested_sequence_ids(args.seq)
    scenes = selected_caches(input_dir, args.task, requested)
    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else input_dir / f'{args.task}_contact_viewer'
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for asset in ('viewer.html', 'viewer.js', 'viewer.css'):
        shutil.copy2(ASSET_DIR / asset, out_dir / asset)

    rows = []
    for index, (name, cache_dir) in enumerate(scenes, start=1):
        print(f'[contact-viewer] {index}/{len(scenes)} {name}', flush=True)
        rows.append(export_scene(name, cache_dir, out_dir, args))
    write_index(out_dir, rows)
    catalog = {
        'schema': 'gen_hand_generation_contact_catalog_v1',
        'input_dir': str(input_dir),
        'task': args.task,
        'sequences': rows,
    }
    (out_dir / 'catalog.json').write_text(
        json.dumps(catalog, indent=2) + '\n', encoding='utf-8'
    )
    print(f'[contact-viewer] index: {out_dir / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
