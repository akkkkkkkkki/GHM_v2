#!/usr/bin/env python3
"""Render the RGB XYZ map and camera-space MANO hands for TACO seq_4771."""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from dataset.render_utils import nvdiffrast_render


SOURCE = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/"
    "taco/train/seq_4771.h5"
)
OUT_DIR = Path(
    "/inspire/hdd/global_user/ky26130/renders/taco_train_seq4771_pouring"
)
PREDICTION_DIR = Path(
    "/inspire/hdd/global_user/ky26130/outputs/visualizations/"
    "taco_train_seq4771_pouring_generation_step40000"
)
# Cover the approach, lift, pouring motion, and return across the 142-frame clip.
FRAME_IDS = (0, 18, 35, 52, 70, 88, 105, 123, 141)
LEFT_RGB = np.asarray((0.46, 0.27, 0.92), dtype=np.float32)
RIGHT_RGB = np.asarray((0.95, 0.30, 0.10), dtype=np.float32)
HAND_OUT_DIR = OUT_DIR / "hands_mesh_centered"
VIRTUAL_SIZE = 1024
# Wide enough to keep the furthest two-hand configuration fully in frame.
VIRTUAL_FOCAL = 700.0


def crop_transparent(image: Image.Image, pad: int) -> Image.Image:
    bounds = image.getchannel("A").getbbox()
    if bounds is None:
        raise RuntimeError("The renderer produced an empty alpha mask")
    left, top, right, bottom = bounds
    return image.crop(
        (
            max(0, left - pad),
            max(0, top - pad),
            min(image.width, right + pad),
            min(image.height, bottom + pad),
        )
    )


def render_xyz_map(xyz_map: np.ndarray, first_img: np.ndarray) -> None:
    height, width = xyz_map.shape[:2]
    rgb = np.asarray(
        Image.fromarray(first_img).resize((width, height), Image.Resampling.LANCZOS)
    )
    rows, cols = np.indices((height, width))
    keep = ((rows % 2 == 0) & (cols % 2 == 0)).reshape(-1)
    xyz = xyz_map.reshape(-1, 3)[keep]
    colors = rgb.reshape(-1, 3)[keep] / 255.0

    # Display convention: x right, depth away, y up.
    display = xyz[:, [0, 2, 1]]
    display[:, 2] *= -1
    center = (display.min(axis=0) + display.max(axis=0)) / 2.0
    radius = (display.max(axis=0) - display.min(axis=0)).max() / 2.0

    fig = plt.figure(figsize=(11, 8), dpi=220, facecolor="none")
    ax = fig.add_subplot(111, projection="3d", facecolor="none")
    ax.scatter(
        display[:, 0], display[:, 1], display[:, 2],
        c=colors, s=1.15, linewidths=0, alpha=0.94,
        depthshade=False, rasterized=True,
    )
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_proj_type("persp", focal_length=0.8)
    ax.view_init(elev=4, azim=-98, roll=0)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    out_path = OUT_DIR / "xyzmap_rgb_perspective.png"
    fig.savefig(out_path, transparent=True, pad_inches=0)
    plt.close(fig)
    image = Image.open(out_path).convert("RGBA")
    crop_transparent(image, pad=75).save(out_path)


def mesh_tensors(
    verts: np.ndarray, faces: np.ndarray, colors: np.ndarray, device: torch.device
) -> dict[str, torch.Tensor]:
    import trimesh

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    return {
        "pos": torch.as_tensor(verts, device=device, dtype=torch.float32),
        "faces": torch.as_tensor(faces, device=device, dtype=torch.int32),
        "vnormals": torch.as_tensor(
            np.asarray(mesh.vertex_normals, dtype=np.float32), device=device
        ),
        "vertex_color": torch.as_tensor(colors, device=device, dtype=torch.float32),
    }


def render_hand_frame(
    verts_frame: np.ndarray,
    left_faces: np.ndarray,
    right_faces: np.ndarray,
    device: torch.device,
    glctx: object,
    frame_id: int,
) -> None:
    left_verts, right_verts = verts_frame
    verts = np.concatenate((left_verts, right_verts), axis=0)
    faces = np.concatenate((left_faces, right_faces + len(left_verts)), axis=0)
    # Virtual camera: center the complete two-hand configuration while retaining
    # its pose and left/right relative arrangement from the generation output.
    verts = verts - verts.mean(axis=0, keepdims=True)
    verts[:, 2] += 0.65
    colors = np.concatenate(
        (
            np.broadcast_to(LEFT_RGB, (len(left_verts), 3)),
            np.broadcast_to(RIGHT_RGB, (len(right_verts), 3)),
        ),
        axis=0,
    ).copy()
    height = width = VIRTUAL_SIZE
    intrinsics = np.asarray(
        ((VIRTUAL_FOCAL, 0.0, width / 2), (0.0, VIRTUAL_FOCAL, height / 2), (0.0, 0.0, 1.0)),
        dtype=np.float32,
    )
    rgb, depth = nvdiffrast_render(
        K=torch.as_tensor(intrinsics, device=device, dtype=torch.float32),
        H=height,
        W=width,
        ob_in_cams=torch.eye(4, device=device, dtype=torch.float32)[None],
        glctx=glctx,
        mesh_tensors=mesh_tensors(verts, faces, colors, device),
        bbox2d=None,
        output_size=(height, width),
        use_light=True,
        is_rgb=True,
        # Soft frontal key plus ambient fill preserves finger silhouettes.
        light_dir=np.asarray((0.18, -0.28, 1.0), dtype=np.float32),
        light_color=np.asarray((1.0, 0.98, 0.95), dtype=np.float32),
        w_ambient=0.40,
        w_diffuse=0.68,
    )
    rgb_np = np.clip(rgb[0].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    alpha = (depth[0].cpu().numpy() > 0).astype(np.uint8) * 255
    transparent = Image.fromarray(np.dstack((rgb_np, alpha)))
    crop_transparent(transparent, pad=80).save(HAND_OUT_DIR / f"hands_frame_{frame_id:03d}.png")


def main() -> None:
    import nvdiffrast.torch as dr

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HAND_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(SOURCE, "r") as source:
        xyz_map = source["xyzmap"][:]
        first_img = source["first_img"][:]
        K = source["K_fullimg"][:]

    render_xyz_map(xyz_map, first_img)
    prediction = torch.load(
        PREDICTION_DIR / "predict_output.pt", map_location="cpu", weights_only=False
    )
    # pred_geom_c is the generation output expressed in the dataset camera frame.
    verts = prediction["pred_geom_c"]["verts"].numpy()
    left_faces = prediction["left_faces"].numpy().astype(np.int32)
    right_faces = prediction["right_faces"].numpy().astype(np.int32)
    device = torch.device("cuda")
    glctx = dr.RasterizeCudaContext()
    for frame_id in FRAME_IDS:
        render_hand_frame(
            verts[frame_id], left_faces, right_faces, device, glctx, frame_id,
        )


if __name__ == "__main__":
    main()
