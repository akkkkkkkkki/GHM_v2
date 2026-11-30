#!/usr/bin/env python3
"""Export selected HOT3D seq_313 reconstructed right hands as transparent PNGs."""

from __future__ import annotations

from pathlib import Path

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


DATA_DIR = Path(
    "/inspire/hdd/global_user/ky26130/outputs/visualizations/"
    "hot3d_train_seq313_reconstruction_step40000"
)
OUT_DIR = DATA_DIR / "right_hand_transparent"
FRAME_IDS = (90, 106, 113, 134, 148)

# Frame 113 is deliberately distinct; the other frames share one coherent palette.
STANDARD_RGB = np.asarray((0.92, 0.28, 0.38), dtype=np.float32)  # coral red
HIGHLIGHT_RGB = np.asarray((0.08, 0.52, 0.95), dtype=np.float32)  # azure blue
RENDER_SIZE = 768
RENDER_FOCAL = 1180.0


def transparent_crop(rgba: np.ndarray, pad: int = 56) -> Image.Image:
    """Crop an RGBA hand render while keeping enough frame around fingertips."""
    image = Image.fromarray(rgba, mode="RGBA")
    bounds = image.getchannel("A").getbbox()
    if bounds is None:
        raise RuntimeError("Rendered mesh has an empty alpha mask")
    left, top, right, bottom = bounds
    bounds = (
        max(0, left - pad),
        max(0, top - pad),
        min(image.width, right + pad),
        min(image.height, bottom + pad),
    )
    return image.crop(bounds)


def make_colored_mesh_tensors(
    verts: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build the nvdiffrast mesh bundle without importing the demo CLI module."""
    import trimesh

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    return {
        "pos": torch.as_tensor(verts, device=device, dtype=torch.float32),
        "faces": torch.as_tensor(faces, device=device, dtype=torch.int32),
        "vnormals": torch.as_tensor(normals, device=device, dtype=torch.float32),
        "vertex_color": torch.as_tensor(colors, device=device, dtype=torch.float32),
    }


def render_right_hand(
    verts: np.ndarray,
    faces: np.ndarray,
    color: np.ndarray,
    intrinsics: np.ndarray,
    image_size: int,
    device: torch.device,
    glctx: object,
) -> np.ndarray:
    vertex_colors = np.broadcast_to(color[None], (verts.shape[0], 3)).copy()
    mesh_tensors = make_colored_mesh_tensors(verts, faces, vertex_colors, device)
    camera = torch.eye(4, device=device, dtype=torch.float32)[None]
    rgb, depth = nvdiffrast_render(
        K=torch.as_tensor(intrinsics, device=device, dtype=torch.float32),
        H=image_size,
        W=image_size,
        ob_in_cams=camera,
        glctx=glctx,
        mesh_tensors=mesh_tensors,
        bbox2d=None,
        output_size=(image_size, image_size),
        use_light=True,
        is_rgb=True,
        # A camera-facing key light with enough ambient fill to retain knuckle detail.
        light_dir=np.asarray((0.25, -0.18, 1.0), dtype=np.float32),
        light_color=np.asarray((1.0, 0.98, 0.94), dtype=np.float32),
        w_ambient=0.38,
        w_diffuse=0.72,
    )
    rgb_np = np.clip(rgb[0].detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    alpha = (depth[0].detach().cpu().numpy() > 0).astype(np.uint8) * 255
    return np.dstack((rgb_np, alpha))


def center_for_mesh_view(verts: np.ndarray) -> np.ndarray:
    """Keep the predicted pose, but center its wrist-space mesh in a clean view."""
    centered = np.asarray(verts, dtype=np.float32).copy()
    centered -= centered.mean(axis=0, keepdims=True)
    centered[:, 2] += 0.58
    return centered


def main() -> None:
    import nvdiffrast.torch as dr

    device = torch.device("cuda")
    prediction = torch.load(DATA_DIR / "predict_output.pt", map_location="cpu", weights_only=False)
    sample = torch.load(DATA_DIR / "sample.pt", map_location="cpu", weights_only=False)
    verts_all = prediction["pred_geom_c"]["verts"].numpy()
    faces = prediction["right_faces"].numpy().astype(np.int32)
    K = np.asarray(
        (
            (RENDER_FOCAL, 0.0, RENDER_SIZE / 2),
            (0.0, RENDER_FOCAL, RENDER_SIZE / 2),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float32,
    )
    glctx = dr.RasterizeCudaContext()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for frame_id in FRAME_IDS:
        color = HIGHLIGHT_RGB if frame_id == 113 else STANDARD_RGB
        rgba = render_right_hand(
            verts=center_for_mesh_view(verts_all[frame_id, 1]),
            faces=faces,
            color=color,
            intrinsics=K,
            image_size=RENDER_SIZE,
            device=device,
            glctx=glctx,
        )
        transparent_crop(rgba).save(OUT_DIR / f"frame_{frame_id:03d}_right.png")


if __name__ == "__main__":
    main()
