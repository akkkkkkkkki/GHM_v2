from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import trimesh


LEFT_COLOR = np.array([0.10, 0.74, 0.70], dtype=np.float32)
RIGHT_COLOR = np.array([0.95, 0.48, 0.33], dtype=np.float32)


@dataclass
class RenderOutput:
    rgb: np.ndarray
    overlay: np.ndarray | None
    mask: np.ndarray
    depth: np.ndarray
    meta: dict[str, Any]


def make_fixed_intrinsics(width: int, height: int, focal: float) -> np.ndarray:
    return np.array(
        [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _make_colored_mesh_tensors(
    verts: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    vertex_normals = np.array(mesh.vertex_normals, dtype=np.float32, copy=True)
    return {
        "pos": torch.as_tensor(verts, device=device, dtype=torch.float32),
        "faces": torch.as_tensor(faces, device=device, dtype=torch.int32),
        "vnormals": torch.as_tensor(vertex_normals, device=device, dtype=torch.float32),
        "vertex_color": torch.as_tensor(colors, device=device, dtype=torch.float32),
    }


def _mano_faces(mano_layer: Any) -> np.ndarray:
    if hasattr(mano_layer, "get_mano_closed_faces"):
        faces = mano_layer.get_mano_closed_faces()
    elif hasattr(mano_layer, "th_faces"):
        faces = mano_layer.th_faces
    else:
        raise AttributeError("MANO layer does not expose faces.")

    if isinstance(faces, torch.Tensor):
        faces = faces.detach().cpu().numpy()
    return np.asarray(faces, dtype=np.int32)


def _merge_hands(
    verts_frame: np.ndarray,
    valid_hands: np.ndarray,
    endecoder: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    merged_verts: list[np.ndarray] = []
    merged_faces: list[np.ndarray] = []
    merged_colors: list[np.ndarray] = []
    rendered_hands: list[str] = []
    vert_offset = 0

    hand_specs = [
        ("left", 0, endecoder.mano_layer_left, LEFT_COLOR),
        ("right", 1, endecoder.mano_layer_right, RIGHT_COLOR),
    ]
    for name, hand_idx, mano_layer, color in hand_specs:
        if not bool(valid_hands[hand_idx]):
            continue
        verts = np.asarray(verts_frame[hand_idx], dtype=np.float32)
        faces = _mano_faces(mano_layer) + vert_offset
        colors = np.broadcast_to(color[None, :], (verts.shape[0], 3)).copy()
        merged_verts.append(verts)
        merged_faces.append(faces)
        merged_colors.append(colors)
        rendered_hands.append(name)
        vert_offset += verts.shape[0]

    if not merged_verts:
        raise ValueError("No valid hands available for rendering.")

    return (
        np.concatenate(merged_verts, axis=0),
        np.concatenate(merged_faces, axis=0),
        np.concatenate(merged_colors, axis=0),
        rendered_hands,
    )


def render_frame(
    verts_frame: np.ndarray,
    valid_hands: np.ndarray,
    endecoder: Any,
    K: np.ndarray,
    height: int,
    width: int,
    render_device: torch.device,
    background_rgb: np.ndarray | None = None,
    glctx: Any | None = None,
) -> RenderOutput:
    if render_device.type != "cuda":
        raise RuntimeError(
            "nvdiffrast rendering requires a CUDA device in this demo script. "
            f"Got render_device={render_device}."
        )

    import nvdiffrast.torch as dr
    from dataset.render_utils import nvdiffrast_render

    verts, faces, colors, rendered_hands = _merge_hands(verts_frame, valid_hands, endecoder)
    mesh_tensors = _make_colored_mesh_tensors(verts, faces, colors, render_device)
    if glctx is None:
        glctx = dr.RasterizeCudaContext()
    K_t = torch.as_tensor(K, device=render_device, dtype=torch.float32)
    ob_in_cams = torch.eye(4, device=render_device, dtype=torch.float32)[None]

    color, depth = nvdiffrast_render(
        K=K_t,
        H=height,
        W=width,
        ob_in_cams=ob_in_cams,
        glctx=glctx,
        mesh_tensors=mesh_tensors,
        bbox2d=None,
        output_size=(height, width),
        use_light=True,
        is_rgb=True,
        w_ambient=0.65,
        w_diffuse=0.35,
    )

    rgb = np.clip(color[0].detach().cpu().numpy() * 255.0, 0.0, 255.0).astype(np.uint8)
    depth_np = depth[0].detach().cpu().numpy()
    mask = depth_np > 0

    overlay = None
    if background_rgb is not None:
        bg = np.asarray(background_rgb, dtype=np.uint8)
        if bg.shape[:2] != (height, width):
            raise ValueError(
                f"Background size {bg.shape[:2]} does not match render size {(height, width)}"
            )
        overlay = bg.copy()
        overlay[mask] = rgb[mask]

    return RenderOutput(
        rgb=rgb,
        overlay=overlay,
        mask=mask,
        depth=depth_np,
        meta={
            "height": height,
            "width": width,
            "rendered_hands": rendered_hands,
        },
    )
