"""
Depth alignment utilities for aligning metric depth to mesh-rendered depth.
"""

import csv
import json

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import nvdiffrast.torch as dr
from .render_utils import nvdiffrast_render
from .utils import depth2xyz


def prepare_alignment_depth(raw_depth, depth_source: str) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Normalize raw depth input into a 2D depth map for alignment.

    Returns:
        metric_depth: (H, W) depth used by align_depth_to_mesh
        source_xyz_map: original (H, W, 3) xyz map for sources like MOGE, else None
    """
    depth = np.asarray(raw_depth, dtype=np.float32)

    if depth_source == "moge":
        if depth.ndim != 3 or depth.shape[-1] != 3:
            raise ValueError(
                f"Expected MOGE xyz map with shape (H, W, 3), got {depth.shape}."
            )
        return depth[..., 2], depth

    if depth.ndim != 2:
        raise ValueError(
            f"Expected 2D depth map for {depth_source}, got {depth.shape}."
        )

    return depth, None


def build_aligned_xyz_map(
    aligned_depth,
    cam_intr,
    depth_source: str,
    *,
    source_xyz_map=None,
    scale: float = 1.0,
    is_minimeter: bool = False,
) -> torch.Tensor:
    """
    Build the final xyz map after depth alignment.

    For MOGE, preserve the original xyz map and apply the same global scale used
    during depth alignment. For other sources, back-project the aligned depth.
    """
    aligned_depth_t = torch.as_tensor(aligned_depth, dtype=torch.float32)

    if depth_source == "moge":
        if source_xyz_map is None:
            raise ValueError("source_xyz_map is required for depth_source='moge'.")

        xyz_map = torch.as_tensor(source_xyz_map, dtype=torch.float32).clone()
        xyz_map *= float(scale)
        xyz_map[aligned_depth_t <= 0] = 0.0
        return xyz_map

    xyz_map, _ = depth2xyz(aligned_depth_t, cam_intr, is_minimeter=is_minimeter)
    return xyz_map


def make_mesh_tensors_simple(verts: np.ndarray, faces: np.ndarray, device: torch.device) -> dict:
    """
    Create mesh tensors for nvdiffrast rendering.

    Args:
        verts: (N, 3) vertices in camera space
        faces: (M, 3) face indices
        device: torch device

    Returns:
        dict with pos, faces, vnormals, vertex_color
    """
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    vnormals = mesh.vertex_normals.astype(np.float32)

    # Default gray color
    vertex_color = np.ones((verts.shape[0], 3), dtype=np.float32) * 0.5

    return {
        "pos": torch.as_tensor(verts, device=device, dtype=torch.float32),
        "faces": torch.as_tensor(faces, device=device, dtype=torch.int32),
        "vnormals": torch.as_tensor(vnormals, device=device, dtype=torch.float32),
        "vertex_color": torch.as_tensor(vertex_color, device=device, dtype=torch.float32),
    }


def render_mesh_depth(
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    H: int,
    W: int,
    glctx,
    device: torch.device = None,
) -> np.ndarray:
    """
    Render mesh to get depth map using nvdiffrast.

    Args:
        verts: (N, 3) vertices in camera space
        faces: (M, 3) face indices
        K: (3, 3) camera intrinsic matrix
        H: image height
        W: image width
        glctx: nvdiffrast CUDA context
        device: torch device (default: cuda)

    Returns:
        depth: (H, W) rendered depth map
    """
    if device is None:
        device = torch.device("cuda")

    K_t = torch.as_tensor(K, dtype=torch.float32, device=device)
    mesh_tensors = make_mesh_tensors_simple(verts, faces, device)

    # Identity pose since verts are already in camera space
    ob_in_cams = torch.eye(4, dtype=torch.float32, device=device)[None]

    _, rendered_depth = nvdiffrast_render(
        K=K_t,
        H=H,
        W=W,
        ob_in_cams=ob_in_cams,
        glctx=glctx,
        mesh_tensors=mesh_tensors,
        bbox2d=None,
        output_size=(H, W),
        use_light=False,
        is_rgb=False,
    )

    return rendered_depth[0].detach().cpu().numpy()


def optimize_depth_scale(
    metric_depth: np.ndarray,
    rendered_depth: np.ndarray,
    mask: np.ndarray = None,
    loss_type: str = "huber",
    huber_delta: float = 0.02,
    lr: float = 5e-2,
    steps: int = 300,
    sample: int = 200000,
    verbose: bool = False,
) -> dict:
    """
    Optimize a positive scalar `scale` so that `scale * metric_depth` matches `rendered_depth`
    on pixels where `mask` is True.

    Uses log-scale parameterization to enforce positivity.

    Args:
        metric_depth: (H, W) metric depth from sensor/prediction
        rendered_depth: (H, W) rendered depth from mesh
        mask: (H, W) boolean mask for valid overlap pixels (auto-computed if None)
        loss_type: "huber", "l1", or "l2"
        huber_delta: delta for huber loss
        lr: learning rate
        steps: optimization steps
        sample: max number of pixels to sample (for speed)
        verbose: print optimization progress

    Returns:
        dict with scale, init_scale, num_samples
    """
    md = np.asarray(metric_depth, dtype=np.float32)
    rd = np.asarray(rendered_depth, dtype=np.float32)

    # Auto-compute mask if not provided
    if mask is None:
        mask = np.isfinite(rd) & (rd > 0) & np.isfinite(md) & (md > 0)
    else:
        mask = np.asarray(mask, dtype=bool)

    if md.shape != rd.shape or md.shape != mask.shape:
        raise ValueError(f"Shape mismatch: metric {md.shape}, rendered {rd.shape}, mask {mask.shape}")

    ys, xs = np.where(mask)
    if ys.size == 0:
        raise ValueError("Empty mask: no overlapping valid pixels to optimize on.")

    # Random subsample for speed
    if sample is not None and ys.size > sample:
        rng = np.random.default_rng(0)
        idx = rng.choice(ys.size, size=sample, replace=False)
        ys, xs = ys[idx], xs[idx]

    md_v = torch.from_numpy(md[ys, xs])
    rd_v = torch.from_numpy(rd[ys, xs])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    md_v = md_v.to(device)
    rd_v = rd_v.to(device)

    # Good initialization: median ratio (robust)
    eps = 1e-6
    ratio0 = torch.median(rd_v / torch.clamp(md_v, min=eps)).clamp(0.01, 100.0)
    log_s = torch.nn.Parameter(torch.log(ratio0))
    opt = torch.optim.Adam([log_s], lr=lr)

    def loss_fn(pred, gt):
        if loss_type == "l2":
            return torch.mean((pred - gt) ** 2)
        if loss_type == "l1":
            return torch.mean(torch.abs(pred - gt))
        if loss_type == "huber":
            return F.smooth_l1_loss(pred, gt, beta=huber_delta)
        raise ValueError(f"Unknown loss_type: {loss_type}")

    for t in range(steps):
        opt.zero_grad(set_to_none=True)
        s = torch.exp(log_s)
        pred = s * md_v
        loss = loss_fn(pred, rd_v)
        loss.backward()
        opt.step()

        if verbose and (t in (0, 1, 2) or (t + 1) % 50 == 0 or t == steps - 1):
            with torch.no_grad():
                s_val = float(torch.exp(log_s).item())
                mae = float(torch.mean(torch.abs(pred - rd_v)).item())
                print(f"step {t+1:4d}/{steps} | loss={float(loss.item()):.6f} | scale={s_val:.6f} | mae={mae:.6f}")

    scale = float(torch.exp(log_s).detach().cpu().item())
    return {
        "scale": scale,
        "init_scale": float(ratio0.detach().cpu().item()),
        "num_samples": int(md_v.numel()),
    }


def compute_alignment_metrics(
    metric_depth: np.ndarray,
    aligned_depth: np.ndarray,
    rendered_depth: np.ndarray,
) -> dict:
    """
    Quantify alignment quality on the rendered/visible region.

    Returns metrics for the overlap between rendered mesh depth and predicted depth.
    Absolute errors are reported in millimeters for readability.
    """
    md = np.asarray(metric_depth, dtype=np.float32)
    ad = np.asarray(aligned_depth, dtype=np.float32)
    rd = np.asarray(rendered_depth, dtype=np.float32)

    rendered_valid = np.isfinite(rd) & (rd > 0)
    metric_valid = np.isfinite(md) & (md > 0)
    aligned_valid = np.isfinite(ad) & (ad > 0)

    before_mask = rendered_valid & metric_valid
    after_mask = rendered_valid & aligned_valid

    overlap_count = int(after_mask.sum())
    rendered_count = int(rendered_valid.sum())
    metric_count = int(metric_valid.sum())
    aligned_count = int(aligned_valid.sum())

    metrics = {
        "rendered_valid_count": rendered_count,
        "metric_valid_count": metric_count,
        "aligned_valid_count": aligned_count,
        "overlap_count": overlap_count,
        "overlap_ratio_rendered": float(overlap_count / max(rendered_count, 1)),
        "overlap_ratio_metric": float(overlap_count / max(metric_count, 1)),
        "mae_before_mm": np.nan,
        "median_ae_before_mm": np.nan,
        "rmse_before_mm": np.nan,
        "median_rel_before": np.nan,
        "mae_after_mm": np.nan,
        "median_ae_after_mm": np.nan,
        "rmse_after_mm": np.nan,
        "median_rel_after": np.nan,
        "mae_improve_mm": np.nan,
        "mae_improve_ratio": np.nan,
    }

    if before_mask.any():
        diff_before = md[before_mask] - rd[before_mask]
        abs_before = np.abs(diff_before)
        rel_before = abs_before / np.clip(rd[before_mask], 1e-6, None)
        metrics.update(
            {
                "mae_before_mm": float(abs_before.mean() * 1000.0),
                "median_ae_before_mm": float(np.median(abs_before) * 1000.0),
                "rmse_before_mm": float(np.sqrt(np.mean(diff_before ** 2)) * 1000.0),
                "median_rel_before": float(np.median(rel_before)),
            }
        )

    if after_mask.any():
        diff_after = ad[after_mask] - rd[after_mask]
        abs_after = np.abs(diff_after)
        rel_after = abs_after / np.clip(rd[after_mask], 1e-6, None)
        metrics.update(
            {
                "mae_after_mm": float(abs_after.mean() * 1000.0),
                "median_ae_after_mm": float(np.median(abs_after) * 1000.0),
                "rmse_after_mm": float(np.sqrt(np.mean(diff_after ** 2)) * 1000.0),
                "median_rel_after": float(np.median(rel_after)),
            }
        )

    if np.isfinite(metrics["mae_before_mm"]) and np.isfinite(metrics["mae_after_mm"]):
        metrics["mae_improve_mm"] = float(metrics["mae_before_mm"] - metrics["mae_after_mm"])
        metrics["mae_improve_ratio"] = float(
            metrics["mae_improve_mm"] / max(metrics["mae_before_mm"], 1e-6)
        )

    return metrics


def compute_depth_comparison_metrics(
    pred_depth: np.ndarray,
    target_depth: np.ndarray,
    *,
    prefix: str = "gt",
) -> dict:
    """
    Compare one depth map against another on their valid overlap.

    Args:
        pred_depth: predicted/aligned depth map, shape (H, W)
        target_depth: reference depth map, shape (H, W)
        prefix: metric prefix in the returned dict
    """
    pd = np.asarray(pred_depth, dtype=np.float32)
    td = np.asarray(target_depth, dtype=np.float32)
    if pd.shape != td.shape:
        raise ValueError(f"Shape mismatch: pred {pd.shape}, target {td.shape}")

    pred_valid = np.isfinite(pd) & (pd > 0)
    target_valid = np.isfinite(td) & (td > 0)
    overlap_mask = pred_valid & target_valid

    overlap_count = int(overlap_mask.sum())
    pred_count = int(pred_valid.sum())
    target_count = int(target_valid.sum())

    metrics = {
        f"{prefix}_pred_valid_count": pred_count,
        f"{prefix}_target_valid_count": target_count,
        f"{prefix}_overlap_count": overlap_count,
        f"{prefix}_overlap_ratio_pred": float(overlap_count / max(pred_count, 1)),
        f"{prefix}_overlap_ratio_target": float(overlap_count / max(target_count, 1)),
        f"{prefix}_mae_mm": np.nan,
        f"{prefix}_median_ae_mm": np.nan,
        f"{prefix}_rmse_mm": np.nan,
        f"{prefix}_median_rel": np.nan,
    }

    if overlap_mask.any():
        diff = pd[overlap_mask] - td[overlap_mask]
        abs_diff = np.abs(diff)
        rel_diff = abs_diff / np.clip(td[overlap_mask], 1e-6, None)
        metrics.update(
            {
                f"{prefix}_mae_mm": float(abs_diff.mean() * 1000.0),
                f"{prefix}_median_ae_mm": float(np.median(abs_diff) * 1000.0),
                f"{prefix}_rmse_mm": float(np.sqrt(np.mean(diff ** 2)) * 1000.0),
                f"{prefix}_median_rel": float(np.median(rel_diff)),
            }
        )

    return metrics


def save_metrics_json(metrics: dict, save_path: str) -> None:
    with open(save_path, "w") as f:
        json.dump(metrics, f, indent=2)


def save_metrics_csv(rows: list[dict], save_path: str) -> None:
    if not rows:
        return

    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with open(save_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def align_depth_to_mesh(
    metric_depth: np.ndarray,
    hand_verts: np.ndarray,
    hand_faces: np.ndarray,
    obj_verts: np.ndarray = None,
    obj_faces: np.ndarray = None,
    K: np.ndarray = None,
    H: int = None,
    W: int = None,
    glctx = None,
    min_overlap_ratio: float = 0.001,
    verbose: bool = False,
) -> dict:
    """
    Align metric depth to mesh-rendered depth.

    Args:
        metric_depth: (H, W) metric depth from sensor/prediction
        hand_verts: (N_hand, 3) hand vertices in camera space
        hand_faces: (M_hand, 3) hand face indices
        obj_verts: (N_obj, 3) object vertices in camera space (optional, can be None)
        obj_faces: (M_obj, 3) object face indices (optional, can be None)
        K: (3, 3) camera intrinsic matrix
        H: image height (auto from metric_depth if None)
        W: image width (auto from metric_depth if None)
        glctx: nvdiffrast CUDA context
        min_overlap_ratio: minimum overlap ratio to consider alignment valid
        verbose: print debug info

    Returns:
        dict with:
            - aligned_depth: (H, W) aligned depth
            - scale: optimized scale factor
            - success: whether alignment succeeded
            - error: error message if failed
    """
    if H is None:
        H = metric_depth.shape[0]
    if W is None:
        W = metric_depth.shape[1]

    # Validate hand mesh (optional - obj can be used alone if hand is invalid)
    hand_valid = (
        hand_verts is not None
        and hand_faces is not None
        and np.asarray(hand_verts).size > 0
        and np.asarray(hand_faces).size > 0
    )
    if hand_valid:
        hand_verts = np.asarray(hand_verts, dtype=np.float32)
        hand_faces = np.asarray(hand_faces, dtype=np.int32)
    else:
        hand_verts = None
        hand_faces = None

    # Check if obj data is valid (not None and not empty)
    has_obj = (
        obj_verts is not None
        and obj_faces is not None
        and np.asarray(obj_verts).size > 0
        and np.asarray(obj_faces).size > 0
    )

    if has_obj and hand_valid:
        obj_verts = np.asarray(obj_verts, dtype=np.float32)
        obj_faces = np.asarray(obj_faces, dtype=np.int32)
        # Merge meshes: obj + hand
        verts = np.concatenate([obj_verts, hand_verts], axis=0)
        faces = np.concatenate([obj_faces, hand_faces + len(obj_verts)], axis=0)
        if verbose:
            print(f"[align] Using hand + obj mesh: hand={len(hand_verts)} verts, obj={len(obj_verts)} verts")
    elif has_obj:
        # Use obj only (hand is invalid)
        verts = np.asarray(obj_verts, dtype=np.float32)
        faces = np.asarray(obj_faces, dtype=np.int32)
        if verbose:
            print(f"[align] Using obj mesh only (hand invalid): obj={len(verts)} verts")
    elif hand_valid:
        # Use hand only (obj is invalid)
        verts = hand_verts
        faces = hand_faces
        if verbose:
            print(f"[align] Using hand mesh only (obj invalid): {len(hand_verts)} verts")
    else:
        # No valid mesh at all
        rendered_depth = np.zeros_like(metric_depth, dtype=np.float32)
        metrics = compute_alignment_metrics(metric_depth, metric_depth, rendered_depth)
        return {
            "aligned_depth": metric_depth,
            "rendered_depth": rendered_depth,
            "scale": 1.0,
            "success": False,
            "error": "both hand and obj meshes are invalid",
            "metrics": metrics,
        }

    device = torch.device("cuda")

    # Render mesh depth
    try:
        rendered_depth = render_mesh_depth(verts, faces, K, H, W, glctx, device)
    except Exception as e:
        rendered_depth = np.zeros_like(metric_depth, dtype=np.float32)
        metrics = compute_alignment_metrics(metric_depth, metric_depth, rendered_depth)
        return {
            "aligned_depth": metric_depth,
            "rendered_depth": rendered_depth,
            "scale": 1.0,
            "success": False,
            "error": f"Render failed: {str(e)}",
            "metrics": metrics,
        }

    # Compute overlap mask
    md = np.asarray(metric_depth, dtype=np.float32)
    valid_overlap = np.isfinite(rendered_depth) & (rendered_depth > 0) & np.isfinite(md) & (md > 0)
    overlap_count = valid_overlap.sum()
    total_rendered = (np.isfinite(rendered_depth) & (rendered_depth > 0)).sum()

    if verbose:
        print(f"Overlap pixels: {overlap_count}, rendered pixels: {total_rendered}")

    # Check minimum overlap
    if total_rendered == 0 or overlap_count / max(total_rendered, 1) < min_overlap_ratio:
        metrics = compute_alignment_metrics(metric_depth, metric_depth, rendered_depth)
        return {
            "aligned_depth": metric_depth,
            "rendered_depth": rendered_depth,
            "scale": 1.0,
            "success": False,
            "error": f"Insufficient overlap: {overlap_count}/{total_rendered}",
            "overlap_count": int(overlap_count),
            "metrics": metrics,
        }

    # Optimize scale
    try:
        result = optimize_depth_scale(
            metric_depth=md,
            rendered_depth=rendered_depth,
            mask=valid_overlap,
            verbose=verbose,
        )
        scale = result["scale"]
    except Exception as e:
        metrics = compute_alignment_metrics(metric_depth, metric_depth, rendered_depth)
        return {
            "aligned_depth": metric_depth,
            "rendered_depth": rendered_depth,
            "scale": 1.0,
            "success": False,
            "error": f"Optimization failed: {str(e)}",
            "overlap_count": int(overlap_count),
            "metrics": metrics,
        }

    # Apply scale
    aligned_depth = scale * md
    print(scale)
    metrics = compute_alignment_metrics(metric_depth, aligned_depth, rendered_depth)

    return {
        "aligned_depth": aligned_depth,
        "rendered_depth": rendered_depth,
        "scale": scale,
        "success": True,
        "error": None,
        "overlap_count": int(overlap_count),
        "init_scale": result.get("init_scale"),
        "metrics": metrics,
    }


def visualize_alignment(
    metric_depth: np.ndarray,
    aligned_depth: np.ndarray,
    rendered_depth: np.ndarray,
    scale: float,
    save_path: str = None,
    show: bool = True,
) -> None:
    """
    Visualize depth alignment results.

    Args:
        metric_depth: (H, W) original metric depth
        aligned_depth: (H, W) aligned depth (scale * metric_depth)
        rendered_depth: (H, W) rendered depth from mesh
        scale: the optimized scale factor
        save_path: path to save the figure (optional)
        show: whether to display the figure
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: depth maps
    valid_rd = rendered_depth[np.isfinite(rendered_depth) & (rendered_depth > 0)]
    if len(valid_rd) > 0:
        vmin, vmax = np.percentile(valid_rd, [1, 99])
    else:
        vmin, vmax = 0, 1

    im0 = axes[0, 0].imshow(metric_depth, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title("Metric Depth (original)")
    plt.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].imshow(rendered_depth, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0, 1].set_title("Rendered Depth (from mesh)")
    plt.colorbar(im1, ax=axes[0, 1])

    im2 = axes[0, 2].imshow(aligned_depth, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0, 2].set_title(f"Aligned Depth (scale={scale:.4f})")
    plt.colorbar(im2, ax=axes[0, 2])

    # Row 2: difference maps
    diff_before = metric_depth - rendered_depth
    diff_after = aligned_depth - rendered_depth

    mask = np.isfinite(rendered_depth) & (rendered_depth > 0) & np.isfinite(metric_depth) & (metric_depth > 0)
    diff_vals = np.abs(diff_after[mask])
    if len(diff_vals) > 0:
        diff_max = np.percentile(diff_vals, 95)
    else:
        diff_max = 0.1

    im3 = axes[1, 0].imshow(diff_before, cmap="RdBu", vmin=-diff_max * 5, vmax=diff_max * 5)
    axes[1, 0].set_title("Diff Before (metric - rendered)")
    plt.colorbar(im3, ax=axes[1, 0])

    im4 = axes[1, 1].imshow(diff_after, cmap="RdBu", vmin=-diff_max, vmax=diff_max)
    axes[1, 1].set_title("Diff After (aligned - rendered)")
    plt.colorbar(im4, ax=axes[1, 1])

    # Overlap mask
    axes[1, 2].imshow(mask.astype(float), cmap="gray")
    axes[1, 2].set_title(f"Overlap Mask ({mask.sum()} pixels)")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def visualize_depth_detail(
    depth: np.ndarray,
    title: str = "Depth Map",
    save_path: str = None,
    show: bool = True,
    vmin: float = None,
    vmax: float = None,
    cmap: str = "viridis",
    figsize: tuple = (12, 10),
    dpi: int = 200,
) -> None:
    """
    Visualize a single depth map with high detail.

    Args:
        depth: (H, W) depth map
        title: title for the figure
        save_path: path to save the figure (optional)
        show: whether to display the figure
        vmin: minimum value for colormap (auto if None)
        vmax: maximum value for colormap (auto if None)
        cmap: colormap name
        figsize: figure size
        dpi: dots per inch for saving
    """
    import matplotlib.pyplot as plt

    depth = np.asarray(depth, dtype=np.float32)

    # Auto compute vmin/vmax from valid pixels
    valid_mask = np.isfinite(depth) & (depth > 0)
    valid_depth = depth[valid_mask]

    if len(valid_depth) == 0:
        print(f"[visualize_depth_detail] No valid depth pixels in {title}")
        return

    if vmin is None:
        vmin = np.percentile(valid_depth, 1)
    if vmax is None:
        vmax = np.percentile(valid_depth, 99)

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    im = ax.imshow(depth, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(f"{title}\nshape={depth.shape}, range=[{valid_depth.min():.4f}, {valid_depth.max():.4f}]")

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Depth (m)")

    # Add statistics text
    stats_text = (
        f"Valid pixels: {valid_mask.sum()} / {depth.size} ({100*valid_mask.sum()/depth.size:.1f}%)\n"
        f"Mean: {valid_depth.mean():.4f} m\n"
        f"Std: {valid_depth.std():.4f} m\n"
        f"Min: {valid_depth.min():.4f} m\n"
        f"Max: {valid_depth.max():.4f} m"
    )
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved depth detail to {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def align_depth_to_joints(
    metric_depth: np.ndarray,
    joints_3d_c: np.ndarray,
    K: np.ndarray,
    H: int = None,
    W: int = None,
    min_valid_joints: int = 5,
    outlier_threshold: float = 0.3,
    use_robust_estimation: bool = True,
) -> dict:
    """
    Align metric depth to 3D joint points by finding a scale factor.

    This function projects 3D joints to 2D, samples metric depth at those locations,
    and computes a scale factor such that: scale * metric_depth[proj_joints] ≈ joints_3d_c[:, 2]

    Args:
        metric_depth: (H, W) metric depth map
        joints_3d_c: (N, 3) or (2, 21, 3) joint positions in camera coordinates
        K: (3, 3) camera intrinsic matrix
        H: image height (default: from metric_depth)
        W: image width (default: from metric_depth)
        min_valid_joints: minimum number of valid joints required
        outlier_threshold: threshold for outlier rejection (relative error)
        use_robust_estimation: use median instead of mean for scale estimation

    Returns:
        dict with:
            - aligned_depth: (H, W) aligned depth map
            - scale: computed scale factor
            - success: whether alignment succeeded
            - error: error message if failed
            - num_valid_joints: number of valid joints used
            - joint_errors: per-joint errors after alignment (mm)
    """
    metric_depth = np.asarray(metric_depth, dtype=np.float32)
    joints_3d_c = np.asarray(joints_3d_c, dtype=np.float32)
    K = np.asarray(K, dtype=np.float32)

    if H is None:
        H = metric_depth.shape[0]
    if W is None:
        W = metric_depth.shape[1]

    # Reshape joints if needed: (2, 21, 3) -> (42, 3)
    if joints_3d_c.ndim == 3:
        original_shape = joints_3d_c.shape
        joints_3d_c = joints_3d_c.reshape(-1, 3)
    else:
        original_shape = None

    # Project joints to 2D
    # joints_3d_c: (N, 3), we need to project using K
    # proj = K @ [x, y, z]^T = [fx*x + cx*z, fy*y + cy*z, z]^T
    # pixel = [fx*x/z + cx, fy*y/z + cy]

    joints_z = joints_3d_c[:, 2]  # (N,)

    # Filter joints with invalid z (behind camera or at camera plane)
    valid_z_mask = joints_z > 1e-3

    # Project to 2D
    joints_homo = joints_3d_c.copy()  # (N, 3)
    proj_2d_homo = (K @ joints_homo.T).T  # (N, 3)

    # Normalize by z to get pixel coordinates
    pixel_coords = np.zeros((len(joints_3d_c), 2), dtype=np.float32)
    pixel_coords[:, 0] = proj_2d_homo[:, 0] / np.clip(proj_2d_homo[:, 2], 1e-6, None)  # x
    pixel_coords[:, 1] = proj_2d_homo[:, 1] / np.clip(proj_2d_homo[:, 2], 1e-6, None)  # y

    # Round to nearest pixel
    pixel_x = np.round(pixel_coords[:, 0]).astype(np.int32)
    pixel_y = np.round(pixel_coords[:, 1]).astype(np.int32)

    # Filter valid pixels (within image bounds)
    valid_pixel_mask = (pixel_x >= 0) & (pixel_x < W) & (pixel_y >= 0) & (pixel_y < H)

    # Combine all validity checks
    valid_mask = valid_z_mask & valid_pixel_mask

    # Sample metric depth at valid pixel locations
    sampled_depths = np.zeros(len(joints_3d_c), dtype=np.float32)
    sampled_depths[valid_mask] = metric_depth[pixel_y[valid_mask], pixel_x[valid_mask]]

    # Filter points where sampled depth is invalid or zero
    valid_depth_mask = valid_mask & (sampled_depths > 1e-3) & np.isfinite(sampled_depths)

    num_valid = valid_depth_mask.sum()

    if num_valid < min_valid_joints:
        return {
            "aligned_depth": metric_depth,
            "scale": 1.0,
            "success": False,
            "error": f"Insufficient valid joints: {num_valid} < {min_valid_joints}",
            "num_valid_joints": int(num_valid),
            "joint_errors": None,
        }

    # Compute scale: joints_z = scale * sampled_depth
    # scale = joints_z / sampled_depth
    valid_joints_z = joints_z[valid_depth_mask]
    valid_sampled_depths = sampled_depths[valid_depth_mask]
    valid_indices = np.where(valid_depth_mask)[0]

    scale_ratios = valid_joints_z / valid_sampled_depths

    # Outlier rejection
    if use_robust_estimation and len(scale_ratios) > min_valid_joints:
        median_scale = np.median(scale_ratios)
        abs_dev = np.abs(scale_ratios - median_scale)
        mad = np.median(abs_dev)

        # Reject outliers based on median absolute deviation
        inlier_mask = abs_dev <= (outlier_threshold * median_scale + 3 * mad)

        if inlier_mask.sum() >= min_valid_joints:
            scale_ratios = scale_ratios[inlier_mask]
            valid_joints_z = valid_joints_z[inlier_mask]
            valid_sampled_depths = valid_sampled_depths[inlier_mask]
            valid_indices = valid_indices[inlier_mask]
            num_valid = len(scale_ratios)

    # Compute final scale
    if use_robust_estimation:
        scale = float(np.median(scale_ratios))
    else:
        scale = float(np.mean(scale_ratios))

    # Apply scale to get aligned depth
    aligned_depth = scale * metric_depth

    # Compute per-joint errors for diagnostics
    joint_errors = np.full(len(joints_3d_c), np.nan, dtype=np.float32)
    aligned_sampled = scale * valid_sampled_depths
    joint_errors_valid = np.abs(valid_joints_z - aligned_sampled) * 1000.0  # Convert to mm

    # Map back to original indices
    for idx, err in zip(valid_indices, joint_errors_valid):
        joint_errors[idx] = err

    return {
        "aligned_depth": aligned_depth,
        "scale": scale,
        "success": True,
        "error": None,
        "num_valid_joints": int(num_valid),
        "joint_errors": joint_errors,
        "mean_error_mm": float(np.nanmean(joint_errors)) if not np.all(np.isnan(joint_errors)) else np.nan,
        "median_error_mm": float(np.nanmedian(joint_errors)) if not np.all(np.isnan(joint_errors)) else np.nan,
    }


def visualize_joint_depth_alignment(
    metric_depth: np.ndarray,
    aligned_depth: np.ndarray,
    joints_3d_c: np.ndarray,
    K: np.ndarray,
    scale: float,
    save_path: str = None,
    show: bool = True,
    joint_errors: np.ndarray = None,
    num_valid_joints: int = None,
) -> None:
    """
    Visualize the results of joint-based depth alignment.

    Creates a figure with:
    - Original and aligned depth maps with joint projections overlaid
    - Scatter plot comparing joint depths vs sampled depths (before/after)
    - Bar chart of per-joint errors
    - Summary statistics

    Args:
        metric_depth: (H, W) original metric depth
        aligned_depth: (H, W) aligned depth map
        joints_3d_c: (N, 3) or (2, 21, 3) joint positions in camera coordinates
        K: (3, 3) camera intrinsic matrix
        scale: the computed scale factor
        save_path: path to save the figure (optional)
        show: whether to display the figure
        joint_errors: per-joint errors in mm (optional)
        num_valid_joints: number of valid joints used (optional)
    """
    import matplotlib.pyplot as plt

    joints_3d_c = np.asarray(joints_3d_c, dtype=np.float32)

    # Reshape joints if needed
    if joints_3d_c.ndim == 3:
        joints_flat = joints_3d_c.reshape(-1, 3)
    else:
        joints_flat = joints_3d_c

    # Project joints to 2D
    joints_homo = joints_flat.copy()
    proj_2d_homo = (K @ joints_homo.T).T

    pixel_coords = np.zeros((len(joints_flat), 2), dtype=np.float32)
    pixel_coords[:, 0] = proj_2d_homo[:, 0] / np.clip(proj_2d_homo[:, 2], 1e-6, None)
    pixel_coords[:, 1] = proj_2d_homo[:, 1] / np.clip(proj_2d_homo[:, 2], 1e-6, None)

    pixel_x = np.round(pixel_coords[:, 0]).astype(np.int32)
    pixel_y = np.round(pixel_coords[:, 1]).astype(np.int32)

    H, W = metric_depth.shape
    valid_mask = (pixel_x >= 0) & (pixel_x < W) & (pixel_y >= 0) & (pixel_y < H) & (joints_flat[:, 2] > 1e-3)

    # Sample depths
    sampled_metric = np.zeros(len(joints_flat), dtype=np.float32)
    sampled_aligned = np.zeros(len(joints_flat), dtype=np.float32)
    sampled_metric[valid_mask] = metric_depth[pixel_y[valid_mask], pixel_x[valid_mask]]
    sampled_aligned[valid_mask] = aligned_depth[pixel_y[valid_mask], pixel_x[valid_mask]]

    joints_z = joints_flat[:, 2]

    # Create figure
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Determine color range for depth maps
    valid_depth = aligned_depth[np.isfinite(aligned_depth) & (aligned_depth > 0)]
    if len(valid_depth) > 0:
        vmin, vmax = np.percentile(valid_depth, [1, 99])
    else:
        vmin, vmax = 0, 1

    # Plot 1: Original depth with joints
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(metric_depth, cmap="viridis", vmin=vmin, vmax=vmax)
    ax1.scatter(pixel_coords[valid_mask, 0], pixel_coords[valid_mask, 1],
                c='red', s=20, alpha=0.6, marker='o')
    ax1.set_title("Metric Depth + Joints")
    plt.colorbar(im1, ax=ax1, fraction=0.046)

    # Plot 2: Aligned depth with joints
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(aligned_depth, cmap="viridis", vmin=vmin, vmax=vmax)
    ax2.scatter(pixel_coords[valid_mask, 0], pixel_coords[valid_mask, 1],
                c='red', s=20, alpha=0.6, marker='o')
    ax2.set_title(f"Aligned Depth (scale={scale:.4f})")
    plt.colorbar(im2, ax=ax2, fraction=0.046)

    # Plot 3: Difference map
    ax3 = fig.add_subplot(gs[0, 2])
    diff = aligned_depth - metric_depth
    valid_diff = diff[np.isfinite(diff)]
    if len(valid_diff) > 0:
        diff_max = np.percentile(np.abs(valid_diff), 95)
    else:
        diff_max = 0.1
    im3 = ax3.imshow(diff, cmap="RdBu", vmin=-diff_max, vmax=diff_max)
    ax3.set_title("Difference (Aligned - Metric)")
    plt.colorbar(im3, ax=ax3, fraction=0.046)

    # Plot 4: Before alignment scatter
    ax4 = fig.add_subplot(gs[1, 0])
    valid_for_plot = valid_mask & (sampled_metric > 1e-3)
    if valid_for_plot.any():
        ax4.scatter(sampled_metric[valid_for_plot], joints_z[valid_for_plot],
                   alpha=0.5, s=30, c='blue')
        # Add diagonal line
        plot_min = min(sampled_metric[valid_for_plot].min(), joints_z[valid_for_plot].min())
        plot_max = max(sampled_metric[valid_for_plot].max(), joints_z[valid_for_plot].max())
        ax4.plot([plot_min, plot_max], [plot_min, plot_max], 'r--', alpha=0.5, label='y=x')
        ax4.set_xlabel("Sampled Metric Depth (m)")
        ax4.set_ylabel("Joint Z (m)")
        ax4.set_title("Before Alignment")
        ax4.legend()
        ax4.grid(True, alpha=0.3)

    # Plot 5: After alignment scatter
    ax5 = fig.add_subplot(gs[1, 1])
    valid_for_plot = valid_mask & (sampled_aligned > 1e-3)
    if valid_for_plot.any():
        ax5.scatter(sampled_aligned[valid_for_plot], joints_z[valid_for_plot],
                   alpha=0.5, s=30, c='green')
        # Add diagonal line
        plot_min = min(sampled_aligned[valid_for_plot].min(), joints_z[valid_for_plot].min())
        plot_max = max(sampled_aligned[valid_for_plot].max(), joints_z[valid_for_plot].max())
        ax5.plot([plot_min, plot_max], [plot_min, plot_max], 'r--', alpha=0.5, label='y=x')
        ax5.set_xlabel("Sampled Aligned Depth (m)")
        ax5.set_ylabel("Joint Z (m)")
        ax5.set_title("After Alignment")
        ax5.legend()
        ax5.grid(True, alpha=0.3)

    # Plot 6: Error statistics
    ax6 = fig.add_subplot(gs[1, 2])
    if joint_errors is not None:
        valid_errors = joint_errors[~np.isnan(joint_errors)]
        if len(valid_errors) > 0:
            ax6.hist(valid_errors, bins=20, alpha=0.7, color='orange', edgecolor='black')
            ax6.axvline(np.mean(valid_errors), color='red', linestyle='--',
                       label=f'Mean: {np.mean(valid_errors):.1f} mm')
            ax6.axvline(np.median(valid_errors), color='blue', linestyle='--',
                       label=f'Median: {np.median(valid_errors):.1f} mm')
            ax6.set_xlabel("Error (mm)")
            ax6.set_ylabel("Frequency")
            ax6.set_title("Joint Error Distribution")
            ax6.legend()
            ax6.grid(True, alpha=0.3)

    # Plot 7: Per-joint error bar chart
    ax7 = fig.add_subplot(gs[2, :])
    if joint_errors is not None:
        joint_indices = np.arange(len(joint_errors))
        colors = ['green' if not np.isnan(e) else 'gray' for e in joint_errors]
        ax7.bar(joint_indices, np.nan_to_num(joint_errors, nan=0), color=colors, alpha=0.7)
        ax7.set_xlabel("Joint Index")
        ax7.set_ylabel("Error (mm)")
        ax7.set_title("Per-Joint Alignment Error")
        ax7.grid(True, alpha=0.3, axis='y')

        # Add statistics text
        valid_errors = joint_errors[~np.isnan(joint_errors)]
        if len(valid_errors) > 0:
            stats_text = (
                f"Valid joints: {num_valid_joints if num_valid_joints is not None else len(valid_errors)}/{len(joint_errors)}\n"
                f"Mean error: {np.mean(valid_errors):.2f} mm\n"
                f"Median error: {np.median(valid_errors):.2f} mm\n"
                f"Std error: {np.std(valid_errors):.2f} mm\n"
                f"Max error: {np.max(valid_errors):.2f} mm\n"
                f"Scale: {scale:.4f}"
            )
            ax7.text(0.98, 0.98, stats_text, transform=ax7.transAxes,
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                    fontsize=10)

    plt.suptitle("Joint-Based Depth Alignment Visualization", fontsize=14, fontweight='bold')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved joint alignment visualization to {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def visualize_depth_comparison(
    depth1: np.ndarray,
    depth2: np.ndarray,
    title1: str = "Depth 1",
    title2: str = "Depth 2",
    save_path: str = None,
    show: bool = True,
    cmap: str = "viridis",
    figsize: tuple = (16, 6),
    dpi: int = 200,
) -> None:
    """
    Side-by-side comparison of two depth maps with shared colormap range.

    Args:
        depth1: (H, W) first depth map
        depth2: (H, W) second depth map
        title1: title for first depth
        title2: title for second depth
        save_path: path to save the figure (optional)
        show: whether to display the figure
        cmap: colormap name
        figsize: figure size
        dpi: dots per inch for saving
    """
    import matplotlib.pyplot as plt

    depth1 = np.asarray(depth1, dtype=np.float32)
    depth2 = np.asarray(depth2, dtype=np.float32)

    # Compute shared vmin/vmax from both
    valid1 = depth1[np.isfinite(depth1) & (depth1 > 0)]
    valid2 = depth2[np.isfinite(depth2) & (depth2 > 0)]

    all_valid = np.concatenate([valid1, valid2]) if len(valid1) > 0 and len(valid2) > 0 else (valid1 if len(valid1) > 0 else valid2)

    if len(all_valid) == 0:
        print("[visualize_depth_comparison] No valid depth pixels")
        return

    vmin = np.percentile(all_valid, 1)
    vmax = np.percentile(all_valid, 99)

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Depth 1
    im1 = axes[0].imshow(depth1, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[0].set_title(f"{title1}\nshape={depth1.shape}")
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # Depth 2
    im2 = axes[1].imshow(depth2, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[1].set_title(f"{title2}\nshape={depth2.shape}")
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    # Difference
    diff = depth1 - depth2
    valid_diff = diff[np.isfinite(diff)]
    if len(valid_diff) > 0:
        diff_max = np.percentile(np.abs(valid_diff), 95)
    else:
        diff_max = 0.1

    im3 = axes[2].imshow(diff, cmap="RdBu", vmin=-diff_max, vmax=diff_max)
    axes[2].set_title(f"Difference ({title1} - {title2})")
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved depth comparison to {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)
