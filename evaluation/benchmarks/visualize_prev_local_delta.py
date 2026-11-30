#!/usr/bin/env python3
"""Visualize a constant C0 translation expressed in rotating root frames."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_PATH = Path(
    "/inspire/hdd/global_user/ky26130/outputs/motion_representation/"
    "prev_local_delta_visualization.png"
)


def rotation_2d(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def main() -> None:
    # Constant displacement in C0; the previous root rotates 15 degrees per frame.
    num_steps = 13
    frame_ids = np.arange(num_steps)
    angles = np.deg2rad(frame_ids * 15.0)
    delta_c0 = np.array([1.0, 0.0])
    delta_local = np.stack(
        [rotation_2d(theta).T @ delta_c0 for theta in angles], axis=0
    )

    sample_ids = np.array([0, 2, 4, 6, 8, 10, 12])
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(sample_ids)))

    fig = plt.figure(figsize=(15.5, 5.2), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.15])

    # Panel 1: fixed C0 view. Translation arrows are identical, while root axes rotate.
    ax_c0 = fig.add_subplot(grid[0, 0])
    positions = np.stack([frame_ids, np.zeros_like(frame_ids)], axis=-1)
    ax_c0.plot(positions[:, 0], positions[:, 1], "o-", color="#377eb8", lw=2)
    for color, idx in zip(colors, sample_ids):
        origin = positions[idx]
        root_x = rotation_2d(angles[idx]) @ np.array([0.62, 0.0])
        root_y = rotation_2d(angles[idx]) @ np.array([0.0, 0.62])
        ax_c0.arrow(
            origin[0], origin[1], root_x[0], root_x[1],
            color=color, width=0.025, head_width=0.13,
            length_includes_head=True, alpha=0.95,
        )
        ax_c0.arrow(
            origin[0], origin[1], root_y[0], root_y[1],
            color=color, width=0.012, head_width=0.09,
            length_includes_head=True, alpha=0.55,
        )
        ax_c0.text(
            origin[0], -0.88, f"{idx}\n{np.rad2deg(angles[idx]):.0f}°",
            ha="center", va="top", fontsize=8, color=color,
        )
    ax_c0.annotate(
        "same C0 delta = (1, 0)",
        xy=(5.5, 0.0), xytext=(5.5, 1.15), ha="center",
        arrowprops={"arrowstyle": "->", "color": "#377eb8"},
        color="#245a87", fontsize=11,
    )
    ax_c0.set_title("A. Fixed C0 view\nconstant translation, rotating root axes")
    ax_c0.set_xlabel("C0 x")
    ax_c0.set_ylabel("C0 y")
    ax_c0.set_xlim(-0.8, num_steps - 0.2)
    ax_c0.set_ylim(-1.25, 1.6)
    ax_c0.set_aspect("equal", adjustable="box")
    ax_c0.grid(alpha=0.2)

    # Panel 2: freeze the previous-root coordinate system and draw its vector values.
    ax_local = fig.add_subplot(grid[0, 1])
    circle = plt.Circle((0, 0), 1.0, fill=False, ls="--", color="0.75")
    ax_local.add_patch(circle)
    for color, idx in zip(colors, sample_ids):
        vec = delta_local[idx]
        ax_local.arrow(
            0.0, 0.0, vec[0], vec[1], color=color,
            width=0.018, head_width=0.09, length_includes_head=True,
        )
        ax_local.text(
            1.12 * vec[0], 1.12 * vec[1], f"f{idx}",
            color=color, ha="center", va="center", fontsize=9,
        )
    ax_local.axhline(0, color="0.45", lw=1)
    ax_local.axvline(0, color="0.45", lw=1)
    ax_local.set_title(
        "B. Values in previous-root frame\n"
        r"$\Delta p_{local}=R_{prev}^{T}\Delta p_{C0}$"
    )
    ax_local.set_xlabel("previous-root local x")
    ax_local.set_ylabel("previous-root local y")
    ax_local.set_xlim(-1.35, 1.35)
    ax_local.set_ylim(-1.35, 1.35)
    ax_local.set_aspect("equal", adjustable="box")
    ax_local.grid(alpha=0.2)

    # Panel 3: local components change, even though vector magnitude stays one.
    ax_components = fig.add_subplot(grid[0, 2])
    ax_components.plot(
        frame_ids, delta_local[:, 0], "o-", lw=2,
        color="#e41a1c", label=r"local $\Delta x$",
    )
    ax_components.plot(
        frame_ids, delta_local[:, 1], "o-", lw=2,
        color="#4daf4a", label=r"local $\Delta y$",
    )
    ax_components.plot(
        frame_ids, np.linalg.norm(delta_local, axis=-1), "--", lw=2,
        color="#377eb8", label="magnitude",
    )
    ax_components.axhline(0, color="0.5", lw=1)
    ax_components.set_title("C. Local coordinates per frame\ncomponents change; magnitude does not")
    ax_components.set_xlabel("frame / previous-root angle = frame × 15°")
    ax_components.set_ylabel("value")
    ax_components.set_xticks(frame_ids[::2])
    ax_components.set_ylim(-1.15, 1.15)
    ax_components.grid(alpha=0.25)
    ax_components.legend(loc="lower left")

    fig.suptitle(
        "Constant translation in C0 expressed in uniformly rotating previous-root frames",
        fontsize=15,
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
