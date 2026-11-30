#!/usr/bin/env python3
"""Render generation outputs for the TACO brushing sequence, seq_6830."""

from pathlib import Path

import render_taco_seq4771_pouring_assets as renderer


ROOT = Path("/inspire/hdd/global_user/ky26130")
renderer.SOURCE = ROOT / "gen_hand_offline_data/gen_hand/ego/taco/train/seq_6830.h5"
renderer.PREDICTION_DIR = (
    ROOT / "outputs/visualizations/taco_train_seq6830_brushing_generation_step40000"
)
renderer.OUT_DIR = ROOT / "renders/taco_train_seq6830_brushing"
renderer.HAND_OUT_DIR = renderer.OUT_DIR / "hands_mesh_centered"
renderer.FRAME_IDS = (0, 45, 90, 135, 180, 225, 270, 315, 358)


if __name__ == "__main__":
    renderer.main()
