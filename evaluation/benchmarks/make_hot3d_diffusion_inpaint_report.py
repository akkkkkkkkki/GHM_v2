from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.make_hot3d_c0_infill_report import render_report


OLD_DESCRIPTION = (
    "Regression predictions are used on visible frames. Selected invisible "
    "hand-frames are reconstructed from the checkpoint's decoded C0 motion "
    "representation using the nearest earlier YOLO-valid regression anchor. "
    "Representation-specific motion is rolled forward, or backward for leading "
    "gaps, without right-endpoint or post correction."
)
NEW_DESCRIPTION = (
    "Visible motion latents are clamped to the forward-noised regression `x0` at "
    "every DDIM step, while all missing frames are sampled jointly in one diffusion "
    "pass. Visible absolute MANO predictions remain regression outputs. Selected "
    "invisible frames use diffusion hand pose and the checkpoint's decoded C0 motion "
    "representation. For `cam0_prev_local_delta`, adjacent "
    "`delta_global_orient_prev` and `transl_delta_prev_local` are composed from the "
    "selected visible anchor; legacy relative-c0 fields retain their original rollout. "
    "No right-endpoint or post correction is applied."
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write the HOT3D regression-clamped diffusion infill report."
    )
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--hot3d-root", required=True)
    parser.add_argument("--visual-sidecar-root", required=True)
    parser.add_argument("--processed-root", required=True)
    parser.add_argument("--diffusion-steps", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    report = render_report(
        payload,
        checkpoint_path=args.checkpoint_path,
        hot3d_root=args.hot3d_root,
        visual_sidecar_root=args.visual_sidecar_root,
        processed_root=args.processed_root,
    )
    report = report.replace(
        "# HOT3D C0 Infill — Invisible Frames Only",
        "# HOT3D Regression-Clamped Diffusion Infill — Invisible Frames Only",
        1,
    ).replace(OLD_DESCRIPTION, NEW_DESCRIPTION, 1)
    report += (
        "\n"
        f"- Diffusion steps: `{args.diffusion_steps}`\n"
        f"- Base seed: `{args.seed}` (per-sequence seed adds the numeric sequence id)\n"
        "- DDIM visible-frame policy: fixed-noise `q(x_reg, t)` trajectory; clean "
        "`x_reg` hard clamp at `t=0`\n"
    )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(report, encoding="utf-8")
    print(args.out_md)


if __name__ == "__main__":
    main()
