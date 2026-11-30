from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import load_data  # noqa: E402
from demo.common import normalize_sample_inplace, sample_caption_text, save_json, tensor_to_python  # noqa: E402
from script.eval_metrics.h5_sample import (  # noqa: E402
    prepare_egodex_bboxes,
    prepare_egodex_missing_kp2d,
    prepare_egodex_t_w2c_raw,
)


DEFAULT_PACKAGES_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego"
)
DEFAULT_EGODEX_RAW_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/egodex/test"
)


def sanitize_name(value: str) -> str:
    value = value.rsplit(".", 1)[0]
    value = re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("_")
    return value or "run"


def infer_run_name_from_ckpt(path: Path) -> str:
    parts = path.parts
    if "runs" in parts:
        index = parts.index("runs")
        if index + 1 < len(parts):
            return parts[index + 1]
    ckpt_dir = path.parent
    if ckpt_dir.name == "checkpoints":
        return ckpt_dir.parent.name
    return ckpt_dir.name


def infer_ckpt_label(path: Path) -> str:
    match = re.search(r"epoch=?([0-9]+)", str(path))
    if match:
        return f"epoch{match.group(1)}"
    return sanitize_name(path.name)


def infer_ckpt_dir_name(path: Path) -> str:
    return f"{sanitize_name(infer_run_name_from_ckpt(path))}__{sanitize_name(infer_ckpt_label(path))}"


def normalize_seq(seq: str) -> str:
    name = Path(seq).stem
    return name.removeprefix("seq_")


def parse_case(raw: str) -> tuple[str, str, str]:
    parts = re.split(r"[:,]", raw)
    if len(parts) != 3:
        raise ValueError(f"Expected case as dataset:split:seq, got {raw!r}")
    dataset, split, seq = (part.strip() for part in parts)
    if not dataset or split not in {"train", "val", "test"} or not seq:
        raise ValueError(f"Expected case as dataset:split:seq, got {raw!r}")
    return dataset, split, normalize_seq(seq)


def parse_text_options(value: Any) -> list[Any]:
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return [value]
        return list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def materialize_text(sample: dict[str, Any], explicit_text: str | None) -> tuple[str, str, int | None]:
    text_source = "none"
    text_for_payload = ""
    text_option_index: int | None = None
    text_caption: str | None = None

    if explicit_text is not None:
        sample.pop("text_embed", None)
        sample.pop("text_embeds", None)
        sample.pop("text_options", None)
        sample["caption"] = [explicit_text]
        sample["has_text"] = torch.tensor(bool(explicit_text.strip()), dtype=torch.bool)
        text_for_payload = explicit_text
        text_source = "provided"
    elif "text_embeds" in sample:
        text_embeds = sample["text_embeds"]
        text_options = parse_text_options(sample.get("text_options", []))
        if torch.is_tensor(text_embeds) and text_embeds.ndim == 3 and int(text_embeds.shape[0]) > 0:
            sample["text_embed"] = text_embeds[0]
            text_option_index = 0
            if text_options:
                text_caption = str(text_options[0])
            text_source = "sample_embed"
        else:
            sample["text_embed"] = torch.zeros(77, 1024, dtype=torch.float32)
            text_option_index = -1
            text_source = "none"
        sample.pop("text_embeds", None)

    if isinstance(sample.get("caption"), str):
        sample["caption"] = [sample["caption"]]

    normalize_sample_inplace(sample)

    if explicit_text is None:
        if sample.get("text_embed") is not None:
            text_for_payload = text_caption or sample_caption_text(sample)
            if text_source == "none":
                text_source = "sample_embed"
        else:
            text_for_payload = sample_caption_text(sample)

    if not isinstance(sample.get("has_text"), torch.Tensor):
        sample["has_text"] = torch.tensor(sample.get("has_text", False), dtype=torch.bool)

    has_text_value = bool(sample["has_text"].detach().cpu().item())
    needs_text_encoding = sample.get("text_embed") is None and has_text_value and bool(text_for_payload)
    if needs_text_encoding:
        raise RuntimeError(
            "Sample has text but no cached text_embed/text_embeds. "
            "Materialize with --text or add cached text embeddings first."
        )

    if sample.get("text_embed") is None:
        sample["caption"] = [""]
        sample["has_text"] = torch.tensor(False, dtype=torch.bool)
        sample.setdefault("mask", {})["has_text"] = False
        sample["text_embed"] = torch.zeros(77, 1024, dtype=torch.float32)
        text_for_payload = ""
        text_source = "none"

    return text_for_payload, text_source, text_option_index


def build_manifest(
    *,
    ckpt_path: Path,
    h5_path: Path,
    dataset: str,
    split: str,
    seq: str,
    seq_dir: Path,
    exp: str,
    config_name: str,
) -> dict[str, Any]:
    work_dir = seq_dir / ".work"
    reconstruction_dir = work_dir / "reconstruction"
    return {
        "status": "ok",
        "failed_step": None,
        "exit_code": 0,
        "ckpt_path": str(ckpt_path),
        "h5_path": str(h5_path),
        "dataset": dataset,
        "split": split,
        "seq": seq,
        "device": "sample-only",
        "config_name": config_name,
        "exp": exp,
        "output_dir": str(seq_dir),
        "tasks": ["reconstruction"],
        "videos": {},
        "work_dir": str(work_dir),
        "work_dirs": {"reconstruction": str(reconstruction_dir)},
        "logs_dir": str(seq_dir / "logs"),
    }


def materialize_one(args: argparse.Namespace, dataset: str, split: str, seq: str, run_dir_name: str) -> Path:
    h5_path = args.packages_root / dataset / split / f"seq_{seq}.h5"
    if not h5_path.is_file():
        raise FileNotFoundError(h5_path)

    seq_dir = args.out_root / dataset / split / run_dir_name / f"seq_{seq}"
    reconstruction_dir = seq_dir / ".work" / "reconstruction"
    reconstruction_dir.mkdir(parents=True, exist_ok=True)
    (seq_dir / "logs").mkdir(parents=True, exist_ok=True)

    sample = load_data(h5_path)
    prepare_egodex_bboxes(sample)
    prepare_egodex_t_w2c_raw(sample, args.egodex_raw_root)
    prepare_egodex_missing_kp2d(sample)
    text_for_payload, text_source, text_option_index = materialize_text(sample, args.text)
    sample["mode"] = "reconstruction"

    sample_pt_path = reconstruction_dir / "sample.pt"
    torch.save(sample, sample_pt_path)
    save_json(
        reconstruction_dir / "input_sample.info.json",
        {
            "sample_path": str(h5_path),
            "length": int(sample["length"]),
            "mode": "reconstruction",
            "disable_kp2d": False,
            "seed": args.seed,
            "config_name": args.config_name,
            "exp": args.exp,
            "text_source": text_source,
            "text": text_for_payload if text_for_payload else None,
            "text_option_index": text_option_index if text_source == "sample_embed" else None,
            "meta": tensor_to_python(sample.get("meta", {})),
            "keys": sorted(sample.keys()),
        },
    )
    save_json(
        seq_dir / "manifest.json",
        build_manifest(
            ckpt_path=args.ckpt_path,
            h5_path=h5_path,
            dataset=dataset,
            split=split,
            seq=seq,
            seq_dir=seq_dir,
            exp=args.exp or "",
            config_name=args.config_name,
        ),
    )
    print(f"[materialize] {dataset}/{split}/seq_{seq} -> {sample_pt_path}", flush=True)
    return reconstruction_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize reconstruction sample.pt files for metric eval without running diffusion/render.",
    )
    parser.add_argument("--case", action="append", required=True, help="dataset:split:seq, repeatable.")
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--packages-root", type=Path, default=DEFAULT_PACKAGES_ROOT)
    parser.add_argument(
        "--egodex-raw-root",
        type=Path,
        default=DEFAULT_EGODEX_RAW_ROOT,
        help="Raw EgoDex test root containing source HDF5/MP4 files.",
    )
    parser.add_argument("--out-root", type=Path, default=ROOT_DIR / "eval_out")
    parser.add_argument("--run-name", default=None, help="Override run__epoch directory name.")
    parser.add_argument("--text", type=str)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--config-name", default="config")
    parser.add_argument("--exp", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.ckpt_path = args.ckpt_path.expanduser().resolve()
    args.packages_root = args.packages_root.expanduser().resolve()
    args.egodex_raw_root = args.egodex_raw_root.expanduser().resolve()
    args.out_root = args.out_root.expanduser().resolve()
    if not args.ckpt_path.is_file():
        raise FileNotFoundError(args.ckpt_path)

    run_dir_name = args.run_name or infer_ckpt_dir_name(args.ckpt_path)
    for raw_case in args.case:
        dataset, split, seq = parse_case(raw_case)
        materialize_one(args, dataset, split, seq, run_dir_name)


if __name__ == "__main__":
    main()
