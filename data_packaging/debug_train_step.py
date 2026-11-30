from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from hydra.utils import instantiate

from script.train_minimal import (
    build_cfg,
    build_hand_dataset,
    collate_single_sequence,
    resolve_force_no_text,
    resolve_text_stripped_prob,
    resolve_train_sources,
)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug one GENHAND training sample.")
    parser.add_argument("--exp", type=str, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backward", action="store_true")
    return parser.parse_args()


def move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    cfg = build_cfg(
        argparse.Namespace(
            exp=args.exp,
            load_llm=False,
            lr=None,
            batch_size=1,
            num_workers=0,
            max_epochs=1,
            precision="32",
            devices=1,
        )
    )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false.")
    else:
        device = torch.device(args.device)

    if args.data_dir is None:
        source = resolve_train_sources(cfg)[0]
        dataset_name = source.name
        data_dir = source.data_dir
        max_frames = source.max_frames
        force_no_text = source.force_no_text
        text_stripped_prob = (
            source.text_stripped_prob
            if source.text_stripped_prob is not None
            else resolve_text_stripped_prob(cfg, dataset_name, data_dir)
        )
    else:
        dataset_name, data_dir = args.dataset_name, args.data_dir
        max_frames = cfg.data.get("train_max_frames")
        force_no_text = resolve_force_no_text(cfg)
        text_stripped_prob = resolve_text_stripped_prob(cfg, dataset_name, data_dir)
    dataset = build_hand_dataset(
        data_dir=data_dir,
        dataset_name=dataset_name,
        cfg=cfg,
        max_frames=max_frames,
        text_stripped_prob=text_stripped_prob,
        force_no_text=force_no_text,
    )
    if args.sample_index < 0 or args.sample_index >= len(dataset):
        raise IndexError(f"--sample-index {args.sample_index} is outside dataset length {len(dataset)}")

    print(f"[debug] source dataset_name={dataset_name} data_dir={data_dir}")
    print(f"[debug] sample_index={args.sample_index} dataset_len={len(dataset)}")
    sample = dataset[args.sample_index]
    batch = collate_single_sequence([sample])

    model = instantiate(
        cfg.model,
        optimizer=cfg.optimizer,
        scheduler=cfg.scheduler,
        _recursive_=False,
    )
    model.train()
    model.to(device)
    batch = move_to_device(batch, device)

    outputs = model.training_step(batch, batch_idx=0)

    if args.backward:
        outputs["loss"].backward()

    loss = outputs.get("loss")
    if torch.is_tensor(loss):
        print(f"[debug] total_loss={float(loss.detach().cpu()):.6f}")


if __name__ == "__main__":
    main()
