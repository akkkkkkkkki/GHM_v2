"""CPU-only full sampling-index preflight plus real getitem/collate smoke.

Never starts training, loads a model, edits delivered caches or changes sources.
All candidate windows are checked against the delivered index; only selected
samples are read as full RGB/depth arrays. This is not another full-array audit.
"""
import argparse
from functools import partial
import gc
import json
import os
from pathlib import Path
import time

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader, Subset

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[1])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from dataset.batching import collate_padded_sequences
from script.config_utils import maybe_merge_experiment_config, maybe_merge_local_config
from script.train_minimal import build_hand_dataset, resolve_train_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", action="append")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    exps = args.exp or ["0906_xperience_no_show3d_sliding10_frame_scene", "0906_no_xp_sliding10_frame_scene"]
    root = Path(__file__).resolve().parents[1]
    shared_indices = root.parent / "gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices"
    os.environ.setdefault("GENHAND_DATASET_INDEX_CACHE_DIR", str(
        shared_indices if shared_indices.is_dir() else root / ".cache/dataset_indices"
    ))
    torch.set_num_threads(1)
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "conf")):
        base = maybe_merge_local_config(compose(config_name="config"))
    report = {"status": "RUNNING", "scope": "all candidate window indices, sampled full getitem/collate; no model/training", "sources": {}}
    start_time = time.monotonic()
    for exp in exps:
        cfg = maybe_merge_experiment_config(base, exp)
        short = int(cfg.model.pipeline.scene_encoder.resize_short_side)
        collate = partial(collate_padded_sequences, scene_resize_short_side=short,
                          scene_patch_size=14, keep_original_image_keys=False,
                          keep_original_xyzmap=False)
        for source in resolve_train_sources(cfg):
            if source.name in report["sources"]:
                continue
            print(f"[preflight] building {source.name}", flush=True)
            dataset = build_hand_dataset(
                data_dir=source.data_dir, dataset_name=source.name, cfg=cfg,
                max_frames=source.max_frames, min_frames=source.min_frames,
                sequence_length_manifest=source.sequence_length_manifest,
                text_stripped_prob=source.text_stripped_prob,
                force_no_text=source.force_no_text,
                mask_scene_for_nonzero_window_start=source.mask_scene_for_nonzero_window_start,
                drop_last_materialized_window=source.drop_last_materialized_window,
                epoch_sample_rate=source.epoch_sample_rate, sliding_window=source.sliding_window,
                external_imgseq_root=source.external_imgseq_root,
                external_imgseq_mode=source.external_imgseq_mode,
                external_imgseq_required=source.external_imgseq_required,
                external_scene_root=source.external_scene_root,
                external_scene_required=source.external_scene_required,
                visual_condition=source.visual_condition,
            )
            indices = {0, len(dataset) - 1}
            for i, window in enumerate(dataset.windows):
                if window.start > 0:
                    indices.add(i)
                    break
            # Also exercise a recon package with a nonzero original offset.
            store = dataset.frame_scene_store
            if store:
                for i, window in enumerate(dataset.windows):
                    if store.bound[window.file_index][1] > 0:
                        indices.add(i)
                        break
            item = {"samples": [], "filter": store.filter_summary if store else {"kept": len(dataset), "route": "existing_static"}}
            for i in sorted(indices):
                sample = dataset[i]
                assert sample["first_img"].dtype == torch.uint8
                assert sample["xyzmap"].dtype == torch.float32
                assert sample["first_img"].shape == sample["xyzmap"].shape
                assert torch.isfinite(sample["xyzmap"]).all()
                assert sample["condition_mask"]["has_scene_mask"].all()
                batch = collate([sample])
                assert batch["scene_xyzmap"].shape[-1] == 3
                assert "xyzmap" not in batch
                meta = sample.get("meta", {})
                item["samples"].append({"index": i, "source_file": sample["source_file"],
                                        "length": sample["length"], "local_start": dataset.windows[i].start,
                                        "scene_start": meta.get("scene_source_start"),
                                        "scene_raw_frame_id": meta.get("scene_raw_frame_id"),
                                        "xyz_shape": list(sample["xyzmap"].shape),
                                        "batched_xyz_shape": list(batch["scene_xyzmap"].shape)})
                del sample, batch
            if store:
                store.close()
            if args.workers:
                loader = DataLoader(Subset(dataset, sorted(indices)), batch_size=2,
                                    num_workers=args.workers, collate_fn=collate,
                                    prefetch_factor=1)
                for batch in loader:
                    assert torch.isfinite(batch["scene_xyzmap"]).all()
                del loader, batch
            item["worker_smoke"] = args.workers
            report["sources"][source.name] = item
            print(f"[preflight] PASS {source.name}: {item['filter']}", flush=True)
            del dataset, store
            gc.collect()
    report.update(status="PASS", elapsed_seconds=time.monotonic() - start_time)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "sources": len(report["sources"]),
                      "elapsed_seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
