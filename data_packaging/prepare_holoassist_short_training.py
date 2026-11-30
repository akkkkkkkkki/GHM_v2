#!/usr/bin/env python3
"""Prepare and check an immutable view of existing clean HoloAssist clips <120f."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import inspect
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.filter_holoassist_motion_outliers import verify_inventory, write_json

PACKAGE_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand")
SOURCE = PACKAGE_ROOT / "mano_hand_transl_v6/holoassist/train"
DEFAULT_VIEW = PACKAGE_ROOT / "staging/holoassist_lt120_clean_20260908"
BASE_EXP = "0907_xperience_no_show3d_sliding10_frame_scene_abs_go"
EXP = "0908_xperience_holoassist_lt120_frame_scene_abs_go"
SOURCE_NAME = "text120_ego_holoassist"


def select_rows(rows, excluded):
    return [r for r in rows if 0 < int(r["length"]) < 120
            and f"seq_{int(r['seq_idx'])}.h5" not in excluded]


def prepare(view: Path, materialize: bool):
    audit = ROOT / "tmp/holoassist_motion_audit_20260813.sequences.tsv"
    with audit.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    verify_inventory(rows, SOURCE, audit)
    print(f"[holoassist-view] verified source inventory: {len(rows)}", flush=True)
    exclusion_path = SOURCE / ".excluded_packages.json"
    exclusion = json.loads(exclusion_path.read_text())
    if exclusion.get("schema") != "genhand-package-exclusions-v1":
        raise ValueError("A valid authoritative motion exclusion list is required")
    selected = select_rows(rows, set(exclusion["files"]))
    names = {f"seq_{r['seq_idx']}.h5" for r in selected}
    if not names:
        raise ValueError("No eligible HoloAssist clips")
    for side in ("hamer_yolo_h5", "hamer_gtaug_h5"):
        available = {p.name for p in (PACKAGE_ROOT / side / "holoassist/train").glob("*.h5")}
        required = {f"holoassist_train_{r['seq_idx']}.h5" for r in selected}
        if required - available:
            raise ValueError(f"Missing {side} features: {sorted(required - available)[:5]}")
    print(f"[holoassist-view] selected {len(selected)} clips; both visual sidecars present", flush=True)
    if materialize and not view.exists():
        # Atomic directory publication makes an interrupted preparation invisible
        # to training; source HDF5 and sidecar files are only referenced.
        temporary = view.with_name(f".{view.name}.tmp-{os.getpid()}")
        data = temporary / "holoassist/train"
        data.mkdir(parents=True)
        (temporary / "manifests").mkdir()
        for index, name in enumerate(sorted(names), 1):
            (data / name).symlink_to(SOURCE / name)
            if index % 5000 == 0:
                print(f"[holoassist-view] linked {index}/{len(names)}", flush=True)
        (data / ".excluded_packages.json").symlink_to(exclusion_path)
        with (temporary / "manifests/train.jsonl").open("w") as stream:
            for r in selected:
                stream.write(json.dumps({
                    "rel_file": f"seq_{r['seq_idx']}.h5", "length": int(r["length"]),
                    "source_path": r["path"], "caption": r["caption"],
                }) + "\n")
        write_json(temporary / "selection.json", {
            "schema": "holoassist-existing-short-view-v1", "source": str(SOURCE),
            "length_rule": "0 < original_length < 120", "selected_count": len(selected),
            "exclusion_manifest": str(exclusion_path), "audit": str(audit),
        })
        temporary.rename(view)
    if not view.is_dir():
        raise FileNotFoundError(f"Missing short view: {view}; use --materialize")
    data = view / "holoassist/train"
    actual = {p.name for p in data.glob("*.h5")}
    if actual != names:
        raise ValueError("Existing view differs from current audited selection; create a new view")
    for name in names:
        link = data / name
        if not link.is_symlink() or os.readlink(link) != str(SOURCE / name):
            raise ValueError(f"Wrong source link: {link}")
    if (data / ".excluded_packages.json").resolve() != exclusion_path.resolve():
        raise ValueError("View must follow the authoritative motion exclusion manifest")
    print(f"[holoassist-view] clips={len(selected)} length={min(int(r['length']) for r in selected)}..{max(int(r['length']) for r in selected)} scene=existing_first_frame_da3", flush=True)
    return selected


def check_loader(view: Path, rows):
    import h5py
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from dataset.batching import collate_by_length
    from script.config_utils import maybe_merge_experiment_config, maybe_merge_local_config
    from script.train_minimal import build_hand_dataset, resolve_train_sources

    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "conf")):
        root = maybe_merge_local_config(compose(config_name="config"))
    cfg = maybe_merge_experiment_config(root, EXP)
    base = maybe_merge_experiment_config(root, BASE_EXP)
    actual, expected = (OmegaConf.to_container(x, resolve=True) for x in (cfg, base))
    extra = actual["data"]["train_sources"][-1]
    assert extra["name"] == SOURCE_NAME
    assert Path(extra["data_dir"]).resolve() == view / "holoassist/train"
    assert Path(extra["sequence_length_manifest"]).resolve() == view / "manifests/train.jsonl"
    assert extra["text_stripped_prob"] == 0.5 and not extra["force_no_text"]
    assert extra["epoch_sample_rate"] == 1.0 and extra["max_frames"] == 120
    assert [(c["name"], c["probability"], c["required"]) for c in extra["visual_condition"]["choices"]] == [("yolo", 0.5, True), ("gt_aug", 0.5, True)]
    expected["data"]["train_sources"].append(extra)
    expected["data"]["sliding_scene"]["sources"][SOURCE_NAME] = {"backend": "existing_static"}
    assert actual == expected, "Only the HoloAssist source and its scene route may differ"
    assert cfg.model.pipeline.endecoder.encode_type == "cam0_abs_go_abs_transl"
    sources = resolve_train_sources(cfg)
    assert len(sources) == 16 and any(s.name == "text120_ego_xperience" for s in sources)
    source = sources[-1]
    fields = asdict(source)
    kwargs = {k: v for k, v in fields.items() if k in inspect.signature(build_hand_dataset).parameters}
    dataset = build_hand_dataset(dataset_name=source.name, cfg=cfg, **kwargs)
    lengths = {f"seq_{r['seq_idx']}.h5": int(r["length"]) for r in rows}
    assert {p.name for p in dataset.files} == set(lengths)
    assert len(dataset) == len(rows)
    assert all(w.start == 0 and w.end == lengths[dataset.files[w.file_index].name] and w.end < 120
               for w in dataset.windows)
    assert dataset.frame_scene_store is None  # Packaged source-first scene.
    indices = sorted({0, len(dataset) // 2, len(dataset) - 1,
                      min(range(len(dataset)), key=lambda i: dataset.source_lengths[i]),
                      max(range(len(dataset)), key=lambda i: dataset.source_lengths[i])})
    sampled = []
    collate_samples = []
    for i in indices:
        path = dataset.files[i]
        with h5py.File(path, "r") as handle:
            assert bool(handle.attrs["complete"])
            assert handle["text_embeds"].shape == (1, 77, 1024)
            assert handle["depth_alignment_info"].attrs["schema_version"] == "holoassist_da3_joint_scale_v1"
            np.testing.assert_allclose(handle["T_w2c"][0], np.eye(4), atol=1e-4)
            scene = handle["xyzmap"][:]
            image = handle["first_img"][:]
            k_depth, k_rgb = handle["K_depth"][:], handle["K_fullimg"][:]
            scaled = k_rgb.copy()
            scaled[0] *= scene.shape[1] / image.shape[1]
            scaled[1] *= scene.shape[0] / image.shape[0]
            np.testing.assert_allclose(k_depth, scaled, atol=1e-4)
            yy, xx = np.indices(scene.shape[:2])
            valid = scene[..., 2] > 0
            np.testing.assert_allclose((scene[..., 0] * k_depth[0, 0] + scene[..., 2] * k_depth[0, 2])[valid], (xx * scene[..., 2])[valid], rtol=1e-4, atol=1e-3)
            np.testing.assert_allclose((scene[..., 1] * k_depth[1, 1] + scene[..., 2] * k_depth[1, 2])[valid], (yy * scene[..., 2])[valid], rtol=1e-4, atol=1e-3)
        for choice in dataset.base_dataset.visual_condition_choices:
            with patch.object(dataset.base_dataset, "_select_visual_condition_choice", return_value=choice):
                sample = dataset[i]
            length = lengths[path.name]
            assert sample["length"] == length and sample["meta"]["window_start"] == 0
            assert sample["f_imgseq"].shape == (length, 2, 1024)
            assert torch.isfinite(sample["f_imgseq"]).all()
            assert sample["condition_mask"]["has_scene_mask"].all()
            np.testing.assert_array_equal(sample["first_img"].numpy(), image)
            np.testing.assert_array_equal(sample["xyzmap"].numpy(), scene)
            collate_samples.append(sample)
            sampled.append({"file": path.name, "length": length, "visual": choice.name,
                            "scene_frame": 0, "scene_finite": bool(np.isfinite(scene).all())})
    batch = collate_by_length(
        collate_samples,
        scene_resize_short_side=int(cfg.model.pipeline.scene_encoder.resize_short_side),
        scene_patch_size=int(cfg.model.pipeline.scene_encoder.patch_size),
    )
    assert batch["length"].numel() == len(collate_samples)
    assert torch.isfinite(batch["f_imgseq"]).all()
    result = {"experiment": EXP, "base_experiment": BASE_EXP,
              "encode_type": str(cfg.model.pipeline.endecoder.encode_type),
              "train_sources": len(sources), "xperience_enabled": True,
              "holoassist_sequences": len(dataset), "all_windows_start_at_zero": True,
              "original_length_range": [min(lengths.values()), max(lengths.values())],
              "base_config_preserved": True, "samples": sampled,
              "collated_sample_count": len(collate_samples), "collated_keys": sorted(batch),
              "training_started": False}
    write_json(view / "preflight.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--check-loader", action="store_true")
    parser.add_argument("--view", type=Path, default=Path(os.environ.get("HOLOASSIST_SHORT_ROOT", str(DEFAULT_VIEW))))
    args = parser.parse_args()
    view = args.view.expanduser().resolve()
    os.environ["HOLOASSIST_SHORT_ROOT"] = str(view)
    rows = prepare(view, args.materialize)
    if args.check_loader:
        check_loader(view, rows)


if __name__ == "__main__":
    main()
