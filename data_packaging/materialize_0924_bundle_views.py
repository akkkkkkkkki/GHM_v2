"""Materialize symlink views for the split-independent 0924 data bundle.

The bundle owns immutable H5 pools and JSON split membership. This script
restores the native filenames and train/test directory names expected by the
existing HandDataset loader, without copying H5 contents.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path


SIDE_GROUPS = {
    "hot3d_refit_filled": ("hot3d_filled_yolo", "hot3d_filled_gt_aug"),
    "hot3d_aria_raw_refit": ("hot3d_raw_yolo", "hot3d_raw_gt_aug", "hot3d_raw_da3"),
    "arctic_text": ("arctic_yolo", "arctic_gt_aug"),
    "arctic_recon": ("arctic_yolo", "arctic_gt_aug"),
    "hoi4d_text": ("hoi4d_yolo", "hoi4d_gt_aug"),
    "hoi4d_recon": ("hoi4d_yolo", "hoi4d_gt_aug"),
    "oakink2clip_text": ("oakink2clip_yolo", "oakink2clip_gt_aug"),
    "oakink2clip_recon": ("oakink2clip_yolo", "oakink2clip_gt_aug"),
    "oakink2clip_recon_validall": ("oakink2clip_yolo", "oakink2clip_gt_aug"),
    "taco_text": ("taco_yolo", "taco_gt_aug"),
    "taco_recon": ("taco_yolo", "taco_gt_aug"),
    "egodex_text": ("egodex_yolo", "egodex_gt_aug"),
    "egodex_recon": ("egodex_yolo", "egodex_gt_aug"),
    "xperience_main": ("xperience_yolo", "xperience_native_depth"),
    "holoassist_v6": ("holoassist_yolo", "holoassist_gt_aug"),
}
ALIAS = {
    "hot3d_filled": "hot3d", "hot3d_raw": "hot3d",
    "arctic": "arctic", "hoi4d": "hoi4d",
    "oakink2clip": "oakink2clip", "taco": "taco",
    "egodex": "egodex", "xperience": "xperience",
    "holoassist": "holoassist",
}
VAL_CHOICES = {
    "val_recon120_ego_hot3d_hamer_v4_test": {"hot3d_filled_yolo"},
    "val_recon120_ego_hot3d_aria_v3_raw_test": {
        "hot3d_raw_yolo", "hot3d_raw_da3"
    },
}


def rows(path):
    with path.open() as stream:
        for raw in stream:
            if raw.strip():
                yield json.loads(raw)


def main_plan(bundle, split):
    source_items = []
    wanted = set()
    for section, package_split in (("train_sources", "train"), ("val_sources", "test")):
        for source_name, asset_ids in split[section].items():
            if not asset_ids:
                raise ValueError(f"Empty source: {source_name}")
            source_items.append((source_name, package_split, asset_ids))
            wanted.update(asset_ids)
    assets = {r["id"]: r for r in rows(bundle / "metadata/main_h5.jsonl") if r["id"] in wanted}
    missing = wanted - assets.keys()
    if missing:
        raise ValueError(f"Split references {len(missing)} missing main assets; first={sorted(missing)[0]}")
    plan = []
    active_groups = defaultdict(set)
    raw_ids = defaultdict(set)
    holo_names = defaultdict(set)
    for source_name, package_split, asset_ids in source_items:
        seen_names = set()
        for asset_id in asset_ids:
            asset = assets[asset_id]
            group = asset["group"]
            native_name = asset["native_filename"]
            if native_name in seen_names:
                raise ValueError(f"Native filename collision in {source_name}: {native_name}")
            seen_names.add(native_name)
            plan.append((bundle / asset["path"],
                         Path("main") / source_name / package_split / native_name))
            if group == "hot3d_aria_raw_refit":
                raw_ids[package_split].add(str(int(Path(native_name).stem.removeprefix("seq_"))))
            if group == "holoassist_v6":
                stem = Path(native_name).stem
                holo_names[package_split].add(
                    f"holoassist_{asset['source_origin']}_{stem.removeprefix('seq_')}.h5"
                )
            for side_group in SIDE_GROUPS.get(group, ()):
                if package_split == "test" and side_group not in VAL_CHOICES.get(source_name, set()):
                    continue
                active_groups[side_group].add(package_split)
    return plan, active_groups, raw_ids, holo_names


def sidecar_plan(bundle, active_groups, raw_ids, holo_names):
    plan = []
    counts = Counter()
    for asset in rows(bundle / "metadata/sidecars.jsonl"):
        group = asset["group"]
        if group not in active_groups:
            continue
        alias = next((value for prefix, value in ALIAS.items() if group.startswith(prefix)), None)
        if alias is None:
            raise ValueError(f"Unknown sidecar alias: {group}")
        native_name = asset["native_filename"]
        for package_split in active_groups[group]:
            origin = asset["source_origin"]
            if origin == "all":
                if Path(native_name).stem not in raw_ids[package_split]:
                    continue
            elif origin != package_split:
                continue
            if group.startswith("holoassist_") and native_name not in holo_names[package_split]:
                continue
            if group.startswith("taco_") and native_name == "7046.h5":
                continue
            relative = Path("sidecars") / group / alias / package_split / native_name
            plan.append((bundle / asset["path"], relative))
            counts[(group, package_split)] += 1
    for group, splits in active_groups.items():
        for package_split in splits:
            if counts[(group, package_split)] == 0:
                raise ValueError(f"No sidecars for {group}/{package_split}")
            if group.startswith("hot3d_raw_") and counts[(group, package_split)] != len(raw_ids[package_split]):
                raise ValueError(f"HOT3D raw sidecar count mismatch: {group}/{package_split}")
            if group.startswith("holoassist_") and counts[(group, package_split)] != len(holo_names[package_split]):
                raise ValueError(f"HoloAssist sidecar count mismatch: {group}/{package_split}")
    return plan, counts


def link_one(source, destination):
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    relative_target = os.path.relpath(source, destination.parent)
    if destination.is_symlink():
        if destination.resolve() == source.resolve():
            return False
        raise ValueError(f"Wrong existing symlink: {destination}")
    if destination.exists():
        raise ValueError(f"Existing non-symlink blocks view: {destination}")
    destination.symlink_to(relative_target)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--view-root", type=Path)
    parser.add_argument("--materialize", action="store_true")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    view_root = (args.view_root or bundle / "views/0924").resolve()
    split_path = bundle / "splits/0924_motion_prope_no_latentact_bs256.json"
    split_bytes = split_path.read_bytes()
    split_sha256 = hashlib.sha256(split_bytes).hexdigest()
    split = json.loads(split_bytes)
    main_links, active_groups, raw_ids, holo_names = main_plan(bundle, split)
    side_links, side_counts = sidecar_plan(bundle, active_groups, raw_ids, holo_names)
    all_links = main_links + side_links
    names = [relative for _, relative in all_links]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate destination path in view plan")
    print(f"view_root={view_root}; main links={len(main_links)}; sidecar links={len(side_links)}")
    print("sidecar counts:", dict(sorted((f"{g}/{s}", n) for (g, s), n in side_counts.items())))
    if not args.materialize:
        print("Plan only; no symlinks written")
        return
    marker = view_root / "manifest.json"
    if marker.is_file():
        prior = json.loads(marker.read_text())
        if prior.get("split_sha256") != split_sha256:
            raise ValueError(
                f"Existing view uses another split: {view_root}. "
                "Choose a fresh --view-root for a new split."
            )
    elif view_root.exists() and any(view_root.iterdir()):
        raise ValueError(f"Nonempty view has no manifest: {view_root}")
    view_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "genhand-0924-bundle-view-v1",
        "split_sha256": split_sha256,
        "main_links": len(main_links),
        "sidecar_links": len(side_links),
    }
    def write_marker(status):
        temp = marker.with_name(marker.name + ".tmp")
        temp.write_text(json.dumps({**manifest, "status": status}, indent=2) + "\n")
        os.replace(temp, marker)
    write_marker("in_progress")
    created = 0
    for i, (source, relative) in enumerate(all_links, 1):
        created += link_one(source, view_root / relative)
        if i % 20000 == 0:
            print(f"checked {i}/{len(all_links)} links; created {created}", flush=True)
    write_marker("complete")
    print(f"View complete: {len(all_links)} links checked, {created} created")


if __name__ == "__main__":
    main()
