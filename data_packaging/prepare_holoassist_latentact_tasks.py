"""Align available GenHand HoloAssist actions to LatentAct tasks memberships.

Keeps GenHand sequences/windows, NOT LatentAct contact-window sampling.
The first materialization reads the released contact pickles (~11 GB) once.
Subsequent launches verify the immutable view without reopening those pickles.
"""

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import pickle
import shutil

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[1])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from script.prepare_holoassist_no_latentact_test import (
    DEFAULT_ANNOTATION, DEFAULT_CONTACT_ROOT, DEFAULT_SETTINGS, DEFAULT_SOURCE_VIEW,
    DEFAULT_YOLO_ROOT, DEFAULT_GTAUG_ROOT, PACKAGE_ROOT, ROOT,
    identity_key, identity_dict, raw_actions, read_json, read_jsonl,
    sha256, write_json, write_jsonl,
)

DEFAULT_VIEW = PACKAGE_ROOT / "staging/holoassist_latentact_tasks_20260923"
SCHEMA = "genhand-holoassist-latentact-tasks-actions-v1"
SPLITS = ("train", "val", "test")
ORIGINAL_SPLITS = ("train", "val")


def contact_memberships(settings):
    memberships = {}
    for split in SPLITS:
        for value in settings["tasks"][split]:
            index = int(value)
            if index in memberships:
                raise ValueError(f"LatentAct contact {index} occurs in multiple splits")
            memberships[index] = split
    return memberships


def map_contact(contact, actions):
    candidates = [row for row in actions.get(contact["video_name"], ())
                  if row["caption"] == contact["caption"]
                  and row["start"] <= contact["contact_start"]
                  and row["end"] >= contact["contact_end"]]
    if not candidates:
        raise ValueError(f"Cannot map released contact to an action: {contact}")
    row = candidates[0]  # Same stable find_superset convention as existing audit.
    key = identity_key(contact["video_name"], row["start"], row["end"], row["verb"], row["noun"])
    return {**contact, **identity_dict(key)}


def action_key(row):
    return identity_key(row["video_name"], row["action_start_source_frame"],
                        row["action_end_source_frame"], row["verb"], row["noun"])


def action_memberships(contacts):
    result, ids = {}, defaultdict(list)
    for row in contacts:
        key = action_key(row)
        split = row["split"]
        if key in result and result[key] != split:
            raise ValueError(f"One GenHand action spans multiple LatentAct splits: {key}")
        result[key] = split
        ids[key].append(row["latentact_global_id"])
    return result, ids


def load_contacts(args):
    memberships = contact_memberships(read_json(args.settings))
    actions = raw_actions(args.annotation)
    contacts, offset = [], 0
    load_order = read_json(args.contact_root / "load_order.json")["holo"]
    for filename in load_order:
        print(f"[contacts] reading {filename}", flush=True)
        with (args.contact_root / filename).open("rb") as stream:
            payload = pickle.load(stream)
        count = len(payload["names"])
        if any(len(payload[key]) != count for key in ("ranges", "tasks")):
            raise ValueError(f"Contact metadata lengths disagree in {filename}")
        for local in range(count):
            index = offset + local
            contact = {
                "latentact_global_id": index, "split": memberships[index],
                "video_name": str(payload["names"][local]),
                "caption": " ".join(str(payload["tasks"][local]).split()),
                "contact_start": int(payload["ranges"][local][0]),
                "contact_end": int(payload["ranges"][local][1]),
            }
            contacts.append(map_contact(contact, actions))
        offset += count
        del payload
    if set(memberships) != set(range(offset)):
        raise ValueError("tasks memberships do not partition the released contact load order")
    return contacts


def select_packages(records, membership, contact_ids, original_split, package_dir, allowed=None):
    selected, excluded = [], []
    for record in records:
        filename = f"seq_{int(record['seq_idx'])}.h5"
        # Keep the baseline's cleaned train packages. For the original val
        # pool use the canonical scene-filtered packages with <=120 frames.
        if allowed is not None and filename not in allowed:
            continue
        if not 0 < int(record["length"]) <= 120:
            continue
        fps = float(record["source_fps"])
        key = identity_key(record["video_name"], int(float(record["fine_start_seconds"]) * fps),
                           int(float(record["fine_end_seconds"]) * fps), record["verb"], record["noun"])
        row = {**identity_dict(key), "original_split": original_split,
               "rel_file": filename, "length": int(record["length"]),
               "join_key": record["join_key"], "caption": record["caption"],
               "source_h5": str(package_dir / filename)}
        if key not in membership:
            excluded.append({**row, "reason": "not_in_released_tasks_actions"})
            continue
        selected.append({**row, "split": membership[key], "latentact_global_ids": contact_ids[key]})
    return selected, excluded


def verify_view(view):
    manifest = read_json(view / "selection.json")
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unexpected split-view schema")
    for relative, digest in manifest["view_sha256"].items():
        if sha256(view / relative) != digest:
            raise ValueError(f"Immutable split manifest changed: {relative}")
    for path, digest in manifest["inputs_sha256"].items():
        if Path(path).is_file() and sha256(Path(path)) != digest:
            raise ValueError(f"Split provenance changed: {path}; build a new view")
    contacts = read_jsonl(view / "reports/contacts.jsonl")
    membership, _ = action_memberships(contacts)
    split_actions = defaultdict(set)
    counts = {}
    for split in SPLITS:
        for original in ORIGINAL_SPLITS:
            rows = read_jsonl(view / f"manifests/{split}_from_{original}.jsonl")
            counts[f"{split}_from_{original}"] = len(rows)
            for row in rows:
                key = action_key(row)
                if row["split"] != split or membership[key] != split:
                    raise ValueError(f"Wrong tasks membership: {row}")
                path = view / split / "holoassist" / original / row["rel_file"]
                if not path.is_file() or path.resolve() != Path(row["source_h5"]).resolve():
                    raise ValueError(f"Missing or changed package link: {path}")
                split_actions[split].add(key)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if split_actions[a] & split_actions[b]:
            raise ValueError(f"Action leakage between {a} and {b}")
    if counts != manifest["package_counts"]:
        raise ValueError("Split manifest counts changed")
    print(f"[tasks-view] {counts}; action overlap=0", flush=True)
    return manifest


def materialize(args):
    if args.output_view.exists():
        return verify_view(args.output_view)
    contacts = load_contacts(args)
    membership, contact_ids = action_memberships(contacts)
    selected, excluded = [], []
    allowed = {Path(row["rel_file"]).name for row in read_jsonl(args.source_view / "manifests/train.jsonl")}
    for original in ORIGINAL_SPLITS:
        records = read_json(args.canonical_root / f"{original}.json")["records"]
        rows, rejected = select_packages(
            records, membership, contact_ids, original,
            args.package_root / "holoassist" / original,
            allowed if original == "train" else None,
        )
        selected.extend(rows)
        excluded.extend(rejected)
    counts = Counter(f"{r['split']}_from_{r['original_split']}" for r in selected)
    # Explicit checks before any DDP worker starts loading data.
    for split in ("train", "val"):
        for original in ORIGINAL_SPLITS:
            if not counts[f"{split}_from_{original}"]:
                raise ValueError(f"No available packages for {split}_from_{original}; inspect mapping before training")
    for row in selected:
        paths = [Path(row["source_h5"])]
        if row["split"] in ("train", "val"):
            paths.extend(root / "holoassist" / row["original_split"] / f"{row['join_key']}.h5"
                         for root in (args.yolo_root, args.gtaug_root))
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Required package/visual sidecar missing: {path}")
    temp = args.output_view.with_name(f".{args.output_view.name}.tmp-{os.getpid()}")
    temp.mkdir(parents=True, exist_ok=False)
    try:
        package_counts = {}
        for split in SPLITS:
            for original in ORIGINAL_SPLITS:
                rows = [r for r in selected if r["split"] == split and r["original_split"] == original]
                directory = temp / split / "holoassist" / original
                directory.mkdir(parents=True)
                for row in rows:
                    (directory / row["rel_file"]).symlink_to(Path(row["source_h5"]).resolve())
                write_jsonl(temp / f"manifests/{split}_from_{original}.jsonl", rows)
                package_counts[f"{split}_from_{original}"] = len(rows)
        write_jsonl(temp / "reports/contacts.jsonl", contacts)
        write_jsonl(temp / "reports/excluded_packages.jsonl", excluded)
        covered = {action_key(r) for r in selected}
        missing = [r for r in contacts if action_key(r) not in covered]
        write_jsonl(temp / "reports/unavailable_contacts.jsonl", missing)
        inputs = [args.settings, args.annotation, args.contact_root / "load_order.json",
                  args.source_view / "manifests/train.jsonl"]
        inputs.extend(args.canonical_root / f"{s}.json" for s in ORIGINAL_SPLITS)
        frozen_files = ["reports/contacts.jsonl"] + [
            f"manifests/{split}_from_{original}.jsonl"
            for split in SPLITS for original in ORIGINAL_SPLITS
        ]
        write_json(temp / "selection.json", {
            "schema": SCHEMA, "policy": "LatentAct tasks action membership; GenHand <=120-frame packages/windows",
            "package_counts": package_counts, "contact_counts": dict(Counter(r["split"] for r in contacts)),
            "unavailable_contact_counts": dict(Counter(r["split"] for r in missing)),
            "inputs_sha256": {str(p.resolve()): sha256(p) for p in inputs},
            "view_sha256": {relative: sha256(temp / relative) for relative in frozen_files},
            "contact_files": [{"name": p.name, "bytes": p.stat().st_size}
                              for p in (args.contact_root / name for name in read_json(args.contact_root / "load_order.json")["holo"])],
        })
        temp.rename(args.output_view)
    except BaseException:
        shutil.rmtree(temp)
        raise
    return verify_view(args.output_view)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("output-view", DEFAULT_VIEW), ("settings", DEFAULT_SETTINGS),
                          ("annotation", DEFAULT_ANNOTATION), ("contact-root", DEFAULT_CONTACT_ROOT),
                          ("source-view", DEFAULT_SOURCE_VIEW), ("canonical-root", ROOT / ".cache/holoassist/manifests"),
                          ("package-root", PACKAGE_ROOT / "mano_hand_transl_v6"),
                          ("yolo-root", DEFAULT_YOLO_ROOT), ("gtaug-root", DEFAULT_GTAUG_ROOT)):
        parser.add_argument(f"--{name}", type=Path, default=default)
    parser.add_argument("--materialize", action="store_true")
    args = parser.parse_args()
    if args.materialize:
        materialize(args)
    else:
        verify_view(args.output_view)


if __name__ == "__main__":
    main()
