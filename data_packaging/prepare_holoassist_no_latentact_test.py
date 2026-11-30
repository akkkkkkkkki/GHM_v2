#!/usr/bin/env python3
"""Build an immutable HoloAssist view with LatentAct tasks/test actions removed.

The source packages and visual sidecars are never modified or copied.  Action
identity is ``video_name + raw source-frame start/end + verb/noun``; GenHand
``seq_idx`` and LatentAct global ids are retained only as provenance.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
from typing import Any, Iterable
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PACKAGE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand"
)
DEFAULT_SOURCE_VIEW = (
    PACKAGE_ROOT / "staging/holoassist_lt120_clean_20260908"
)
DEFAULT_OUTPUT_VIEW = (
    PACKAGE_ROOT
    / "staging/holoassist_lt120_clean_no_latentact_tasks_test_20260915"
)
DEFAULT_CANONICAL_MANIFEST = ROOT / ".cache/holoassist/manifests/train.json"
DEFAULT_LATENTACT_METADATA_ROOT = (
    PACKAGE_ROOT / "source_metadata/latentact"
)
DEFAULT_SETTINGS = DEFAULT_LATENTACT_METADATA_ROOT / "settings.json"
DEFAULT_CONTACT_ROOT = DEFAULT_LATENTACT_METADATA_ROOT / "holo_contact_dir"
DEFAULT_ANNOTATION = Path(
    os.environ.get(
        "HOLOASSIST_ANNOTATION",
        str(
            PACKAGE_ROOT
            / "source_metadata/holoassist/"
            "data-annotation-trainval-v1_1.json"
        ),
    )
)
DEFAULT_YOLO_ROOT = PACKAGE_ROOT / "hamer_yolo_h5"
DEFAULT_GTAUG_ROOT = PACKAGE_ROOT / "hamer_gtaug_h5"

SCHEMA = "holoassist-no-latentact-tasks-test-view-v1"
EXPERIMENT = "0915_sliding10_text_sidecar_no_latentact_test"
SOURCE_NAME = "text120_ego_holoassist_no_latentact_tasks_test"
EXPECTED_SOURCE_COUNT = 17744
EXPECTED_REJECT_COUNT = 274
EXPECTED_ACCEPT_COUNT = 17470

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-view", type=Path, default=DEFAULT_SOURCE_VIEW)
    parser.add_argument("--output-view", type=Path, default=DEFAULT_OUTPUT_VIEW)
    parser.add_argument(
        "--canonical-manifest", type=Path, default=DEFAULT_CANONICAL_MANIFEST
    )
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--contact-root", type=Path, default=DEFAULT_CONTACT_ROOT)
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--yolo-root", type=Path, default=DEFAULT_YOLO_ROOT)
    parser.add_argument("--gtaug-root", type=Path, default=DEFAULT_GTAUG_ROOT)
    parser.add_argument(
        "--materialize", action="store_true",
        help="Create the symlink view atomically when it does not exist.",
    )
    parser.add_argument(
        "--check-loader", action="store_true",
        help="Exercise the new experiment through the real HoloAssist loader.",
    )
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_caption(verb: Any, noun: Any) -> str:
    words = [str(value).strip() for value in (verb, noun)]
    return " ".join(value for value in words if value and value != "none")


def identity_key(
    video_name: Any, start: Any, end: Any, verb: Any, noun: Any
) -> tuple[str, int, int, str, str]:
    return (
        str(video_name), int(start), int(end), str(verb).strip(), str(noun).strip()
    )


def identity_dict(key: tuple[str, int, int, str, str]) -> dict[str, Any]:
    return {
        "video_name": key[0], "action_start_source_frame": key[1],
        "action_end_source_frame": key[2], "verb": key[3], "noun": key[4],
    }


def raw_actions(annotation_path: Path) -> dict[str, list[dict[str, Any]]]:
    result: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for record_index, record in enumerate(read_json(annotation_path)):
        video_name = str(record.get("video_name", ""))
        fps = float(
            record.get("videoMetadata", {}).get("video", {}).get("fps", 0.0)
        )
        if fps <= 0:
            continue
        for event_index, event in enumerate(record.get("events", [])):
            attributes = event.get("attributes", {})
            verb = str(attributes.get("Verb", "")).strip()
            noun = str(attributes.get("Noun", "")).strip()
            # The released contacts are authoritative.  They include actions
            # (for example ``withdraw lens``) absent from the verb whitelist in
            # the currently checked-out preprocessing source, so applying that
            # list here would make the release impossible to map.  Fine and
            # Correct reproduce the stable annotation-level eligibility; the
            # released caption then provides the verb/noun identity guard.
            if "Fine" not in str(event.get("label", "")):
                continue
            if "Correct" not in str(attributes.get("Action Correctness", "")):
                continue
            result[video_name].append(
                {
                    "start": int(float(event.get("start", 0.0)) * fps),
                    "end": int(float(event.get("end", 0.0)) * fps),
                    "verb": verb,
                    "noun": noun,
                    "caption": normalized_caption(verb, noun),
                    "source_record_index": record_index,
                    "source_event_index": event_index,
                }
            )
    for actions in result.values():
        actions.sort(
            key=lambda row: (
                row["start"], row["end"], row["source_event_index"]
            )
        )
    return dict(result)


def latentact_test_rows(
    settings_path: Path, contact_root: Path, annotation_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    settings = read_json(settings_path)
    task_settings = settings.get("tasks")
    if not isinstance(task_settings, dict):
        raise ValueError(f"Missing tasks setting in {settings_path}")
    memberships: dict[int, str] = {}
    for split in ("train", "val", "test"):
        values = task_settings.get(split)
        if not isinstance(values, list):
            raise ValueError(f"Missing tasks/{split} in {settings_path}")
        for value in values:
            global_id = int(value)
            if global_id in memberships:
                raise ValueError(f"LatentAct id {global_id} occurs in two splits")
            memberships[global_id] = split
    test_ids = set(int(value) for value in task_settings["test"])

    load_order_path = contact_root / "load_order.json"
    load_order = read_json(load_order_path).get("holo")
    if not isinstance(load_order, list) or not load_order:
        raise ValueError(f"Missing holo load order in {load_order_path}")
    contacts: list[dict[str, Any]] = []
    offsets: dict[str, int] = {}
    offset = 0
    for file_number, filename_value in enumerate(load_order, start=1):
        filename = str(filename_value)
        path = contact_root / filename
        with path.open("rb") as stream:
            payload = pickle.load(stream)
        count = len(payload["names"])
        required = ("names", "ranges", "tasks")
        if any(len(payload[key]) != count for key in required):
            raise ValueError(f"Inconsistent contact metadata lengths in {path}")
        offsets[filename] = offset
        local_test_ids = sorted(
            global_id
            for global_id in test_ids
            if offset <= global_id < offset + count
        )
        for global_id in local_test_ids:
            local_index = global_id - offset
            contact_range = payload["ranges"][local_index]
            task = " ".join(str(payload["tasks"][local_index]).split())
            contacts.append(
                {
                    "latentact_global_id": global_id,
                    "contact_file": filename,
                    "contact_index": local_index,
                    "video_name": str(payload["names"][local_index]),
                    "contact_start": int(contact_range[0]),
                    "contact_end": int(contact_range[1]),
                    "caption": task,
                }
            )
        print(
            f"[latentact-contact] {file_number:02d}/{len(load_order)} "
            f"offset={offset} rows={count} test={len(local_test_ids)}",
            flush=True,
        )
        offset += count
        del payload
    if set(memberships) != set(range(offset)):
        raise ValueError(
            "LatentAct tasks memberships do not partition the contact load order"
        )
    if len(contacts) != len(test_ids):
        raise ValueError(
            f"Loaded {len(contacts)} test contacts, expected {len(test_ids)}"
        )

    actions_by_video = raw_actions(annotation_path)
    mapped: list[dict[str, Any]] = []
    for contact in contacts:
        candidates = [
            action
            for action in actions_by_video.get(contact["video_name"], ())
            if action["caption"] == contact["caption"]
            and action["start"] <= contact["contact_start"]
            and action["end"] >= contact["contact_end"]
        ]
        # LatentAct's find_superset takes the first action after sorting by
        # start frame.  The caption check proves the verb/noun association.
        if not candidates:
            raise ValueError(
                "Cannot map LatentAct contact to raw HoloAssist action: "
                f"{contact}"
            )
        action = candidates[0]
        key = identity_key(
            contact["video_name"], action["start"], action["end"],
            action["verb"], action["noun"],
        )
        mapped.append(
            {
                **contact, **identity_dict(key),
                "source_record_index": action["source_record_index"],
                "source_event_index": action["source_event_index"],
            }
        )
    mapped.sort(key=lambda row: row["latentact_global_id"])
    metadata = {
        "settings_counts": {
            split: len(task_settings[split]) for split in ("train", "val", "test")
        },
        "contact_load_order_offsets": offsets,
        "contact_rows": offset,
        "test_ids": len(test_ids),
        "test_unique_action_identities": len(
            {
                identity_key(
                    row["video_name"], row["action_start_source_frame"],
                    row["action_end_source_frame"], row["verb"], row["noun"],
                )
                for row in mapped
            }
        ),
    }
    return mapped, metadata


def source_rows(
    source_view: Path, canonical_manifest_path: Path
) -> list[dict[str, Any]]:
    source_manifest_path = source_view / "manifests/train.jsonl"
    selected = read_jsonl(source_manifest_path)
    canonical = read_json(canonical_manifest_path)
    records = canonical.get("records")
    if not isinstance(records, list):
        raise ValueError(f"Missing records in {canonical_manifest_path}")
    by_index = {int(row["seq_idx"]): row for row in records}
    rows: list[dict[str, Any]] = []
    for manifest_row in selected:
        rel_file = str(manifest_row["rel_file"])
        path = Path(rel_file)
        try:
            seq_idx = int(path.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Unexpected HoloAssist filename {rel_file}") from exc
        record = by_index.get(seq_idx)
        if record is None:
            raise ValueError(f"No canonical record for HoloAssist seq {seq_idx}")
        start = int(
            float(record["fine_start_seconds"]) * float(record["source_fps"])
        )
        end = int(
            float(record["fine_end_seconds"]) * float(record["source_fps"])
        )
        key = identity_key(
            record["video_name"], start, end, record["verb"], record["noun"]
        )
        source_path = source_view / "holoassist/train" / path.name
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        rows.append(
            {
                "rel_file": path.name,
                "length": int(record["length"]),
                "seq_idx": seq_idx,
                "join_key": str(record["join_key"]),
                "caption": str(record["caption"]),
                "source_h5": str(source_path.resolve()),
                "identity": key,
            }
        )
    if len(rows) != EXPECTED_SOURCE_COUNT:
        raise ValueError(
            f"Source view has {len(rows)} rows, expected {EXPECTED_SOURCE_COUNT}"
        )
    if len({row["rel_file"] for row in rows}) != len(rows):
        raise ValueError("Source view manifest contains duplicate package names")
    return rows


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    test_rows, latentact_metadata = latentact_test_rows(
        args.settings, args.contact_root, args.annotation
    )
    test_ids = {
        identity_key(
            row["video_name"], row["action_start_source_frame"],
            row["action_end_source_frame"], row["verb"], row["noun"],
        )
        for row in test_rows
    }
    rows = source_rows(args.source_view, args.canonical_manifest)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    latentact_by_identity: defaultdict[
        tuple[str, int, int, str, str], list[int]
    ] = defaultdict(list)
    for row in test_rows:
        key = identity_key(
            row["video_name"], row["action_start_source_frame"],
            row["action_end_source_frame"], row["verb"], row["noun"],
        )
        latentact_by_identity[key].append(int(row["latentact_global_id"]))
    for row in rows:
        output = {
            key: value for key, value in row.items() if key != "identity"
        }
        output.update(identity_dict(row["identity"]))
        if row["identity"] in test_ids:
            output["status"] = "rejected"
            output["reason"] = "latentact_tasks_test_action_identity"
            output["latentact_tasks_test_global_ids"] = latentact_by_identity[
                row["identity"]
            ]
            rejected.append(output)
        else:
            output["status"] = "accepted"
            output["reason"] = "not_in_latentact_tasks_test"
            accepted.append(output)
    if (len(rejected), len(accepted)) != (
        EXPECTED_REJECT_COUNT, EXPECTED_ACCEPT_COUNT
    ):
        raise ValueError(
            f"Selection drift: rejected={len(rejected)} accepted={len(accepted)}; "
            f"expected {EXPECTED_REJECT_COUNT}/{EXPECTED_ACCEPT_COUNT}"
        )
    accepted_identities = {
        identity_key(
            row["video_name"], row["action_start_source_frame"],
            row["action_end_source_frame"], row["verb"], row["noun"],
        )
        for row in accepted
    }
    if accepted_identities & test_ids:
        raise AssertionError("Accepted HoloAssist actions overlap LatentAct tasks/test")
    return {
        "accepted": accepted,
        "rejected": rejected,
        "test_rows": test_rows,
        "latentact_metadata": latentact_metadata,
    }


def verify_sidecars(
    rows: list[dict[str, Any]], yolo_root: Path, gtaug_root: Path
) -> None:
    missing: list[str] = []
    for row in rows:
        filename = f"{row['join_key']}.h5"
        for label, root in (("yolo", yolo_root), ("gt_aug", gtaug_root)):
            path = root / "holoassist/train" / filename
            if not path.is_file():
                missing.append(f"{label}:{path}")
                if len(missing) >= 20:
                    break
        if len(missing) >= 20:
            break
    if missing:
        raise FileNotFoundError(
            "Accepted packages are missing required visual sidecars:\n"
            + "\n".join(missing)
        )
    print(
        f"[sidecars] yolo+gt_aug present for {len(rows)} accepted packages",
        flush=True,
    )


def publish_view(args: argparse.Namespace, plan: dict[str, Any]) -> None:
    view = args.output_view
    if view.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing view {view}; verify it instead"
        )
    verify_sidecars(plan["accepted"], args.yolo_root, args.gtaug_root)
    view.parent.mkdir(parents=True, exist_ok=True)
    temporary = view.with_name(f".{view.name}.tmp-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(temporary)
    try:
        data_dir = temporary / "holoassist/train"
        data_dir.mkdir(parents=True)
        for index, row in enumerate(plan["accepted"], start=1):
            (data_dir / row["rel_file"]).symlink_to(row["source_h5"])
            if index % 5000 == 0:
                print(
                    f"[view] linked {index}/{len(plan['accepted'])}", flush=True
                )
        write_jsonl(
            temporary / "manifests/train.jsonl",
            (
                {
                    "rel_file": row["rel_file"], "length": row["length"],
                    "source_path": row["source_h5"], "caption": row["caption"],
                }
                for row in plan["accepted"]
            ),
        )
        write_jsonl(
            temporary / "reports/actions.jsonl",
            [*plan["accepted"], *plan["rejected"]],
        )
        write_jsonl(
            temporary / "reports/latentact_tasks_test_identities.jsonl",
            plan["test_rows"],
        )
        write_json(
            temporary / "selection.json",
            {
                "schema": SCHEMA,
                "identity": (
                    "video_name + raw source-frame action start/end + verb/noun"
                ),
                "policy": "remove LatentAct HoloMotion tasks/test actions only",
                "source_view": str(args.source_view.resolve()),
                "source_manifest": str(
                    (args.source_view / "manifests/train.jsonl").resolve()
                ),
                "canonical_manifest": str(args.canonical_manifest.resolve()),
                "latentact_settings": str(args.settings.resolve()),
                "contact_root": str(args.contact_root.resolve()),
                "annotation": str(args.annotation.resolve()),
                "sha256": {
                    "source_manifest": sha256(
                        args.source_view / "manifests/train.jsonl"
                    ),
                    "canonical_manifest": sha256(args.canonical_manifest),
                    "latentact_settings": sha256(args.settings),
                    "contact_load_order": sha256(
                        args.contact_root / "load_order.json"
                    ),
                    "annotation": sha256(args.annotation),
                },
                "counts": {
                    "source": EXPECTED_SOURCE_COUNT,
                    "accepted": EXPECTED_ACCEPT_COUNT,
                    "rejected": EXPECTED_REJECT_COUNT,
                    "latentact_tasks_test_ids": len(plan["test_rows"]),
                    "latentact_tasks_test_unique_action_identities": plan[
                        "latentact_metadata"
                    ]["test_unique_action_identities"],
                },
                "latentact": plan["latentact_metadata"],
                "assets": {
                    "h5": "absolute symlinks to the existing clean source view",
                    "scene_text_t5": "stored in the existing source H5",
                    "hamer_yolo": str(args.yolo_root.resolve()),
                    "hamer_gtaug": str(args.gtaug_root.resolve()),
                },
            },
        )
        os.replace(temporary, view)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(
        f"[view] published {view}: accepted={EXPECTED_ACCEPT_COUNT} "
        f"rejected_test_overlap={EXPECTED_REJECT_COUNT}",
        flush=True,
    )


def verify_existing(args: argparse.Namespace) -> list[dict[str, Any]]:
    view = args.output_view
    selection_path = view / "selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError(
            f"Missing {selection_path}; run with --materialize"
        )
    selection = read_json(selection_path)
    if selection.get("schema") != SCHEMA:
        raise ValueError(f"Unexpected view schema in {selection_path}")
    published_hashes = selection.get("sha256")
    if not isinstance(published_hashes, dict):
        raise ValueError(f"Missing published source hashes in {selection_path}")

    # These inputs remain part of the active packaged-data pipeline and must be
    # visible on every worker that verifies the view.
    required_inputs = {
        "source_manifest": args.source_view / "manifests/train.jsonl",
        "canonical_manifest": args.canonical_manifest,
        "annotation": args.annotation,
    }
    # LatentAct settings/contact files are only needed to materialize a new
    # immutable view. Some training workers do not mount the historical
    # LatentAct checkout; the published view already freezes their digests and
    # stores the exact tasks/test identities used for the overlap audit below.
    provenance_inputs = {
        "latentact_settings": args.settings,
        "contact_load_order": args.contact_root / "load_order.json",
    }
    for key, path in required_inputs.items():
        actual = sha256(path)
        if published_hashes.get(key) != actual:
            raise ValueError(
                f"{key} changed after view publication; create a new view"
            )
    for key, path in provenance_inputs.items():
        published = published_hashes.get(key)
        if not isinstance(published, str) or not published:
            raise ValueError(f"Missing published {key} digest in {selection_path}")
        if path.is_file():
            if sha256(path) != published:
                raise ValueError(
                    f"{key} changed after view publication; create a new view"
                )
        else:
            print(
                f"[view] optional provenance input unavailable: {path}; "
                f"using published {key} sha256={published}",
                flush=True,
            )
    if selection.get("counts", {}).get("accepted") != EXPECTED_ACCEPT_COUNT:
        raise ValueError("Unexpected accepted count in selection.json")
    accepted = [
        row
        for row in read_jsonl(view / "reports/actions.jsonl")
        if row.get("status") == "accepted"
    ]
    rejected = [
        row
        for row in read_jsonl(view / "reports/actions.jsonl")
        if row.get("status") == "rejected"
    ]
    if (len(accepted), len(rejected)) != (
        EXPECTED_ACCEPT_COUNT, EXPECTED_REJECT_COUNT
    ):
        raise ValueError("Published action report count mismatch")
    manifest = read_jsonl(view / "manifests/train.jsonl")
    expected_names = {row["rel_file"] for row in accepted}
    if {row["rel_file"] for row in manifest} != expected_names:
        raise ValueError("Training manifest differs from accepted action report")
    data_dir = view / "holoassist/train"
    actual_names = {path.name for path in data_dir.glob("*.h5")}
    if actual_names != expected_names:
        raise ValueError("Published H5 symlink inventory differs from manifest")
    source_by_name = {row["rel_file"]: row["source_h5"] for row in accepted}
    for name in sorted(expected_names):
        link = data_dir / name
        if not link.is_symlink() or os.readlink(link) != source_by_name[name]:
            raise ValueError(f"Wrong or non-symlink package in view: {link}")
    test_rows = read_jsonl(
        view / "reports/latentact_tasks_test_identities.jsonl"
    )
    test_ids = {
        identity_key(
            row["video_name"], row["action_start_source_frame"],
            row["action_end_source_frame"], row["verb"], row["noun"],
        )
        for row in test_rows
    }
    accepted_ids = {
        identity_key(
            row["video_name"], row["action_start_source_frame"],
            row["action_end_source_frame"], row["verb"], row["noun"],
        )
        for row in accepted
    }
    overlap = accepted_ids & test_ids
    if overlap:
        raise ValueError(f"Published view leaks {len(overlap)} tasks/test actions")
    print(
        f"[identity] source={EXPECTED_SOURCE_COUNT} rejected={len(rejected)} "
        f"accepted={len(accepted)} train∩tasks/test=0",
        flush=True,
    )
    return accepted


def check_loader(view: Path, expected_rows: list[dict[str, Any]]) -> None:
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir

    from script.config_utils import (
        maybe_merge_experiment_config, maybe_merge_local_config,
    )
    from script.train_minimal import build_hand_dataset, resolve_train_sources

    os.environ["HOLOASSIST_NO_LATENTACT_TEST_ROOT"] = str(view)
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "conf")):
        cfg = maybe_merge_local_config(compose(config_name="config"))
    cfg = maybe_merge_experiment_config(cfg, EXPERIMENT)
    sources = resolve_train_sources(cfg)
    matches = [source for source in sources if source.name == SOURCE_NAME]
    if len(matches) != 1:
        raise ValueError(f"Expected one {SOURCE_NAME} source, got {len(matches)}")
    source = matches[0]
    fields = vars(source)
    kwargs = {
        key: value
        for key, value in fields.items()
        if key in inspect.signature(build_hand_dataset).parameters
    }
    dataset = build_hand_dataset(dataset_name=source.name, cfg=cfg, **kwargs)
    if len(dataset) != len(expected_rows):
        raise ValueError(
            f"Loader has {len(dataset)} samples, expected {len(expected_rows)}"
        )
    indices = sorted({0, len(dataset) // 2, len(dataset) - 1})
    for index in indices:
        for choice in dataset.base_dataset.visual_condition_choices:
            with patch.object(
                dataset.base_dataset,
                "_select_visual_condition_choice",
                return_value=choice,
            ):
                sample = dataset[index]
            if sample["meta"]["window_start"] != 0:
                raise ValueError("Short-action HoloAssist view must start at frame zero")
            if not torch.isfinite(sample["f_imgseq"]).all():
                raise ValueError("Non-finite visual sidecar feature")
            if not np.isfinite(sample["xyzmap"].numpy()).all():
                raise ValueError("Non-finite packaged scene")
    print(
        f"[loader] experiment={EXPERIMENT} samples={len(dataset)} "
        f"visual=yolo+gt_aug checked={len(indices)}x2",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    for name in (
        "source_view", "output_view", "canonical_manifest", "settings",
        "contact_root", "annotation", "yolo_root", "gtaug_root",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if not args.output_view.exists():
        if not args.materialize:
            raise FileNotFoundError(
                f"Missing {args.output_view}; rerun with --materialize"
            )
        plan = build_plan(args)
        publish_view(args, plan)
    accepted = verify_existing(args)
    if args.check_loader:
        check_loader(args.output_view, accepted)


if __name__ == "__main__":
    main()
