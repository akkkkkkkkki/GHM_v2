#!/usr/bin/env python3
"""Build the fixed HoloAssist staging set used for GenHand/LatentAct metrics.

LatentAct needs a first-frame contact pixel, while the regular HoloAssist H5
packages intentionally contain no object coordinate.  This script recovers the
pixel from LatentAct's released HoloAssist contact extraction, projects it with
the matching H5 camera, and writes small, isolated copies of the selected H5
packages.  Both methods therefore consume the same text, image, and contact
location, and the evaluator lifts the same pixel through the same ``xyzmap``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import pickle
import shutil
from typing import Any

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6/holoassist"
)
DEFAULT_VAL_MANIFEST = ROOT / ".cache/holoassist/manifests/val.json"
DEFAULT_CONTACT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/latentact/downloads/"
    "holo_contact_dir"
)
DEFAULT_LATENTACT_SETTINGS = Path(
    "/inspire/hdd/project/robot-dna/ky26130/latentact/data/settings.json"
)
STAGING_VERSION = "holoassist_latentact_tasks_test_shared_contact_v2"

# Global sequence offsets follow LatentAct's released holo load_order.json.
# Keeping the offsets explicit lets us verify that every fixed contact entry is
# in LatentAct's tasks/test split without loading all ~13 GB of contact PKLs.
CONTACT_GLOBAL_OFFSETS = {
    "contact_0100_0150_fix.pkl": 0,
    "contact_1000_1050_fix.pkl": 1887,
    "contact_0000_0050_fix.pkl": 4821,
    "contact_0800_0850_fix.pkl": 6086,
    "contact_1250_1300_fix.pkl": 10834,
    "contact_0450_0500_fix.pkl": 11378,
    "contact_0050_0100_fix.pkl": 12088,
    "contact_0150_0200_fix.pkl": 13481,
    "contact_0350_0400_fix.pkl": 15184,
    "contact_0300_0350_fix.pkl": 16621,
    "contact_1100_1150_fix.pkl": 20595,
}


@dataclass(frozen=True)
class SelectionSpec:
    seq_id: int
    latentact_global_id: int
    contact_file: str
    contact_index: int
    video_name: str
    task: str
    contact_range: tuple[int, int]


# Fixed before looking at generation results.  Every entry is in LatentAct's
# tasks/test split (not its train or val split).  The set has 12 distinct source
# videos and 12 distinct (verb, noun) pairs; every clip is 60--120 frames, has a
# valid right hand throughout, has a valid contact on its first source frame,
# and maps to valid DA3 geometry within 20 cm in depth.
SELECTION: tuple[SelectionSpec, ...] = (
    SelectionSpec(
        53,
        4904,
        "contact_0000_0050_fix.pkl",
        83,
        "R0027-12-GoPro",
        "hold gopro",
        (7873, 7951),
    ),
    SelectionSpec(
        261,
        12499,
        "contact_0050_0100_fix.pkl",
        411,
        "R073-20July-DSLR",
        "place dslr",
        (756, 818),
    ),
    SelectionSpec(
        414,
        1143,
        "contact_0100_0150_fix.pkl",
        1143,
        "R100-1Aug-Coffee",
        "open stir_stick",
        (7684, 7758),
    ),
    SelectionSpec(
        619,
        14888,
        "contact_0150_0200_fix.pkl",
        1407,
        "R129-25Aug-GraphicsCard",
        "align graphic_card",
        (8829, 8903),
    ),
    SelectionSpec(
        854,
        16692,
        "contact_0300_0350_fix.pkl",
        71,
        "z008-june-15-22-dslr",
        "grab sd_card",
        (3429, 3507),
    ),
    SelectionSpec(
        972,
        15533,
        "contact_0350_0400_fix.pkl",
        349,
        "z021-june-20-22-dslr",
        "push release_button",
        (3767, 3835),
    ),
    SelectionSpec(
        1363,
        11759,
        "contact_0450_0500_fix.pkl",
        381,
        "z034-june-23-22-switch",
        "place joy_con_controller",
        (1072, 1134),
    ),
    SelectionSpec(
        3372,
        6491,
        "contact_0800_0850_fix.pkl",
        405,
        "z090-july-08-22-nespresso",
        "open lid",
        (829, 889),
    ),
    SelectionSpec(
        3383,
        6644,
        "contact_0800_0850_fix.pkl",
        558,
        "z092-july-11-22-switch",
        "grab comfort_grip",
        (815, 923),
    ),
    SelectionSpec(
        3804,
        1924,
        "contact_1000_1050_fix.pkl",
        37,
        "z113-aug-03-22-switch",
        "place nintendo_switch",
        (4190, 4253),
    ),
    SelectionSpec(
        4194,
        21084,
        "contact_1100_1150_fix.pkl",
        489,
        "z133-aug-12-22-switch",
        "grab nintendo_switch",
        (325, 411),
    ),
    SelectionSpec(
        4704,
        10984,
        "contact_1250_1300_fix.pkl",
        150,
        "z153-aug-25-22-gopro",
        "rotate gopro",
        (1801, 1872),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--contact-root", type=Path, default=DEFAULT_CONTACT_ROOT)
    parser.add_argument(
        "--latentact-settings", type=Path, default=DEFAULT_LATENTACT_SETTINGS
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--selection-output", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="audit all selected contacts and H5 geometry without copying files",
    )
    return parser.parse_args()


def decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return decode_text(value.item())
    return str(value)


def load_manifest_records(path: Path) -> dict[int, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError(f"Missing records list in {path}")
    result = {int(record["seq_idx"]): record for record in records}
    if len(result) != len(records):
        raise ValueError(f"Duplicate seq_idx in {path}")
    return result


def load_contact_entries(
    contact_root: Path,
) -> dict[tuple[str, int], dict[str, Any]]:
    requested: defaultdict[str, list[SelectionSpec]] = defaultdict(list)
    for spec in SELECTION:
        requested[spec.contact_file].append(spec)

    result: dict[tuple[str, int], dict[str, Any]] = {}
    for filename, specs in sorted(requested.items()):
        path = contact_root / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        print(f"[contact] loading {path}", flush=True)
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        required = ("names", "ranges", "tasks", "contacts")
        missing = [key for key in required if key not in payload]
        if missing:
            raise KeyError(f"{path} is missing {missing}")
        for spec in specs:
            index = spec.contact_index
            expected_global_id = CONTACT_GLOBAL_OFFSETS[filename] + index
            if spec.latentact_global_id != expected_global_id:
                raise ValueError(
                    f"LatentAct global id drift for {filename}[{index}]: "
                    f"expected {expected_global_id}, configured "
                    f"{spec.latentact_global_id}"
                )
            try:
                name = str(payload["names"][index])
                contact_range = tuple(int(value) for value in payload["ranges"][index])
                task = str(payload["tasks"][index])
                first_contacts = np.asarray(
                    payload["contacts"][index][0], dtype=np.float32
                ).reshape(-1, 3)
            except (IndexError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid contact entry {filename}[{index}]"
                ) from error
            actual = (name, task, contact_range)
            expected = (spec.video_name, spec.task, spec.contact_range)
            if actual != expected:
                raise ValueError(
                    f"Contact selection drift for {filename}[{index}]: "
                    f"expected={expected}, actual={actual}"
                )
            if first_contacts.size == 0 or not np.isfinite(first_contacts).all():
                raise ValueError(f"No finite first-frame contact for seq_{spec.seq_id}")
            result[(filename, index)] = {
                "centroid_m": first_contacts.mean(axis=0),
                "vertex_count": int(len(first_contacts)),
            }
        del payload
    return result


def replace_dataset(handle: h5py.File, name: str, data: np.ndarray) -> None:
    if name in handle:
        del handle[name]
    handle.create_dataset(name, data=data)


def replace_string_dataset(handle: h5py.File, name: str, values: list[str]) -> None:
    if name in handle:
        del handle[name]
    handle.create_dataset(
        name,
        data=np.asarray(values, dtype=object),
        dtype=h5py.string_dtype(encoding="utf-8"),
    )


def staged_file_is_current(
    path: Path,
    *,
    source_path: Path,
    source_mtime_ns: int,
    spec: SelectionSpec,
    contact_pixel: tuple[int, int],
    contact_ratio: np.ndarray,
    prompt: str,
) -> bool:
    if not path.is_file():
        return False
    try:
        with h5py.File(path, "r") as handle:
            attrs = handle.attrs
            if (
                str(attrs.get("holoassist_latentact_staging_version", ""))
                != STAGING_VERSION
            ):
                return False
            if (
                Path(str(attrs.get("staging_source_h5", ""))).resolve()
                != source_path.resolve()
            ):
                return False
            if int(attrs.get("staging_source_mtime_ns", -1)) != source_mtime_ns:
                return False
            if str(attrs.get("latentact_contact_file", "")) != spec.contact_file:
                return False
            if int(attrs.get("latentact_contact_index", -1)) != spec.contact_index:
                return False
            if int(attrs.get("latentact_global_id", -1)) != spec.latentact_global_id:
                return False
            if "object_coord_ratio" not in handle or "contact_pixel" not in handle:
                return False
            if not np.allclose(
                np.asarray(handle["object_coord_ratio"]), contact_ratio, atol=1e-7
            ):
                return False
            if (
                tuple(int(value) for value in handle["contact_pixel"][:])
                != contact_pixel
            ):
                return False
            texts = [decode_text(value) for value in handle["text_options"][:]]
            states = [
                decode_text(value) for value in handle["text_option_coord_state"][:]
            ]
            return (
                texts == [prompt]
                and states == ["with_coord"]
                and decode_text(handle.attrs.get("caption", "")) == prompt
            )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def write_staged_file(
    *,
    source_path: Path,
    output_path: Path,
    source_mtime_ns: int,
    spec: SelectionSpec,
    contact_centroid: np.ndarray,
    contact_pixel: tuple[int, int],
    contact_ratio: np.ndarray,
    map_pixel: tuple[int, int],
    object_point: np.ndarray,
    prompt: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    temporary.unlink(missing_ok=True)
    try:
        shutil.copy2(source_path, temporary)
        with h5py.File(temporary, "r+") as handle:
            replace_dataset(
                handle, "object_coord_ratio", contact_ratio.astype(np.float32)
            )
            replace_dataset(
                handle, "contact_pixel", np.asarray(contact_pixel, dtype=np.int32)
            )
            replace_dataset(
                handle,
                "latentact_contact_centroid_m",
                contact_centroid.astype(np.float32),
            )
            replace_dataset(
                handle, "contact_object_point_m", object_point.astype(np.float32)
            )
            replace_string_dataset(handle, "text_options", [prompt])
            replace_string_dataset(handle, "text_option_coord_state", ["with_coord"])
            # demo.py uses the cached embedding from text_options but keeps the
            # top-level caption for explicit coordinate parsing.  They must be
            # identical or the T5 branch sees the contact while the coordinate
            # token branch silently does not.
            handle.attrs["caption"] = prompt
            handle.attrs["holoassist_latentact_staging_version"] = STAGING_VERSION
            handle.attrs["staging_source_h5"] = str(source_path.resolve())
            handle.attrs["staging_source_mtime_ns"] = source_mtime_ns
            handle.attrs["latentact_contact_file"] = spec.contact_file
            handle.attrs["latentact_contact_index"] = spec.contact_index
            handle.attrs["latentact_global_id"] = spec.latentact_global_id
            handle.attrs["latentact_contact_range"] = np.asarray(
                spec.contact_range, dtype=np.int64
            )
            handle.attrs["latentact_contact_xyzmap_pixel"] = np.asarray(
                map_pixel, dtype=np.int32
            )
            handle.attrs["text_embeds_stale"] = True
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_record(
    *,
    args: argparse.Namespace,
    manifest_record: dict[str, Any],
    spec: SelectionSpec,
    contact: dict[str, Any],
) -> dict[str, Any]:
    source_path = (args.source_root / "val" / f"seq_{spec.seq_id}.h5").resolve()
    output_path = (args.output_root / "val" / f"seq_{spec.seq_id}.h5").resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    expected_manifest = {
        "split": "val",
        "video_name": spec.video_name,
        "caption": spec.task,
        "first_source_frame": spec.contact_range[0],
    }
    actual_manifest = {key: manifest_record.get(key) for key in expected_manifest}
    if actual_manifest != expected_manifest:
        raise ValueError(
            f"HoloAssist manifest drift for seq_{spec.seq_id}: "
            f"expected={expected_manifest}, actual={actual_manifest}"
        )

    centroid = np.asarray(contact["centroid_m"], dtype=np.float32)
    with h5py.File(source_path, "r") as handle:
        missing = [
            key
            for key in (
                "first_img",
                "xyzmap",
                "K_fullimg",
                "mask/hand_valid_mask",
            )
            if key not in handle
        ]
        if missing:
            raise KeyError(f"{source_path} is missing {missing}")
        length = int(handle.attrs.get("length", 0))
        fps = float(handle.attrs.get("fps", 30.0))
        if not 60 <= length <= 120:
            raise ValueError(f"seq_{spec.seq_id} has unsupported length {length}")
        right_valid = np.asarray(handle["mask/hand_valid_mask"][:, 1], dtype=bool)
        if right_valid.shape != (length,) or not right_valid.all():
            raise ValueError(
                f"seq_{spec.seq_id} does not have a valid right hand throughout"
            )
        image_height, image_width = handle["first_img"].shape[:2]
        map_height, map_width = handle["xyzmap"].shape[:2]
        projected = np.asarray(handle["K_fullimg"], dtype=np.float64) @ centroid
        if not np.isfinite(projected).all() or projected[2] <= 0:
            raise ValueError(f"Invalid projected contact for seq_{spec.seq_id}")
        uv = projected[:2] / projected[2]
        contact_x = int(round(float(uv[0])))
        contact_y = int(round(float(uv[1])))
        if not (0 <= contact_x < image_width and 0 <= contact_y < image_height):
            raise ValueError(
                f"seq_{spec.seq_id} contact is outside the image: {(contact_x, contact_y)}"
            )
        map_x = int(round(contact_x * map_width / image_width))
        map_y = int(round(contact_y * map_height / image_height))
        map_x = min(max(map_x, 0), map_width - 1)
        map_y = min(max(map_y, 0), map_height - 1)
        object_point = np.asarray(handle["xyzmap"][map_y, map_x], dtype=np.float32)
        if (
            object_point.shape != (3,)
            or not np.isfinite(object_point).all()
            or object_point[2] <= 0
        ):
            raise ValueError(
                f"seq_{spec.seq_id} has invalid xyzmap contact at {(map_x, map_y)}"
            )
        depth_difference = abs(float(object_point[2] - centroid[2]))
        if depth_difference > 0.20:
            raise ValueError(
                f"seq_{spec.seq_id} contact/scene depth mismatch is "
                f"{depth_difference:.3f} m"
            )

    contact_pixel = (contact_x, contact_y)
    contact_ratio = np.asarray(
        [contact_x / image_width, contact_y / image_height], dtype=np.float32
    )
    prompt = f"{spec.task} <{contact_ratio[0]:.6f},{contact_ratio[1]:.6f}>"
    source_mtime_ns = int(source_path.stat().st_mtime_ns)
    reused = staged_file_is_current(
        output_path,
        source_path=source_path,
        source_mtime_ns=source_mtime_ns,
        spec=spec,
        contact_pixel=contact_pixel,
        contact_ratio=contact_ratio,
        prompt=prompt,
    )
    if args.dry_run:
        status = "would-reuse" if reused else "would-write"
    elif reused:
        status = "reused"
    else:
        write_staged_file(
            source_path=source_path,
            output_path=output_path,
            source_mtime_ns=source_mtime_ns,
            spec=spec,
            contact_centroid=centroid,
            contact_pixel=contact_pixel,
            contact_ratio=contact_ratio,
            map_pixel=(map_x, map_y),
            object_point=object_point,
            prompt=prompt,
        )
        status = "written"

    print(
        f"[{status}] seq_{spec.seq_id}: {spec.task!r}, "
        f"pixel={contact_pixel}, object={object_point.round(4).tolist()}",
        flush=True,
    )
    return {
        "seq_id": spec.seq_id,
        "condition_id": f"seq_{spec.seq_id}",
        "split": "val",
        "video_name": spec.video_name,
        "caption": spec.task,
        "latentact_text": spec.task,
        "genhand_text": prompt,
        "length": length,
        "fps": fps,
        "source_h5": str(source_path),
        "h5": str(output_path),
        "contact_file": str((args.contact_root / spec.contact_file).resolve()),
        "contact_index": spec.contact_index,
        "latentact_global_id": spec.latentact_global_id,
        "latentact_split": "tasks/test",
        "contact_range": list(spec.contact_range),
        "contact_vertex_count": int(contact["vertex_count"]),
        "latentact_contact_centroid_m": centroid.tolist(),
        "contact_pixel": list(contact_pixel),
        "contact_ratio": contact_ratio.tolist(),
        "xyzmap_pixel": [map_x, map_y],
        "object_point_3d": object_point.tolist(),
        "contact_object_depth_difference_m": depth_difference,
        "staging_status": status,
    }


def main() -> int:
    args = parse_args()
    args.source_root = args.source_root.expanduser().resolve()
    args.val_manifest = args.val_manifest.expanduser().resolve()
    args.contact_root = args.contact_root.expanduser().resolve()
    args.latentact_settings = args.latentact_settings.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.selection_output = args.selection_output.expanduser().resolve()
    for required in (
        args.source_root,
        args.val_manifest,
        args.contact_root,
        args.latentact_settings,
    ):
        if not required.exists():
            raise FileNotFoundError(required)

    settings = json.loads(args.latentact_settings.read_text(encoding="utf-8"))
    task_splits = settings.get("tasks", {})
    split_sets = {
        name: {int(value) for value in task_splits.get(name, [])}
        for name in ("train", "val", "test")
    }
    for spec in SELECTION:
        memberships = [
            name
            for name, values in split_sets.items()
            if spec.latentact_global_id in values
        ]
        if memberships != ["test"]:
            raise ValueError(
                f"LatentAct sequence {spec.latentact_global_id} for "
                f"seq_{spec.seq_id} is not exclusively tasks/test: {memberships}"
            )

    manifest_records = load_manifest_records(args.val_manifest)
    contacts = load_contact_entries(args.contact_root)
    records = []
    for spec in SELECTION:
        if spec.seq_id not in manifest_records:
            raise KeyError(f"seq_{spec.seq_id} is absent from {args.val_manifest}")
        records.append(
            build_record(
                args=args,
                manifest_record=manifest_records[spec.seq_id],
                spec=spec,
                contact=contacts[(spec.contact_file, spec.contact_index)],
            )
        )

    if len({record["video_name"] for record in records}) != len(records):
        raise AssertionError("Selection no longer contains distinct source videos")
    action_pairs = {record["caption"] for record in records}
    if len(action_pairs) != len(records):
        raise AssertionError("Selection no longer contains distinct action pairs")

    payload = {
        "protocol": STAGING_VERSION,
        "dataset": "holoassist",
        "split": "val",
        "selection_policy": (
            "fixed 12 distinct-video/action clips selected before generation; "
            "LatentAct tasks/test only; 60--120 frames; right hand valid "
            "throughout; first-frame contact valid; shared xyzmap object point"
        ),
        "conditioning": (
            "both methods receive the same first image, action text, and contact "
            "pixel; neither receives a wrist trajectory"
        ),
        "ground_truth_note": "HoloAssist HaMeR pseudo-GT, not native MANO ground truth",
        "records": records,
    }
    if not args.dry_run:
        atomic_write_json(args.selection_output, payload)
        print(f"Selection: {args.selection_output}")
    else:
        print("Dry run: no staging H5 or selection JSON was written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
