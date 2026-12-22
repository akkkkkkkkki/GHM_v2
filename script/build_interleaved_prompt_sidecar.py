"""Build offline 3-state interleaved multimodal prompt sidecars (`sliding_interleaved_prompt_v1`).

Reads window-aligned coordinate geometry (`sliding_coord_v1`) and coordinate-tagged
captions (`sliding_coord_text_v1`), rewrites each coordinate-grounded caption into:
  1. `deictic`: noun-stripped referent form ("The right hand grips object A ...")
  2. `aligned`: noun-preserved referent form ("The right hand grips the roller (object A) ...")
while matching every `<u, v>` occurrence to its exact `coord_ratio` slot index
(supporting multiple mentions of the same object in one sentence) and recording
exact T5 token span masks `(K_slots, 77)` for residual visual+3D target injection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from transformers import T5EncoderModel, T5Tokenizer


COORD_PATTERN = re.compile(
    r"\s*<\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*>"
)

PARTITIVE_OF_RE = re.compile(
    r"\b(?:the\s+|a\s+|an\s+|its\s+)?(?:rim|edge|edges|handle|handles|top|bottom|side|sides|cap|lid|base|surface|center|middle|back|front|neck|tip|tab|corner|corners|mouth|spout|button|buttons|key|keys)\s+of\s+",
    re.IGNORECASE,
)

GOV_BOUNDARY_RE = re.compile(
    r"\b(?:"
    r"grab|grabs|grabbing|grabbed|"
    r"hold|holds|holding|held|"
    r"grip|grips|gripping|gripped|"
    r"grasp|grasps|grasping|grasped|"
    r"pinch|pinches|pinching|pinched|"
    r"carry|carries|carrying|carried|"
    r"stabilize|stabilizes|stabilizing|stabilized|"
    r"steady|steadies|steadying|steadied|"
    r"support|supports|supporting|supported|"
    r"use|uses|using|used|"
    r"manipulate|manipulates|manipulating|"
    r"adjust|adjusts|adjusting|"
    r"reposition|repositions|repositioning|"
    r"release|releases|releasing|"
    r"reach\s+for|reaches\s+for|reaching\s+for|"
    r"reach\s+toward|reaches\s+toward|reaching\s+toward|"
    r"reach\s+towards|reaches\s+towards|reaching\s+towards|"
    r"reach|reaches|reaching|"
    r"lift\s+up|lifts\s+up|lifting\s+up|lift|lifts|lifting|lifted|"
    r"pick\s+up|picks\s+up|picking\s+up|pick|picks|picking|"
    r"put\s+down|puts\s+down|putting\s+down|put|puts|putting|"
    r"set\s+down|sets\s+down|setting\s+down|set|sets|setting|"
    r"lay\s+down|lays\s+down|laying\s+down|"
    r"place|places|placing|placed|"
    r"tilt|tilts|tilting|tilted|"
    r"pour|pours|pouring|poured|"
    r"empty|empties|emptying|"
    r"brush|brushes|brushing|brushed|"
    r"dust|dusts|dusting|dusted|"
    r"wipe|wipes|wiping|wiped|"
    r"clean|cleans|cleaning|"
    r"scrape|scrapes|scraping|"
    r"stir|stirs|stirring|"
    r"scoop|scoops|scooping|"
    r"squeeze|squeezes|squeezing|squeezed|"
    r"dispense|dispenses|dispensing|"
    r"press\s+keys\s+on|presses\s+keys\s+on|pressing\s+keys\s+on|"
    r"press\s+on|presses\s+on|pressing\s+on|press|presses|pressing|"
    r"type\s+on|types\s+on|typing\s+on|"
    r"stack|stacks|stacking|stacked|"
    r"align|aligns|aligning|aligned|"
    r"twist|twists|twisting|twisted|screw|screws|screwing|unscrew|unscrews|unscrewing|"
    r"open|opens|opening|opened|close|closes|closing|closed|"
    r"flip|flips|flipping|"
    r"rotate|rotates|rotating|rotated|turn|turns|turning|turned|"
    r"move\s+onto|moves\s+onto|moving\s+onto|move\s+to|moves\s+to|moving\s+to|move|moves|moving|"
    r"bring|brings|bringing|brought|"
    r"take|takes|taking|took|"
    r"slide|slides|sliding|push|pushes|pushing|pull|pulls|pulling|"
    r"touch|touches|touching|tap|taps|tapping|"
    r"cut|cuts|cutting|slice|slices|slicing|peel|peels|peeling|chop|chops|chopping|"
    r"shake|shakes|shaking|insert|inserts|inserting|remove|removes|removing|"
    r"onto|into|over|across|toward|towards|against|under|beneath|beside|above|inside|through"
    r")\s+",
    re.IGNORECASE,
)

DET_START_RE = re.compile(r"\b(?:the|a|an|this|that|another)\b", re.IGNORECASE)
LETTERS = "ABCDEFGH"


def strip_np_before_slot(prefix: str, replacement: str) -> str:
    """Replace the object noun phrase immediately preceding `<u, v>` with `replacement`."""
    last_bound = 0
    for m in GOV_BOUNDARY_RE.finditer(prefix):
        last_bound = max(last_bound, m.end())
    for m in PARTITIVE_OF_RE.finditer(prefix):
        last_bound = max(last_bound, m.end())
    for m in re.finditer(r"\bobject\s+[A-H]\b[^,.;]*?\bwith\s+", prefix):
        if m.start() >= last_bound:
            last_bound = max(last_bound, m.end())

    tail = prefix[last_bound:]
    subj = list(
        re.finditer(
            r"\b(?:left\s+hand|right\s+hand|both\s+hands|hands|hand|person)\s+\w+\s+",
            tail,
            re.IGNORECASE,
        )
    )
    if subj:
        last_bound += subj[-1].end()
        tail = prefix[last_bound:]

    det_match = DET_START_RE.search(tail)
    if det_match is not None and det_match.start() <= 12:
        np_start = last_bound + det_match.start()
        return prefix[:np_start] + replacement

    if tail.strip():
        ws_len = len(tail) - len(tail.lstrip())
        return prefix[: last_bound + ws_len] + replacement
    return prefix.rstrip() + " " + replacement


def match_occurrences_to_slots(
    text: str,
    row_coords: np.ndarray,
    active_slot_mask: np.ndarray,
) -> list[int] | None:
    """Match each `<u, v>` in `text` to an active slot index in `row_coords` (`(K, 2)`)."""
    matches = list(COORD_PATTERN.finditer(text))
    if not matches:
        return None
    active_slots = np.flatnonzero(active_slot_mask)
    if active_slots.size == 0:
        return None

    slot_ids: list[int] = []
    for m in matches:
        uv = np.array([float(m.group(1)), float(m.group(2))], dtype=np.float32)
        dists = np.linalg.norm(row_coords[active_slots] - uv[None, :], axis=-1)
        best_pos = int(np.argmin(dists))
        if float(dists[best_pos]) > 0.02:
            return None
        slot_ids.append(int(active_slots[best_pos]))
    return slot_ids


def rewrite_caption_variants(
    text: str,
    slot_ids_per_occ: list[int],
) -> tuple[str, str, dict[int, str]]:
    matches = list(COORD_PATTERN.finditer(text))
    slot_to_letter: dict[int, str] = {}
    for s in slot_ids_per_occ:
        if s not in slot_to_letter:
            if len(slot_to_letter) >= len(LETTERS):
                raise ValueError(f"Too many unique target slots: {slot_ids_per_occ}")
            slot_to_letter[s] = LETTERS[len(slot_to_letter)]

    aligned_parts = []
    last = 0
    for m, s in zip(matches, slot_ids_per_occ):
        letter = slot_to_letter[s]
        aligned_parts.append(text[last : m.start()].rstrip())
        aligned_parts.append(f" (object {letter})")
        last = m.end()
    aligned_parts.append(text[last:])
    aligned_text = re.sub(r"\s{2,}", " ", "".join(aligned_parts)).strip()

    cur = ""
    last = 0
    for m, s in zip(matches, slot_ids_per_occ):
        letter = slot_to_letter[s]
        seg = cur + text[last : m.start()]
        cur = strip_np_before_slot(seg, f"object {letter}")
        last = m.end()
    cur = cur + text[last:]
    deictic_text = re.sub(r"\s{2,}", " ", cur).strip()
    return aligned_text, deictic_text, slot_to_letter


def find_referent_token_mask(
    tokenizer: T5Tokenizer,
    text: str,
    slot_to_letter: dict[int, str],
    num_slots: int,
    max_text_len: int = 77,
) -> np.ndarray:
    """Return boolean mask `(num_slots, max_text_len)` marking `object <LETTER>` tokens."""
    ids = tokenizer.encode(text, truncation=True, max_length=max_text_len)
    toks = tokenizer.convert_ids_to_tokens(ids)
    mask = np.zeros((num_slots, max_text_len), dtype=bool)
    for slot_idx, letter in slot_to_letter.items():
        letter_tok = f"▁{letter}"
        for i in range(len(toks) - 1):
            t0 = toks[i]
            t1 = toks[i + 1]
            if t0 in ("▁object", "object") and t1 == letter_tok:
                mask[slot_idx, i] = True
                mask[slot_idx, i + 1] = True
    return mask


@torch.no_grad()
def encode_unique_prompts(
    model: T5EncoderModel,
    tokenizer: T5Tokenizer,
    prompts: list[str],
    device: torch.device,
    max_text_len: int = 77,
    batch_size: int = 128,
) -> np.ndarray:
    """Encode strings identically to `GENHAND.encode_text`, stored as float16 `(N, 77, 1024)`."""
    out = np.zeros((len(prompts), max_text_len, 1024), dtype=np.float16)
    for start in range(0, len(prompts), batch_size):
        end = min(start + batch_size, len(prompts))
        batch_texts = prompts[start:end]
        encoded = tokenizer.batch_encode_plus(
            batch_texts,
            return_tensors="pt",
            padding="max_length",
            max_length=max_text_len,
            truncation=True,
        )
        input_ids = encoded.input_ids.to(device)
        attn_mask = encoded.attention_mask.to(device)
        with torch.cuda.amp.autocast(enabled=False):
            hidden = model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            hidden = hidden[:, :max_text_len] * attn_mask[:, :max_text_len, None]
        out[start:end] = hidden.detach().cpu().to(torch.float16).numpy()
    return out


def process_dataset_split(
    dataset_name: str,
    split_name: str,
    coord_root: Path,
    text_root: Path,
    out_root: Path,
    tokenizer: T5Tokenizer,
    model: T5EncoderModel,
    device: torch.device,
    max_text_len: int = 77,
    batch_size: int = 128,
) -> dict:
    t0 = time.perf_counter()
    text_dir = text_root / "sources" / dataset_name / split_name
    coord_dir = coord_root / "sources" / dataset_name / split_name
    out_dir = out_root / "sources" / dataset_name / split_name
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_files = sorted(text_dir.glob("*.meta.npz"))
    prompt_to_bank_id: dict[str, int] = {}
    unique_prompts: list[str] = []

    def intern_prompt(s: str) -> int:
        idx = prompt_to_bank_id.get(s)
        if idx is None:
            idx = len(unique_prompts)
            prompt_to_bank_id[s] = idx
            unique_prompts.append(s)
        return idx

    pkg_records = []
    matched_windows = 0
    total_valid_windows = 0

    for meta_path in meta_files:
        stem = meta_path.name[: -len(".meta.npz")]
        coord_path = coord_dir / f"{stem}.npz"
        if not coord_path.is_file():
            continue

        with np.load(coord_path, allow_pickle=False) as cd:
            coords = np.asarray(cd["coord_ratio"], dtype=np.float32)
            coord_valid = np.asarray(cd["coord_valid"], dtype=bool)

        with np.load(meta_path, allow_pickle=False) as td:
            window_starts = np.asarray(td["window_starts"], dtype=np.int64)
            window_frame_ids = np.asarray(td["window_frame_ids"], dtype=np.int64)
            option_indices = np.asarray(td["option_indices"], dtype=np.int64)
            fallback_option_indices = np.asarray(td["fallback_option_indices"], dtype=np.int64)
            option_slot_mask = np.asarray(td["option_slot_mask"], dtype=bool)
            embedding_rows = np.asarray(td["embedding_rows"], dtype=np.int64)
            rewritten_texts = np.asarray(td["rewritten_texts"]).astype(str)

        W, O = embedding_rows.shape
        K_slots = coords.shape[1]
        deictic_bank_rows = np.full((W, O), -1, dtype=np.int32)
        aligned_bank_rows = np.full((W, O), -1, dtype=np.int32)
        local_row_index = np.full((W, O), -1, dtype=np.int32)

        sig_to_local: dict[tuple, int] = {}
        local_deictic_masks: list[np.ndarray] = []
        local_aligned_masks: list[np.ndarray] = []
        local_deictic_texts: list[str] = []
        local_aligned_texts: list[str] = []

        for w in range(W):
            frame_row = int(window_starts[w])
            for o in range(O):
                emb_row = int(embedding_rows[w, o])
                if emb_row < 0:
                    continue
                total_valid_windows += 1
                raw_text = str(rewritten_texts[emb_row])
                active_mask = coord_valid[frame_row] & option_slot_mask[o]
                slot_occ = match_occurrences_to_slots(raw_text, coords[frame_row], active_mask)
                if not slot_occ:
                    continue

                aligned_text, deictic_text, slot_to_letter = rewrite_caption_variants(
                    raw_text, slot_occ
                )
                d_id = intern_prompt(deictic_text)
                a_id = intern_prompt(aligned_text)
                deictic_bank_rows[w, o] = d_id
                aligned_bank_rows[w, o] = a_id

                sig = (d_id, a_id, tuple(sorted(slot_to_letter.items())))
                loc_id = sig_to_local.get(sig)
                if loc_id is None:
                    d_mask = find_referent_token_mask(
                        tokenizer, deictic_text, slot_to_letter, K_slots, max_text_len
                    )
                    a_mask = find_referent_token_mask(
                        tokenizer, aligned_text, slot_to_letter, K_slots, max_text_len
                    )
                    loc_id = len(local_deictic_masks)
                    sig_to_local[sig] = loc_id
                    local_deictic_masks.append(d_mask)
                    local_aligned_masks.append(a_mask)
                    local_deictic_texts.append(deictic_text)
                    local_aligned_texts.append(aligned_text)
                local_row_index[w, o] = loc_id
                matched_windows += 1

        if local_deictic_masks:
            d_masks_arr = np.stack(local_deictic_masks, axis=0)
            a_masks_arr = np.stack(local_aligned_masks, axis=0)
        else:
            d_masks_arr = np.zeros((0, K_slots, max_text_len), dtype=bool)
            a_masks_arr = np.zeros((0, K_slots, max_text_len), dtype=bool)

        pkg_records.append(
            (
                out_dir / f"{stem}.interleaved.npz",
                {
                    "window_starts": window_starts,
                    "window_frame_ids": window_frame_ids,
                    "option_indices": option_indices,
                    "fallback_option_indices": fallback_option_indices,
                    "option_slot_mask": option_slot_mask,
                    "deictic_bank_rows": deictic_bank_rows,
                    "aligned_bank_rows": aligned_bank_rows,
                    "local_row_index": local_row_index,
                    "deictic_span_masks": d_masks_arr,
                    "aligned_span_masks": a_masks_arr,
                    "deictic_texts": np.asarray(local_deictic_texts, dtype=str),
                    "aligned_texts": np.asarray(local_aligned_texts, dtype=str),
                },
            )
        )

    print(
        f"[{dataset_name}/{split_name}] parsed {len(pkg_records)} packages, "
        f"matched {matched_windows}/{total_valid_windows} valid (w,o) pairs, "
        f"unique prompts={len(unique_prompts)}. Encoding with T5...",
        flush=True,
    )
    bank_emb = encode_unique_prompts(
        model=model,
        tokenizer=tokenizer,
        prompts=unique_prompts,
        device=device,
        max_text_len=max_text_len,
        batch_size=batch_size,
    )
    emb_file = "_bank_embeddings.fp16.npy"
    emb_path = out_dir / emb_file
    np.save(emb_path, bank_emb)

    bank_meta = {
        "schema": "sliding_interleaved_prompt_v1",
        "dataset": dataset_name,
        "split": split_name,
        "num_packages": len(pkg_records),
        "num_unique_prompts": len(unique_prompts),
        "embedding_file": emb_file,
        "embedding_shape": list(bank_emb.shape),
        "embedding_dtype": "float16",
        "max_text_len": max_text_len,
        "matched_window_options": matched_windows,
        "total_valid_window_options": total_valid_windows,
    }
    (out_dir / "_bank_meta.json").write_text(
        json.dumps(bank_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "_bank_prompts.json").write_text(
        json.dumps(unique_prompts, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    for npz_path, payload in pkg_records:
        np.savez_compressed(npz_path, **payload)

    elapsed = time.perf_counter() - t0
    size_mb = emb_path.stat().st_size / (1024 ** 2)
    print(
        f"[{dataset_name}/{split_name}] DONE in {elapsed:.1f}s "
        f"(bank={size_mb:.1f} MiB, {len(pkg_records)} npz files)",
        flush=True,
    )
    return bank_meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coord-root",
        type=Path,
        default=Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v1"),
    )
    parser.add_argument(
        "--text-root",
        type=Path,
        default=Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_text_v1"),
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_interleaved_prompt_v1"),
    )
    parser.add_argument(
        "--t5-path",
        type=Path,
        default=Path(
            "/inspire/hdd/global_user/ky26130/gen_hand_v2/checkpoint/models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"
        ),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Loading frozen T5 from {args.t5_path} onto {device}...", flush=True)
    tokenizer = T5Tokenizer.from_pretrained(str(args.t5_path), local_files_only=True)
    model = T5EncoderModel.from_pretrained(str(args.t5_path), local_files_only=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    model.to(device)

    summaries = []
    sources_dir = args.text_root / "sources"
    for ds_dir in sorted(sources_dir.iterdir()):
        if not ds_dir.is_dir():
            continue
        for split_dir in sorted(ds_dir.iterdir()):
            if not split_dir.is_dir() or not any(split_dir.glob("*.meta.npz")):
                continue
            summary = process_dataset_split(
                dataset_name=ds_dir.name,
                split_name=split_dir.name,
                coord_root=args.coord_root,
                text_root=args.text_root,
                out_root=args.out_root,
                tokenizer=tokenizer,
                model=model,
                device=device,
                batch_size=args.batch_size,
            )
            summaries.append(summary)

    (args.out_root / "manifest.json").write_text(
        json.dumps({"datasets": summaries}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("ALL DONE! Wrote manifest:", args.out_root / "manifest.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
