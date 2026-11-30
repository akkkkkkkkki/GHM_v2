"""Deterministic SHA-256 fingerprint over active training source modules."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
TRAINING_CODE_FINGERPRINT_SCHEMA = "gen_hand_training_code_v2"
TRAINING_PACKAGE_DIRS = ("model", "dataset/runtime", "training")
TRAINING_EXTRA_FILES = ("script/train_minimal.py", "script/config_utils.py")


def discover_training_code_files(repo_root: Path = ROOT_DIR) -> tuple[str, ...]:
    """Return sorted repository-relative POSIX paths for all active training code."""
    repo_root = Path(repo_root).resolve()
    discovered: list[str] = []
    for pkg_rel in TRAINING_PACKAGE_DIRS:
        pkg_dir = repo_root / pkg_rel
        if not pkg_dir.is_dir():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            discovered.append(py_file.relative_to(repo_root).as_posix())
    for extra in TRAINING_EXTRA_FILES:
        if (repo_root / extra).is_file():
            discovered.append(extra)
    return tuple(dict.fromkeys(sorted(discovered)))


TRAINING_CODE_FILES = discover_training_code_files(ROOT_DIR)


def training_code_fingerprint(
    *,
    repo_root: Path = ROOT_DIR,
    relative_paths: tuple[str, ...] | None = None,
) -> dict[str, object]:
    """Return a content fingerprint for code that defines a training run."""
    repo_root = Path(repo_root).resolve()
    if relative_paths is None:
        relative_paths = discover_training_code_files(repo_root)
    aggregate = hashlib.sha256()
    aggregate.update(TRAINING_CODE_FINGERPRINT_SCHEMA.encode("utf-8") + b"\0")
    files = []
    for relative_name in dict.fromkeys(relative_paths):
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(
                "Training fingerprint paths must be repository-relative: "
                f"{relative_name}"
            )
        content = (repo_root / relative_path).read_bytes()
        encoded_name = relative_path.as_posix().encode("utf-8")
        aggregate.update(len(encoded_name).to_bytes(8, "big"))
        aggregate.update(encoded_name)
        aggregate.update(len(content).to_bytes(8, "big"))
        aggregate.update(content)
        files.append(
            {
                "path": relative_path.as_posix(),
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
            }
        )
    return {
        "schema": TRAINING_CODE_FINGERPRINT_SCHEMA,
        "algorithm": "sha256",
        "digest": aggregate.hexdigest(),
        "files": files,
    }
