"""Reuse archived length tables only for unchanged, identical source packages."""
from __future__ import annotations

import fcntl
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def reuse_sequence_lengths(destination, sources, *, source=ROOT / '.cache/sequence_lengths', reference_sources=None):
    from dataset.batching import _read_sequence_length_cache
    from dataset.hand_dataset import _package_files_cached
    from omegaconf import OmegaConf

    destination, source = Path(destination), Path(source)
    counts = dict(copied=0, existing=0, busy=0, missing=0, incompatible=0, changed=0)
    report = {'source': str(source), 'destination': str(destination), 'counts': counts, 'copied_files': []}
    if not source.is_dir() or destination.resolve() == source.resolve():
        return report
    if reference_sources is None:
        baseline = OmegaConf.load(ROOT / 'conf/reference/full_big_0917_171017.yaml')
        reference_sources = [*baseline.data.train_sources, *baseline.data.val_sources]
    reference_dirs = {s['name']: Path(s['data_dir']).resolve() for s in reference_sources}
    destination.mkdir(parents=True, exist_ok=True)
    for config in sources:
        # These sources already load authoritative lengths from their manifests.
        if config.get('sequence_length_manifest'):
            continue
        data_dir = Path(config['data_dir']).resolve()
        name = f"{config['name']}_{data_dir.name}.jsonl"
        old, target = source / name, destination / name
        if target.exists():
            counts['existing'] += 1
            continue
        if reference_dirs.get(config['name']) != data_dir:
            counts['incompatible'] += 1
            continue
        if not old.is_file():
            counts['missing'] += 1
            continue
        with target.with_suffix('.jsonl.lock').open('a+') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                counts['busy'] += 1
                continue
            if target.exists():
                counts['existing'] += 1
                continue
            files = _package_files_cached(str(data_dir))
            lengths = _read_sequence_length_cache(old, SimpleNamespace(files=files))
            if lengths is None or any(n < 0 for n in lengths):
                counts['incompatible'] += 1
                continue
            cache_stat = old.stat()
            def unchanged(path):
                try:
                    return path.stat().st_mtime_ns <= cache_stat.st_mtime_ns
                except OSError:
                    return False
            # Stat metadata only; no HDF5 files are opened or tensors decoded.
            with ThreadPoolExecutor(max_workers=16) as pool:
                all_unchanged = all(pool.map(unchanged, files))
            if not all_unchanged:
                counts['changed'] += 1
                continue
            content = old.read_bytes()
            if old.stat().st_mtime_ns != cache_stat.st_mtime_ns:
                counts['changed'] += 1
                continue
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=destination, prefix=name + '.reuse.', delete=False) as handle:
                    temporary = Path(handle.name)
                    handle.write(content)
                os.replace(temporary, target)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            counts['copied'] += 1
            report['copied_files'].append(name)
    print(f'[sequence-length-reuse] destination={destination} {json.dumps(counts)}', flush=True)
    return report
