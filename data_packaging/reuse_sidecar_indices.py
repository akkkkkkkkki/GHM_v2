"""Reuse verified visual/scene lookup tables without rescanning feature HDF5s."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path

DEFAULT_SOURCE = Path('/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices')


def reuse_sidecar_indices(destination: Path, source: Path = DEFAULT_SOURCE) -> dict:
    destination, source = Path(destination), Path(source)
    counts = dict(copied=0, existing=0, busy=0, stale=0, invalid=0)
    report = {'source': str(source), 'destination': str(destination), 'counts': counts, 'copied_files': []}
    if not source.is_dir() or destination.resolve() == source.resolve():
        return report
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob('*.json')):
        if not path.name.startswith(('imgseq-', 'scene-')):
            continue
        target = destination / path.name
        if target.exists():
            counts['existing'] += 1
            continue
        try:
            content = path.read_bytes()
            payload = json.loads(content)
            identity = payload['identity']
            kind = identity['kind']
            if identity['schema'] != 'genhand-sidecar-index-v1' or kind not in ('imgseq', 'scene'):
                raise ValueError('Unsupported index schema')
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            if path.name != f'{kind}-{digest}.json':
                raise ValueError('Index filename does not match its identity')
            index = payload['index']
            if not isinstance(index, dict) or not index or not all(isinstance(k, str) and isinstance(v, str) for k, v in index.items()):
                raise ValueError('Invalid key-to-path mapping')
            states = payload['directory_state']
            if not states or [s['path'] for s in states] != identity['directories']:
                raise ValueError('Directory state does not cover index identity')
            stale = False
            for state in states:
                try:
                    directory = Path(state['path'])
                    stat = directory.stat()
                    stale |= not directory.is_dir() or stat.st_mtime_ns != state['mtime_ns'] or stat.st_ino != state['inode']
                except OSError:
                    stale = True
            if stale:
                counts['stale'] += 1
                continue
        except (OSError, ValueError, KeyError, TypeError):
            counts['invalid'] += 1
            continue
        # Use the training reader's exact lock. Never wait for or overwrite an
        # index another rank is currently building in a running experiment.
        with target.with_suffix('.lock').open('a+') as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                counts['busy'] += 1
                continue
            if target.exists():
                counts['existing'] += 1
                continue
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=destination, prefix=target.name + '.reuse.', delete=False) as handle:
                    temporary = Path(handle.name)
                    handle.write(content)
                os.replace(temporary, target)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            counts['copied'] += 1
            report['copied_files'].append(path.name)
    print(f'[dataset-index-reuse] destination={destination} {json.dumps(counts)}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = reuse_sidecar_indices(args.cache_dir, args.source)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
