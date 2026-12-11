"""Build and verify H8 input sketches from QuickDraw rows 15001..18000 without loading any model or detector.

python -m tools.build_heldout_v8 --prefix-cache /tmp/h7-source --cache /tmp/h8-source --out assets/heldout_v8
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import cv2
import requests

from tools import build_heldout_v5 as h5
from tools import build_heldout_v7 as h7

ROOT = h5.ROOT
H7_DIR = h7.DEST
DEST = ROOT / 'assets/heldout_v8'
FIRST, LAST = 15001, 18000
PER_COMPLEXITY = 4
SEED = 20261211

PROTOCOL = {
    **h7.PROTOCOL,
    'study': 'OCSD SD1.5 + ControlNet v18 horizon-grounded natural zero-clone dense confirmation after H7',
    'source_rows_1based_inclusive': [FIRST, LAST],
    'scene_generation_seed': SEED,
    'selection': (
        'Use the first eligible qd-v2 sample for each of the 12 dense scene IDs, visiting IDs in sorted order. '
        'Require unique drawing IDs within and across H8. Exclude all keys in the first 15000 source rows per '
        'class, H1 through H7, direct development and canary, and the 72 original benchmark layouts. '
        'Retry unfilled IDs with consecutive seed offsets up to 19. Selection uses source IDs alone.'
    ),
    'design': (
        'H8 is reserved after H7 (95.43%) and OCSD v17 paper (92.11%) were observed. Freeze one candidate '
        '(OCSD v18 grounded natural zero-clone), its single-proposal reference comparator, source code, seeds, '
        'model revisions, structural + naturalness metrics, and promotion rules (>88% OPR and 0% clone rate) '
        'before generation. Run on every H8 layout. Score sealed full images with external OWLv2 once.'
    ),
}


def validate_h7_prefix(lines, locks):
    if (h5.sha(b''.join(lines[:12000])) != locks['rows_1_12000_sha256']
            or h5.sha(b''.join(lines[12000:15000])) != locks['rows_12001_15000_sha256']):
        raise ValueError('QuickDraw prefix differs from recorded H7 bytes')


def fetch_official(cache, prefix_cache, name, locks):
    filename = name + '.ndjson'
    target = cache / filename
    if target.is_file():
        return
    prefix = b''
    if prefix_cache is not None and (prefix_cache / filename).is_file():
        prefix = (prefix_cache / filename).read_bytes()
        lines = prefix.splitlines(keepends=True)
        if len(lines) != FIRST - 1:
            raise ValueError(f'{name}: invalid H7 prefix length ({len(lines)})')
        validate_h7_prefix(lines, locks)
    start = len(prefix)
    headers = {'Range': f'bytes={start}-{start + 32 * 1024 * 1024 - 1}', 'Accept-Encoding': 'identity'}
    with requests.get(h5.BUCKET + quote(name) + '.ndjson', headers=headers, timeout=(15, 90), stream=True) as response:
        response.raise_for_status()
        if response.status_code == 206:
            if not response.headers['Content-Range'].startswith(f'bytes {start}-'):
                raise ValueError(f'{name}: wrong range response')
        else:
            prefix = b''
        required = LAST - (FIRST - 1) if prefix else LAST
        lines = list(islice((line + b'\n' for line in response.iter_lines(32768) if line), required))
        if len(lines) != required:
            raise ValueError(f'{name}: incomplete response ({len(lines)}/{required})')
    partial = target.with_suffix('.partial')
    partial.write_bytes(prefix + b''.join(lines))
    partial.replace(target)


def source_pool(cache, prefix_cache, out):
    old_lock = h5.read(H7_DIR / 'source_lock.json')['sources_by_class']
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda name: fetch_official(cache, prefix_cache, name, old_lock[name]), h5.QD_CLASSES))
    out.mkdir()
    prefix, eligible, hashes = set(), {}, {}
    for name in h5.QD_CLASSES:
        lines = (cache / (name + '.ndjson')).read_bytes().splitlines(keepends=True)
        if len(lines) != LAST or any(not line.endswith(b'\n') for line in lines):
            raise ValueError(f'{name}: expected exactly {LAST} LF-terminated records')
        validate_h7_prefix(lines, old_lock[name])
        block = b''.join(lines[FIRST - 1:])
        hashes[name] = {
            'rows_1_12000_sha256': old_lock[name]['rows_1_12000_sha256'],
            'rows_12001_15000_sha256': old_lock[name]['rows_12001_15000_sha256'],
            'rows_1_15000_sha256': h5.sha(b''.join(lines[:FIRST - 1])),
            'rows_15001_18000_sha256': h5.sha(block),
        }
        (out / (name + '.ndjson')).write_bytes(block)
        for idx, line in enumerate(lines, 1):
            obj = json.loads(line)
            key = str(obj['key_id'])
            if obj['word'] != name or not obj['drawing'] or key in prefix or key in eligible:
                raise ValueError(f'{name}: invalid or repeated source ID at record {idx}')
            if idx < FIRST:
                prefix.add(key)
            else:
                eligible[key] = name, idx
    return prefix, eligible, hashes


def generate(staging, scratch, cache, prefix_cache):
    prefix, eligible, source_hashes = source_pool(cache, prefix_cache, scratch / 'pool')
    known = h5.reference_inventory()
    for tag, folder in (('H5', h5.FROZEN), ('H6', h7.H6_DIR), ('H7', H7_DIR)):
        paths = sorted((folder / 'quickdraw').glob('*/scene.json'))
        if len(paths) != 12:
            raise ValueError(f'Incomplete {tag} layouts')
        known[tag] = {key for path in paths for key in h5.scene_keys(h5.read(path)['objects'])}
    known['original_paper_all_72'] = h7.paper_inventory(staging)
    excluded = prefix.union(*known.values())
    ids = {f'qd_8p_{cx}_{i:03}' for cx in h5.COMPLEXITIES for i in range(PER_COMPLEXITY)}
    selected = set()
    for offset in range(20):
        draw = scratch / f'draw_{offset}'
        h5.build_quickdraw_scenes(str(scratch / 'pool'), str(draw), per_cell=PER_COMPLEXITY, seed=SEED + offset)
        for sid in sorted(ids.copy()):
            src = draw / sid
            scene = h5.read(src / 'scene.json')
            keys = h5.scene_keys(scene['objects'])
            if len(set(keys)) != len(keys) or excluded.intersection(keys) or selected.intersection(keys):
                continue
            for obj, key in zip(scene['objects'], keys, strict=True):
                name, idx = eligible[key]
                if h5.QD_CLASSES[name] != obj['cls']:
                    raise ValueError(f'{sid}: source class disagrees')
                obj.update(qd_source_class=name, qd_source_row_1based=idx)
            scene.update(
                sid='h8_' + sid,
                heldout_set='heldout_v8',
                source_build={
                    'seed': SEED + offset,
                    'original_sid': sid,
                    'source_rows_1based_inclusive': [FIRST, LAST],
                },
            )
            dest = staging / 'quickdraw' / scene['sid']
            shutil.copytree(src, dest)
            h5.write(dest / 'scene.json', scene)
            selected.update(keys)
            ids.remove(sid)
        if not ids:
            break
    if ids:
        raise ValueError(f'Could not fill disjoint IDs: {sorted(ids)}')
    manifest = {
        p.relative_to(staging).as_posix(): h5.sha(p.read_bytes())
        for p in sorted((staging / 'quickdraw').rglob('*')) if p.is_file()
    }
    h5.write(staging / 'manifest.json', manifest)
    h5.write(staging / 'protocol.json', PROTOCOL)
    h5.write(staging / 'source_lock.json', {
        'source_url_template': h5.BUCKET + '{class}.ndjson',
        'sources_by_class': source_hashes,
        'historical_unique_keys': {name: len(keys) for name, keys in known.items()},
        'historical_overlap': {name: len(selected.intersection(keys)) for name, keys in known.items()},
        'excluded_source_prefix_unique_keys': len(prefix),
        'prefix_overlap': len(selected.intersection(prefix)),
        'eligible_unique_keys': len(eligible),
        'h8_unique_keys': len(selected),
        'dataset_manifest_sha256': h5.sha((staging / 'manifest.json').read_bytes()),
        'protocol_sha256': h5.sha((staging / 'protocol.json').read_bytes()),
        'original_paper_metadata_sha256': h5.sha((staging / 'paper_metadata.zip').read_bytes()),
        'generator_file_sha256': h5.sha((ROOT / 'ocsd/data.py').read_bytes()),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--prefix-cache', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a fresh output directory')
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=args.out.parent) as work:
        scratch = Path(work)
        staging = scratch / 'h8'
        staging.mkdir()
        generate(staging, scratch, args.cache, args.prefix_cache)
        if (DEST / 'source_lock.json').exists() and h5.read(DEST / 'source_lock.json') != h5.read(staging / 'source_lock.json'):
            raise ValueError('Reproduction differs from frozen H8 inputs or sources')
        staging.rename(args.out)
    print(f'12 H8 input layouts at {args.out}')


if __name__ == '__main__':
    main()
