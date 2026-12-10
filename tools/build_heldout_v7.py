"""Build and verify H7 input sketches from QuickDraw rows 12001..15000 without loading any model or detector.

python -m tools.build_heldout_v7 --cache /tmp/h7-source --out assets/heldout_v7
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

from ocsd.provenance import digest
from tools import build_heldout_v5 as h5
from tools import build_heldout_v6 as h6

ROOT = h5.ROOT
H6_DIR = h6.DEST
DEST = ROOT / 'assets/heldout_v7'
FIRST, LAST = 12001, 15000
PER_COMPLEXITY = 4
SEED = 20261210

PROTOCOL = {
    **h6.PROTOCOL,
    'study': 'OCSD SD1.5 + ControlNet v17 sketch-harmonized dense confirmation after H6',
    'source_rows_1based_inclusive': [FIRST, LAST],
    'scene_generation_seed': SEED,
    'selection': (
        'Use the first eligible qd-v2 sample for each of the 12 dense scene IDs, visiting IDs in sorted order. '
        'Require unique drawing IDs within and across H7. Exclude all keys in the first 12000 source rows per '
        'class, H1 through H6, direct development and canary, and the 72 original benchmark layouts. '
        'Retry unfilled IDs with consecutive seed offsets up to 19. Selection uses source IDs alone.'
    ),
    'design': (
        'H7 is reserved after H6 and Clean-Plate v1 were observed. Freeze one candidate (OCSD v17 sketch-harmonized), '
        'its single-proposal reference comparator, source code, seeds, model revisions, metric and promotion rules '
        'before generation. Run on every H7 layout. Score sealed full images with external OWLv2 once.'
    ),
}


def validate_h6_prefix(lines, locks):
    if (h5.sha(b''.join(lines[:9000])) != locks['rows_1_9000_sha256']
            or h5.sha(b''.join(lines[9000:12000])) != locks['rows_9001_12000_sha256']):
        raise ValueError('QuickDraw prefix differs from recorded H6 bytes')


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
            raise ValueError(f'{name}: invalid H6 prefix length')
        validate_h6_prefix(lines, locks)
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
    old_lock = h5.read(H6_DIR / 'source_lock.json')['sources_by_class']
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda name: fetch_official(cache, prefix_cache, name, old_lock[name]), h5.QD_CLASSES))
    out.mkdir()
    prefix, eligible, hashes = set(), {}, {}
    for name in h5.QD_CLASSES:
        lines = (cache / (name + '.ndjson')).read_bytes().splitlines(keepends=True)
        if len(lines) != LAST or any(not line.endswith(b'\n') for line in lines):
            raise ValueError(f'{name}: expected exactly {LAST} LF-terminated records')
        validate_h6_prefix(lines, old_lock[name])
        block = b''.join(lines[FIRST - 1:])
        hashes[name] = {
            'rows_1_9000_sha256': old_lock[name]['rows_1_9000_sha256'],
            'rows_9001_12000_sha256': old_lock[name]['rows_9001_12000_sha256'],
            'rows_1_12000_sha256': h5.sha(b''.join(lines[:FIRST - 1])),
            'rows_12001_15000_sha256': h5.sha(block),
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


def paper_inventory(out):
    ref = h5.read(ROOT / 'assets/dense_sd15_v1/provenance.json')
    with ZipFile(ROOT / 'assets/dense_sd15_v1/paper_inputs.zip') as z:
        expected = json.loads(z.read('dataset_manifest.json'))
    if digest(expected) != ref['paper_dataset_id']:
        raise ValueError('Original paper input identity changed')
    metas = {Path(name).parent.name: value for name, value in expected.items() if name.endswith('/scene.json')}
    if set(metas) != set(h5.read(ROOT / ref['expected_scene_manifest'])['scenes']) or len(metas) != 72:
        raise ValueError('Expected 72 original paper layouts')
    with ZipFile(H6_DIR / 'paper_metadata.zip') as z:
        rows = {sid: z.read(sid + '/scene.json') for sid in metas}
    keys = set()
    with ZipFile(out / 'paper_metadata.zip', 'w') as z:
        for sid, data in sorted(rows.items()):
            if h5.sha(data) != metas[sid]:
                raise ValueError(f'Original scene definition changed for {sid}')
            keys.update(h5.scene_keys(json.loads(data)['objects']))
            z.writestr(ZipInfo(sid + '/scene.json'), data, compress_type=ZIP_DEFLATED)
    return keys


def generate(staging, scratch, cache, prefix_cache):
    prefix, eligible, source_hashes = source_pool(cache, prefix_cache, scratch / 'pool')
    known = h5.reference_inventory()
    for tag, folder in (('H5', h5.FROZEN), ('H6', H6_DIR)):
        paths = sorted((folder / 'quickdraw').glob('*/scene.json'))
        if len(paths) != 12:
            raise ValueError(f'Incomplete {tag} layouts')
        known[tag] = {key for path in paths for key in h5.scene_keys(h5.read(path)['objects'])}
    known['original_paper_all_72'] = paper_inventory(staging)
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
                sid='h7_' + sid,
                heldout_set='heldout_v7',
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
        'h7_unique_keys': len(selected),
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
        staging = scratch / 'h7'
        staging.mkdir()
        generate(staging, scratch, args.cache, args.prefix_cache)
        if (DEST / 'source_lock.json').exists() and h5.read(DEST / 'source_lock.json') != h5.read(staging / 'source_lock.json'):
            raise ValueError('Reproduction differs from frozen H7 inputs or sources')
        staging.rename(args.out)
    print(f'12 H7 input layouts at {args.out}')


if __name__ == '__main__':
    main()
