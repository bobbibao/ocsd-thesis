"""Rebuild the six locked H4 scene inputs in a NEW directory, without inference.

python tools/build_heldout_v4.py --cache /tmp/h4-official --out /tmp/h4-reproduction
diff -r assets/heldout_v4 /tmp/h4-reproduction
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.parse import quote

import cv2
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ocsd.data import COMPLEXITIES, QD_CLASSES, build_quickdraw_scenes

LOCK = ROOT / 'assets/heldout_v4'
BUCKET = 'https://storage.googleapis.com/quickdraw_dataset/full/simplified/'
BYTE_LIMIT = 12 * 1024 * 1024


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def source_file(cache, name):
    path = cache / (name + '.ndjson')
    if path.is_file():
        return path
    headers = {'Range': f'bytes=0-{BYTE_LIMIT - 1}', 'Accept-Encoding': 'identity'}
    with requests.get(BUCKET + quote(name) + '.ndjson', headers=headers,
                      stream=True, timeout=(15, 45)) as response:
        response.raise_for_status()
        if response.status_code == 206 and not response.headers['Content-Range'].startswith('bytes 0-'):
            raise ValueError(f'Server returned the wrong offset for {name}')
        data = bytearray()
        rows = 0
        for line in response.iter_lines(chunk_size=32768):
            if not line:
                continue
            if len(data) + len(line) + 1 > BYTE_LIMIT:
                raise ValueError(f'{name} exceeded request budget')
            data.extend(line + b'\n')
            rows += 1
            if rows == 6000:
                break
        if rows != 6000:
            raise ValueError(f'{name} has only {rows} rows in the request')
        path.write_bytes(data)
    return path


def scene_keys(objects):
    return [str(obj.get('qd_key') or obj['source']['key_id']) for obj in objects]


def historical_keys():
    inventory = {}
    for version in (1, 2, 3):
        scenes = sorted((ROOT / f'assets/heldout_v{version}/quickdraw').glob('*/scene.json'))
        if len(scenes) != 18:
            raise ValueError(f'Incomplete H{version} archive')
        inventory[f'H{version}'] = {key for scene in scenes for key in scene_keys(read(scene)['objects'])}
    dev = read(ROOT / 'assets/direct_dev_v1/scenes.json')['scenes']
    inventory['direct_dev_v1'] = {key for scene in dev for key in scene_keys(scene['objects'])}
    canary = read(ROOT / 'assets/direct_canary_v1/scene.json')
    inventory['direct_canary_v1'] = set(scene_keys(canary['objects']))
    paper = read(LOCK / 'known_paper_keys.json')['known_scenes']
    inventory['available_original_paper_scene_json'] = {key for keys in paper.values() for key in keys}
    return inventory


def prepare_pool(cache, folder):
    folder.mkdir()
    prefix_keys, indexed, source_hashes = set(), {}, {}
    for name in QD_CLASSES:
        data = source_file(cache, name).read_bytes()
        rows = data.splitlines(keepends=True)
        if len(rows) != 6000 or any(not line.endswith(b'\n') for line in rows):
            raise ValueError(f'{name} cache must contain exactly 6000 LF-terminated rows')
        for index, line in enumerate(rows, 1):
            record = json.loads(line)
            if record['word'] != name or not record['drawing']:
                raise ValueError(f'Invalid source in {name}, row {index}')
            key = str(record['key_id'])
            if index <= 3000:
                prefix_keys.add(key)
            else:
                if key in indexed:
                    raise ValueError(f'Duplicate drawing key in candidate pool: {key}')
                indexed[key] = (name, index)
        later = b''.join(rows[3000:])
        (folder / (name + '.ndjson')).write_bytes(later)
        source_hashes[name] = {'rows_1_6000_sha256': sha(data), 'rows_3001_6000_sha256': sha(later)}
    return prefix_keys, indexed, source_hashes


def generate(output, scratch, cache):
    protocol = read(LOCK / 'protocol.json')
    seed = protocol['scene_generation_seed']
    refs = historical_keys()
    prefix, index, hashes = prepare_pool(cache, scratch / 'pool')
    known = set.union(prefix, *refs.values())
    sids = {f'qd_8p_{cx}_{i:03}' for cx in COMPLEXITIES for i in range(protocol['per_cell'])}
    chosen, object_count = set(), 0
    for offset in range(20):
        scene_root = scratch / f'draw_{offset}'
        build_quickdraw_scenes(str(scratch / 'pool'), str(scene_root), per_cell=2, seed=seed + offset)
        for sid in sorted(sids - chosen):
            scene = scene_root / sid
            meta = read(scene / 'scene.json')
            keys = scene_keys(meta['objects'])
            if len(set(keys)) != len(keys) or known.intersection(keys):
                continue
            for obj, key in zip(meta['objects'], keys):
                cls, row = index[key]
                if QD_CLASSES[cls] != obj['cls']:
                    raise ValueError(f'Wrong class for {sid}, {key}')
                obj['qd_source_class'], obj['qd_source_row_1based'] = cls, row
            meta.update(sid='h4_' + sid, heldout_set='heldout_v4', source_build={
                'seed': seed + offset, 'original_sid': sid, 'source_rows_1based_inclusive': [3001, 6000]})
            dst = output / 'quickdraw' / meta['sid']
            shutil.copytree(scene, dst)
            write(dst / 'scene.json', meta)
            chosen.add(sid)
            known.update(keys)
            object_count += len(keys)
        if chosen == sids:
            break
    if chosen != sids:
        raise ValueError('Could not fill the six disjoint H4 cells')
    for name in ('protocol.json', 'known_paper_keys.json'):
        shutil.copyfile(LOCK / name, output / name)
    files = {p.relative_to(output).as_posix(): sha(p.read_bytes())
             for p in sorted((output / 'quickdraw').rglob('*')) if p.is_file()}
    write(output / 'manifest.json', files)
    write(output / 'source_lock.json', {
        'generator': 'ocsd.data.build_quickdraw_scenes', 'source_url_template': BUCKET + '{class}.ndjson',
        'source_bytes': 'Per-class hashes over original nonempty NDJSON rows, each terminated by LF.',
        'sources_by_class': hashes, 'source_prefix_unique_keys': len(prefix),
        'keys_in_eligible_range': len(index), 'checked_historical_unique_keys': {k: len(v) for k, v in refs.items()},
        'h4_unique_keys': object_count, 'scene_manifest_sha256': sha((output / 'manifest.json').read_bytes()),
        'protocol_sha256': sha((output / 'protocol.json').read_bytes()),
        'known_paper_keys_sha256': sha((output / 'known_paper_keys.json').read_bytes()),
        'paper_coverage': '36 original scene metadata files available, including 9 of 18 dense paper scenes. All 28 first-3000 source pools additionally excluded by key.',
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path, help='Cache for first 6000 official rows per class')
    parser.add_argument('--out', required=True, type=Path, help='New output directory')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Output already exists. Choose a fresh directory.')
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        scratch = Path(tmp)
        output = scratch / 'h4'
        output.mkdir()
        generate(output, scratch, args.cache)
        locked = LOCK / 'source_lock.json'
        if locked.exists() and read(locked) != read(output / 'source_lock.json'):
            raise ValueError('Generated inputs or source data differ from the frozen H4 lock')
        output.rename(args.out)
    print(f'Six locked scenes in {args.out}')


if __name__ == '__main__':
    main()
