"""Reproduce frozen H5 QuickDraw input sketches, without loading a generative model or evaluator.

python -m tools.build_heldout_v5 --cache /tmp/h5-official --out /tmp/h5-reproduction
An optional --prefix-cache points at the 6,000-row H4 cache to avoid refetching it.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import quote
from zipfile import ZipFile

import cv2
import requests

from tools.build_heldout_v4 import (BUCKET, ROOT, QD_CLASSES, build_quickdraw_scenes,
                                    historical_keys, read, scene_keys, sha, write)
from ocsd.provenance import digest
import json

H4 = ROOT / 'assets/heldout_v4'
FROZEN = ROOT / 'assets/heldout_v5'
SCENE_SEED = 20261205
PREFIX, END = 6000, 9000
PER_COMPLEXITY = 4
COMPLEXITIES = ('simple', 'medium', 'complex')
PROTOCOL = {
    'study': 'OCSD SD1.5 + ControlNet dense confirmation after H4',
    'scene_generation_seed': SCENE_SEED, 'per_complexity': PER_COMPLEXITY,
    'complexities': list(COMPLEXITIES), 'source_rows_1based_inclusive': [PREFIX+1, END],
    'generator': 'ocsd.data.build_quickdraw_scenes / qd-v2 with default size and duplicate-class probability',
    'scene_count': 12, 'objects_per_scene': [8,9,10], 'inference_seeds': [0,1],
    'selection': 'For each dense scene ID, take the first generated layout with globally distinct source keys, visiting IDs lexicographically. Exclude H1–H4, direct dev/canary, available original paper metadata, all 18 original dense comparison scenes, and the first 6000 official records of all 28 classes. Retry an unfilled ID with consecutive seed offsets, at most 20. No visual, generator-output or detector-based exclusions.',
    'design': 'H5 is reserved after H4 was observed. Lock one candidate and the paired reference, inference configuration, exact code and model revisions before opening any H5 generation or detector results. Run both methods on all 12 layouts with seeds 0 and 1. Keep H5 out of tuning.',
    'metric': 'External full-image OWLv2, official paper revision cfd3195ba4ea9592eec887ded089f4c08eff231d, scene-class queries, threshold 0.30, same-class NMS 0.50 and Hungarian IoU 0.10. OPR is matched/requested per image, averaged over seeds then equally over scenes.',
    'evaluation': 'Report all 24 paired observations, all 12 scene-level paired differences, matched/requested counts, slot-level gains and losses, split by complexity, and paired 95% bootstrap intervals over whole scenes with seeds kept together. Use unrounded scores. Promote to the original dense benchmark only if the candidate OPR is strictly above 0.80 and the paired difference from the frozen reference is positive. Compare ranking only on the shared 18-scene original benchmark.',
    'attribution': read(H4 / 'protocol.json')['attribution'],
}


def fetch_source(cache, prefix_cache, name, prefix_hash):
    """Retrieve exactly the required LF-terminated original records and a verifiable H4 prefix."""
    target = cache / (name + '.ndjson')
    if target.exists():
        return
    prefix = b''
    if prefix_cache and (prefix_cache / target.name).is_file():
        prefix = (prefix_cache / target.name).read_bytes()
        if sha(prefix) != prefix_hash:
            raise ValueError(f'{name}: stale H4 prefix')
    start = len(prefix)
    limit = 20 * 1024 * 1024
    headers = {'Range': f'bytes={start}-{start+limit-1}', 'Accept-Encoding': 'identity'}
    with requests.get(BUCKET + quote(name) + '.ndjson', headers=headers, timeout=(15,60), stream=True) as response:
        response.raise_for_status()
        if response.status_code == 206:
            if not response.headers['Content-Range'].startswith(f'bytes {start}-'):
                raise ValueError(f'{name}: incorrect range from QuickDraw')
        else:
            # A full response starts at row 1 even if a byte range was requested.
            prefix = b''
        count = END - PREFIX if prefix else END
        rows = bytearray(prefix)
        with_lines = 0
        for line in islice((v for v in response.iter_lines(chunk_size=32768) if v), count):
            rows.extend(line + b'\n')
            with_lines += 1
            if len(rows) - len(prefix) > limit:
                raise ValueError(f'{name}: exceeded source transfer budget')
    if with_lines != count or sha(b''.join(rows.splitlines(keepends=True)[:PREFIX])) != prefix_hash:
        raise ValueError(f'{name}: incomplete or inconsistent official source')
    temporary = target.with_suffix('.part')
    temporary.write_bytes(rows)
    temporary.replace(target)


def reference_inventory():
    known = historical_keys()
    h4 = sorted((H4/'quickdraw').glob('*/scene.json'))
    if len(h4) != 6:
        raise ValueError('Incomplete H4 inventory')
    known['H4'] = {key for p in h4 for key in scene_keys(read(p)['objects'])}
    refs = read(ROOT/'assets/dense_sd15_v1/provenance.json')
    expected_sid = set(refs['scenes'])
    if len(expected_sid) != 18:
        raise ValueError('Dense paper roster changed')
    package = ROOT/'assets/dense_sd15_v1/paper_inputs.zip'
    paper_keys = set()
    with ZipFile(package) as z:
        metadata = sorted(f for f in z.namelist() if f.endswith('/scene.json'))
        manifest = json.loads(z.read('dataset_manifest.json'))
        if digest(manifest) != refs['paper_dataset_id'] or {f.split('/')[0] for f in metadata} != expected_sid:
            raise ValueError('Original dense panel identity differs')
        for f in metadata:
            data = z.read(f)
            if sha(data) != manifest['benchmarks_v2/quickdraw/' + f]:
                raise ValueError(f'Invalid original paper metadata {f}')
            paper_keys.update(scene_keys(json.loads(data)['objects']))
    known['original_dense_paper_all_18'] = paper_keys
    return known


def source_pool(cache, prefix_cache, pool):
    pool.mkdir()
    prefix_lock = read(H4/'source_lock.json')['sources_by_class']
    with ThreadPoolExecutor(max_workers=3) as queue:
        list(queue.map(lambda name: fetch_source(cache,prefix_cache,name,prefix_lock[name]['rows_1_6000_sha256']), QD_CLASSES))
    earlier, index, locks = set(), {}, {}
    for name in QD_CLASSES:
        lines = (cache / (name+'.ndjson')).read_bytes().splitlines(keepends=True)
        start = b''.join(lines[:PREFIX])
        block = b''.join(lines[PREFIX:])
        if (len(lines) != END or any(not line.endswith(b'\n') for line in lines)
                or sha(start) != prefix_lock[name]['rows_1_6000_sha256']):
            raise ValueError(f'{name}: source range differs from expected H4 prefix or H5 range')
        for row, line in enumerate(lines,1):
            record = json.loads(line)
            if record['word'] != name or not record['drawing']:
                raise ValueError(f'{name}: wrong class or empty source at row {row}')
            key = str(record['key_id'])
            if row <= PREFIX:
                earlier.add(key)
            elif key in index:
                raise ValueError(f'Repeated new source identifier {key}')
            else:
                index[key] = name,row
        locks[name] = {'rows_1_6000_sha256':sha(start), 'rows_6001_9000_sha256':sha(block)}
        (pool/(name+'.ndjson')).write_bytes(block)
    if earlier.intersection(index):
        raise ValueError('Official page ranges share a drawing key')
    return earlier,index,locks


def generate(staging, cache, prefix_cache, scratch):
    pool = scratch/'pool'
    earlier, index, source_hashes = source_pool(cache, prefix_cache, pool)
    references = reference_inventory()
    historical = earlier.union(*references.values())
    selected = set()
    remaining = {f'qd_8p_{cx}_{i:03}' for cx in COMPLEXITIES for i in range(PER_COMPLEXITY)}
    for offset in range(20):
        root = scratch/f'draw_{offset}'
        build_quickdraw_scenes(str(pool),str(root),per_cell=PER_COMPLEXITY,seed=SCENE_SEED+offset)
        for sid in sorted(remaining.copy()):
            source = root/sid
            scene = read(source/'scene.json')
            keys = scene_keys(scene['objects'])
            if len(keys) != len(set(keys)) or historical.intersection(keys) or selected.intersection(keys):
                continue
            for obj,key in zip(scene['objects'],keys):
                name,row = index[key]
                if QD_CLASSES[name] != obj['cls']:
                    raise ValueError(f'{sid}: class mismatch for {key}')
                obj.update(qd_source_class=name, qd_source_row_1based=row)
            selected.update(keys)
            remaining.remove(sid)
            scene.update(sid='h5_'+sid, heldout_set='heldout_v5', source_build={
                'seed':SCENE_SEED+offset, 'original_sid':sid, 'source_rows_1based_inclusive':[PREFIX+1,END]})
            out = staging/'quickdraw'/scene['sid']
            shutil.copytree(source,out)
            write(out/'scene.json',scene)
        if not remaining:
            break
    if remaining:
        raise ValueError(f'Could not fill disjoint IDs: {sorted(remaining)}')
    write(staging/'protocol.json',PROTOCOL)
    manifest = {p.relative_to(staging).as_posix(): sha(p.read_bytes())
                for p in sorted((staging/'quickdraw').rglob('*')) if p.is_file()}
    write(staging/'manifest.json',manifest)
    write(staging/'source_lock.json',{
        'source_url_template': BUCKET+'{class}.ndjson', 'sources_by_class':source_hashes,
        'historical_unique_keys':{name:len(keys) for name,keys in references.items()},
        'historical_overlap':{name:len(selected.intersection(keys)) for name,keys in references.items()},
        'excluded_source_prefix_unique_keys':len(earlier), 'prefix_overlap':len(selected.intersection(earlier)),
        'eligible_unique_keys':len(index), 'h5_unique_keys':len(selected),
        'dataset_manifest_sha256':sha((staging/'manifest.json').read_bytes()),
        'protocol_sha256':sha((staging/'protocol.json').read_bytes()),
        'generator_file_sha256':sha((ROOT/'ocsd/data.py').read_bytes()),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--prefix-cache',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output directory.')
    args.cache.mkdir(parents=True,exist_ok=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=args.out.parent) as t:
        scratch = Path(t)
        staging = scratch/'h5'
        staging.mkdir()
        generate(staging,args.cache,args.prefix_cache,scratch)
        if (FROZEN/'source_lock.json').exists() and read(FROZEN/'source_lock.json') != read(staging/'source_lock.json'):
            raise ValueError('Reproduction differs from frozen H5 inputs or provenance')
        staging.rename(args.out)
    print(f'12 locked H5 input sketches in {args.out}')


if __name__ == '__main__':
    main()
