"""Run the frozen clean-background M5 refinement on archived Colab-16 H6 and paper winners."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch

from ocsd.data import load_scene
from ocsd.provenance import atomic_json, file_hash
from reports.m5_canonical_dev import run as canonical_run
from reports.m5_peer_dev import run as ref
from reports.m5_routing_dev import repair as metric
from reports.m5_studio_dev.run import PATHS
from tools import canonical_library as library, canonical_plate as plate, canonical_repair as repair, ocsd_refinement_replay as replay

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV = ROOT / 'reports/m5_plate_dev'
CACHE = canonical_run.CACHE


def bind_lock():
    dev_lock = ref.read(DEV / 'lock.json')
    dev_score = ref.read(DEV / 'score.json')
    if not dev_score.get('passed'):
        raise ValueError('H2 plate development gate did not pass')
    if (file_hash(DEV / 'lock.json') != dev_score['lock_sha256']
            or file_hash(DEV / 'manifest.json') != dev_score['manifest_sha256']):
        raise ValueError('H2 plate development provenance mismatch')
    for rel, expected in dev_lock['code'].items():
        if file_hash(ROOT / rel) != expected:
            raise ValueError(f'Frozen plate development code changed: {rel}')
    spec = dict(
        method='OCSD SD1.5 + ControlNet; M2 exact-phrase canonical fallback library; M5 joint Telea clean-plate prefix refinement over top-four routed slots on sealed Colab-16 two-render winners.',
        selection='Frozen from H2 development winner reports/m5_plate_dev (88.66%, 46/52, +2 gained, 0 lost). Confirm once on all 24 Colab-16 H6 pairs via tools/ocsd_refinement_replay.py. Open the 18 original paper scenes (36 pairs) only if H6 exceeds 80% OPR and achieves strictly positive paired gain over Colab-16.',
        dev_lock_sha256=file_hash(DEV / 'lock.json'),
        dev_manifest_sha256=file_hash(DEV / 'manifest.json'),
        dev_score_sha256=file_hash(DEV / 'score.json'),
        library_configuration=library.LOCK,
        checkpoints=ref.WEIGHTS,
        code={
            str(Path(p).relative_to(ROOT)): file_hash(p)
            for p in (
                __file__,
                plate.__file__,
                repair.__file__,
                plate.grounded_rank.__file__,
                library.__file__,
                replay.__file__,
            )
        },
        colab16_audit_sha256=replay.AUDIT_SHA,
        colab16_cpu_sha256=replay.CPU_SHA,
    )
    lock_path = HERE / 'lock.json'
    ref.bind(lock_path, spec)
    return lock_path


def run(stage, action):
    lock_path = bind_lock()
    lock_sha = file_hash(lock_path)
    if action == 'lock':
        print('locked', lock_sha, flush=True)
        return
    if stage == 'paper':
        h6_report = HERE / 'h6/report.json'
        if not h6_report.is_file() or not ref.read(h6_report).get('passed'):
            raise ValueError('Paper stage requires passing H6 confirmation report first')
    target = HERE / stage
    target.mkdir(parents=True, exist_ok=True)
    cases = canonical_run.inputs(stage)
    vis = SimpleNamespace(
        gdino=ref.model(PATHS, 'gdino', 'cpu'),
        clip=ref.model(PATHS, 'clip', 'cpu'),
    )
    if action == 'route':
        plans = []
        req = {}
        for sid, k, scene_path, im_path, sha in cases:
            if file_hash(im_path) != sha:
                raise ValueError(f'Input image changed: {im_path}')
            scene = load_scene(str(scene_path))
            plan = repair.route(vis, scene, ref.image(im_path))
            plans.append(dict(sid=sid, seed=k, source=sha, **plan))
            for slot in plan['slots']:
                obj = scene.objects[slot]
                req[(obj.cls, obj.phrase)] = dict(cls=obj.cls, phrase=obj.phrase)
            print('route', stage, sid, k, plan['slots'], flush=True)
        ref.bind(target / 'route.json', dict(stage=stage, lock_sha256=lock_sha, rows=plans))
        requests = [req[key] for key in sorted(req)]
        ref.bind(target / 'requests.json', requests)
        CACHE.mkdir(parents=True, exist_ok=True)
        atomic_json(CACHE / f'{stage}_requests.json', requests)
        print(stage, 'unique_requests', len(requests), flush=True)
        return

    route_doc = ref.read(target / 'route.json')
    if route_doc['stage'] != stage or route_doc['lock_sha256'] != lock_sha:
        raise ValueError('Routing lock mismatch')
    plans = route_doc['rows']
    if len(plans) != len(cases):
        raise ValueError('Incomplete routing table')

    def gallery(obj):
        for entry in library.read_entries(CACHE, obj.cls, obj.phrase):
            path = CACHE / entry['file']
            if file_hash(path) != entry['sha256']:
                raise ValueError(f'Changed canonical cutout: {path}')
            with Image.open(path) as im:
                yield entry, np.array(im.convert('RGBA'))

    rows = []
    for (sid, k, scene_path, im_path, sha), plan in zip(cases, plans, strict=True):
        if (sid, k, sha) != (plan['sid'], plan['seed'], plan['source']) or file_hash(im_path) != sha:
            raise ValueError(f'Input mismatch for {sid} seed {k}')
        outfile = target / 'finals' / f'{sid}_s{k}.png'
        stamp = outfile.with_suffix('.json')
        if not stamp.exists():
            scene = load_scene(str(scene_path))
            pixels, trace = plate.render(vis, scene, ref.image(im_path), plan, gallery)
            crc = metric.write_image(outfile, pixels)
            atomic_json(
                stamp,
                dict(
                    sid=sid,
                    seed=k,
                    source_file=str(im_path),
                    source_sha256=sha,
                    final_file=str(outfile.relative_to(target)),
                    final_sha256=crc,
                    lock_sha256=lock_sha,
                    trace=json.loads(json.dumps(trace)),
                ),
            )
        rec = ref.read(stamp)
        if (rec['lock_sha256'] != lock_sha or rec['source_sha256'] != sha
                or file_hash(outfile) != rec['final_sha256']):
            raise ValueError(f'Sealed final changed: {outfile}')
        rows.append(rec)
        print('render', stage, sid, k, 'prefix=', rec['trace']['chosen_prefix'], flush=True)
    ref.bind(target / 'manifest.json', dict(stage=stage, lock_sha256=lock_sha, rows=rows))
    print(stage, 'manifest_sha256', file_hash(target / 'manifest.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('h6', 'paper'))
    parser.add_argument('action', choices=('lock', 'route', 'render'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    run(args.stage, args.action)
