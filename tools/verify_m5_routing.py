"""Re-score the sealed H2 routing outputs using the locked full-scene OWLv2 endpoint."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import mean
from urllib.error import URLError
from urllib.request import urlopen
import time

import numpy as np
from PIL import Image
import torch

from ocsd import dense_study
from ocsd.config import AUX_MODELS
from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.provenance import MODEL_REVISIONS, atomic_json, file_hash
from ocsd.vision import OWLv2


ARMS = ('baseline', 'strict', 'clip_accept', 'always')
EXTRA_ARMS = ('four', 'redraw_two', 'redraw_four')
NODES = {'source', 'first', 'second_from_first', 'second_from_source'}
DATA_DIR = 'reports/m5_routing_dev'
OWL_REVISION = 'cfd3195ba4ea9592eec887ded089f4c08eff231d'
OWL_WEIGHTS = 'e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7'


def reader(revision, directory):
    if directory is not None:
        return lambda name: (directory/name).read_bytes()
    if not revision or not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError("Expected an immutable 40-character Git commit SHA")
    base = f'https://raw.githubusercontent.com/bobbibao/ocsd-thesis/{revision}/{DATA_DIR}/'

    def download(name):
        for attempt in range(3):
            try:
                with urlopen(base + name, timeout=60) as response:
                    return response.read()
            except (URLError, OSError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    return download


def checked_sha(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError("Invalid SHA-256 in the evidence manifest")
    return value


def key_by_case(data, expected):
    mapping = {}
    for row in data['cases']:
        key = row['sid'], row['seed']
        if type(row['seed']) is not int or key not in expected or key in mapping:
            raise ValueError(f"Unexpected or repeated H2 case {key}")
        mapping[key] = row
    if mapping.keys() != expected:
        raise ValueError("Missing H2 scene or seed")
    return mapping


def evidence_manifest(read, scenes):
    names = ('choices','repair_protocol','clip_accept_protocol','repair_decisions',
             'clip_accept_tree','clip_accept_decisions')
    records, hashes = {}, {}
    for name in names:
        blob = read(f'{name}.json')
        hashes[name] = hashlib.sha256(blob).hexdigest()
        records[name] = json.loads(blob)
    for name, protocol in [('repair_decisions','repair_protocol'), ('clip_accept_tree','clip_accept_protocol'),
                           ('clip_accept_decisions','clip_accept_protocol')]:
        if records[name]['protocol_sha256'] != hashes[protocol] or records[name]['choices_sha256'] != hashes['choices']:
            raise ValueError(f"Inconsistent protocol or routing choices for {name}")
    if records['clip_accept_decisions']['tree_sha256'] != hashes['clip_accept_tree']:
        raise ValueError("The CLIP decisions do not reference this image tree")
    expected = {(sid, seed) for sid in scenes for seed in dense_study.SEEDS}
    routes = key_by_case(records['choices'],expected)
    strict = key_by_case(records['repair_decisions'], expected)
    clip = key_by_case(records['clip_accept_decisions'], expected)
    tree = key_by_case(records['clip_accept_tree'], expected)
    panel = []
    for sid, seed in sorted(expected):
        key = sid, seed
        case = strict[key]
        selected = routes[key]['selected']
        if (not isinstance(selected,list) or len(selected)>2 or len(set(selected)) != len(selected)
                or any(type(i) is not int or not (0<=i<scenes[sid].n) for i in selected)
                or case['selected'] != selected or case['source_sha256'] != routes[key]['source_sha256']):
            raise ValueError(f'Invalid route for {key}')
        node = clip[key]['final_node']
        if node not in NODES or node not in tree[key]['nodes']:
            raise ValueError(f'Unexpected selected image for {key}')
        nodes = tree[key]['nodes']
        if nodes[node]['sha256'] != clip[key]['final_sha256']:
            raise ValueError(f'CLIP selection differs from stored image for {key}')
        stem = f'{sid}_s{seed}'
        refs = {
            'baseline':(f'clip_accept_states/{stem}_source.png',checked_sha(nodes['source']['sha256'])),
            'clip_accept':(f'clip_accept_states/{stem}_{node}.png',checked_sha(nodes[node]['sha256'])),
        }
        for arm in ('strict','always'):
            refs[arm] = f'finals/{arm}/{stem}.png',checked_sha(case[arm]['final_sha256'])
        panel.append((key,refs))
    return panel, hashes


def add_extended_panel(panel, read, hashes):
    """Join the final PNGs from each locked decision, before loading any evaluator outputs."""
    expected = {key for key, _ in panel}

    def record(name):
        blob = read(name)
        hashes[name] = hashlib.sha256(blob).hexdigest()
        return json.loads(blob)

    manifest = record('ranks34/final_manifest.json')
    choices = record('ranks34/decisions.json')
    if manifest['decisions_sha256'] != hashes['ranks34/decisions.json']:
        raise ValueError('Four-slot final manifest differs from its locked choices')
    four = key_by_case(manifest, expected)
    four_choices = key_by_case(choices, expected)
    for (sid, seed), refs in panel:
        case = four[sid, seed]
        name = f'finals/{sid}_s{seed}.png'
        if case['path'] != name or case['sha256'] != four_choices[sid, seed]['final_sha256']:
            raise ValueError(f'Four-slot image disagrees with its decision for {sid}/{seed}')
        refs['four'] = 'ranks34/' + name, checked_sha(case['sha256'])
    for path, base, arm in [('redraw', 'clip_accept', 'redraw_two'), ('redraw/four', 'four', 'redraw_four')]:
        route = record(path + '/route.json')
        decisions = record(path + '/decisions.json')
        if decisions['route_sha256'] != hashes[path + '/route.json']:
            raise ValueError(f'Incorrect redraw route for {arm}')
        indexed = key_by_case({'cases':decisions['rows']}, expected)
        sources = key_by_case(route, expected)
        for (sid, seed), refs in panel:
            case = indexed[sid, seed]
            name = f'finals/{sid}_s{seed}.png'
            source = sources[sid, seed]
            if (case['final'] != name or case['input_sha256'] != refs[base][1]
                    or (source['input_path'], source['sha256']) != refs[base]):
                raise ValueError(f'Redraw input or output identity differs for {arm}/{sid}/{seed}')
            refs[arm] = path + '/' + name, checked_sha(case['final_sha256'])


def add_alignment_panel(panel, read, hashes):
    expected = {key for key, _ in panel}
    evidence = {}
    for name in ('protocol', 'route', 'tree', 'decisions', 'final_manifest'):
        path = f'refit/{name}.json'
        blob = read(path)
        hashes[path] = hashlib.sha256(blob).hexdigest()
        evidence[name] = json.loads(blob)
    route, decisions, final = (evidence[name] for name in ('route', 'decisions', 'final_manifest'))
    source_decisions = 'redraw/four/decisions.json'
    if (evidence['protocol']['source_files'][source_decisions] != hashes[source_decisions]
            or route['protocol_sha256'] != hashes['refit/protocol.json']
            or decisions['protocol_sha256'] != hashes['refit/protocol.json']
            or decisions['route_sha256'] != hashes['refit/route.json']
            or decisions['tree_sha256'] != hashes['refit/tree.json']
            or final['decisions_sha256'] != hashes['refit/decisions.json']):
        raise ValueError('Alignment protocol, route or final decision changed')
    inputs, locked, finals = (key_by_case(doc, expected) for doc in (route, decisions, final))
    for key, refs in panel:
        sid, seed = key
        src, step, image = inputs[key], locked[key], finals[key]
        path = f'finals/{sid}_s{seed}.png'
        if ((src['input_path'], src['source_sha256']) != refs['redraw_four']
                or step['source_sha256'] != src['source_sha256']
                or image['path'] != path or image['sha256'] != step['final_sha256']
                or image['gdino_slots'] != step['gdino_slots']):
            raise ValueError(f'Alignment source or selected image differs for {sid}/{seed}')
        refs['refit'] = 'refit/' + path, checked_sha(image['sha256'])


def compare_recorded(read, rows, arms):
    """Access archived detector results only after full-image inference is finished."""
    files = [('repair_result', {'baseline':'baseline', 'strict':'strict', 'always':'always'}),
             ('clip_accept_result', {'clip_accept':'clip_accept'}),
             ('ranks34/result', {'four':'ranks34'}),
             ('redraw/result', {'redraw_two':'redraw'}),
             ('redraw/four/result', {'redraw_four':'redraw'}),
             ('refit/result', {'refit':'refit'})]
    expected = {(r['sid'], r['seed']) for r in rows}
    different = {arm: [] for arm in arms}
    hashes = {}
    for name, labels in files:
        active = set(labels).intersection(arms)
        if not active:
            continue
        path = name + '.json'
        blob = read(path)
        hashes[path] = hashlib.sha256(blob).hexdigest()
        recorded = key_by_case({'cases':json.loads(blob)['rows']}, expected)
        for r in rows:
            obs = recorded[r['sid'], r['seed']]
            if r['n'] != obs['n']:
                raise ValueError(f'Object count differs for {r["sid"]}/{r["seed"]}')
            for arm in active:
                old, new = obs[labels[arm]], r[arm]
                if old != new:
                    different[arm].append(dict(sid=r['sid'], seed=r['seed'], recorded=old, verified=new))
    return dict(archived_sha256=hashes, differences=different,
                compared_scene_seed_arms=len(expected)*len(arms), all_slots_match=not any(different.values()))


def score(scenes, panel, read, model, arms=ARMS):
    rows = []
    for (sid, seed), refs in panel:
        scene = scenes[sid]
        row = dict(sid=sid, seed=seed, n=scene.n)
        cache = {}
        checked_paths = {}
        for arm in arms:
            path, sha = refs[arm]
            if path in checked_paths:
                if checked_paths[path] != sha:
                    raise ValueError(f'Conflicting image hashes for {path}')
            else:
                data = read(path)
                if hashlib.sha256(data).hexdigest() != sha:
                    raise ValueError(f'Image differs from its pinned manifest: {path}')
                checked_paths[path] = sha
                if sha not in cache:
                    with Image.open(io.BytesIO(data)) as image:
                        if (image.format, image.mode, image.size) != ('PNG','RGB',(512,512)):
                            raise ValueError(f'Expected 512 × 512 RGB PNG: {path}')
                        rgb = np.array(image)
                    detections = model(rgb, [o.cls for o in scene.objects], thr=.30)
                    matched = consistency(scene, detections, .10)['matched']
                    cache[sha] = [i for i,(j,_) in enumerate(matched) if j>=0]
            row[arm] = cache[sha]
        rows.append(row)
        print(f'{sid} · seed {seed}', flush=True)
    return rows


def summarize(rows, arms=ARMS):
    metrics = {}
    for arm in arms:
        groups = defaultdict(list)
        raw = gains = losses = 0
        for row in rows:
            found,old = set(row[arm]),set(row['baseline'])
            groups[row['sid']].append(len(found)/row['n'])
            raw += len(found)
            gains += len(found-old)
            losses += len(old-found)
        metrics[arm] = dict(opr=mean(mean(s) for s in groups.values()), raw=raw, gained=gains, lost=losses)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--revision', help='Published immutable Git commit for files in reports/m5_routing_dev')
    sources.add_argument('--directory', type=Path, help='Read the same evidence from its local directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu','cuda','mps'], default='cpu')
    parser.add_argument('--owl-path', type=Path, help='Use a local copy of the pinned OWLv2 checkpoint')
    parser.add_argument('--extended', action='store_true', help='Also verify the four-slot and fresh-draw PNGs')
    parser.add_argument('--alignment', action='store_true', help='Include extended policies and final silhouette alignment')
    parser.add_argument('--check-recorded', action='store_true', help='Compare each re-scored matched slot ID to the archived evaluation')
    args = parser.parse_args()
    read = reader(args.revision, args.directory)
    scenes = {p.name: load_scene(str(p)) for p in dense_study.pilot_scenes(2)}
    panel, hashes = evidence_manifest(read, scenes)
    arms = ARMS
    if args.extended or args.alignment:
        arms += EXTRA_ARMS
        add_extended_panel(panel, read, hashes)
    if args.alignment:
        arms += ('refit',)
        add_alignment_panel(panel, read, hashes)
    repo = AUX_MODELS['owlv2']
    locks = json.loads((dense_study.ROOT/'docs/paper3_20261105/run_manifest.json').read_text())['model_revisions']
    if locks[repo] != OWL_REVISION:
        raise ValueError('Benchmark OWLv2 revision differs')
    if args.owl_path is not None:
        if file_hash(args.owl_path/'model.safetensors') != OWL_WEIGHTS:
            raise ValueError('Unexpected local OWLv2 weights')
    else:
        MODEL_REVISIONS[repo] = OWL_REVISION
    model = OWLv2(args.device, str(args.owl_path) if args.owl_path else repo)
    rows = score(scenes, panel, read, model, arms)
    report = dict(scope='H2 retrospective verification of final images', revision=args.revision, device=args.device,
                  owlv2_revision=OWL_REVISION, manifest_sha256=hashes, total_requested=sum(r['n'] for r in rows),
                  metrics=summarize(rows, arms), rows=rows)
    if args.check_recorded:
        report['recorded_check'] = compare_recorded(read, rows, arms)
    atomic_json(args.output,report)
    for arm,m in report['metrics'].items():
        print(f"{arm}: {m['opr']:.2%}, {m['raw']}/{report['total_requested']}, +{m['gained']}/-{m['lost']}")
    print(args.output)


if __name__ == '__main__':
    main()
