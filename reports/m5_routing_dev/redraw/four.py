"""Prelocked secondary application of the same fresh-draw rule to four-slot endpoints."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import numpy as np
import run as exp

HERE = Path(__file__).resolve().parent / 'four'
PANEL = exp.PARENT / 'ranks34'


def route():
    manifest = exp.read(PANEL / 'final_manifest.json')
    if manifest['decisions_sha256'] != exp.file_hash(PANEL/'decisions.json'):
        raise ValueError('Four-slot final manifest differs')
    originals = {(r['sid'],r['seed']):r for r in exp.read(exp.HERE/'route.json')['cases']}
    rows = []
    for r in manifest['cases']:
        key = r['sid'],r['seed']
        n = originals[key]['n']
        path = 'ranks34/' + r['path']
        if exp.file_hash(exp.PARENT/path) != r['sha256']:
            raise ValueError('Four-slot source image differs')
        missing = sorted(set(range(n)) - set(r['gdino_slots']))
        rows.append(dict(sid=key[0], seed=key[1], input_path=path, n=n, sha256=r['sha256'],
                         matched=r['gdino_slots'], missing=missing))
    if len(rows) != 12 or set(originals) != {(r['sid'],r['seed']) for r in rows}:
        raise ValueError('Incomplete four-slot source panel')
    primary_donors = {(r['sid'],r['slot']) for r in exp.read(exp.HERE/'route.json')['targets']}
    donors = {(r['sid'],i) for r in rows for i in r['missing']}
    if not donors <= primary_donors:
        raise ValueError('The frozen primary donor bank does not cover the secondary routes')
    return dict(cases=rows, targets=[dict(sid=sid,slot=i,sample_seed=1010+17*i) for sid,i in sorted(donors)])


def contract():
    return dict(scope='Secondary frozen four-slot trajectory, reported alongside the two-slot primary for every image.',
                rule=exp.RULE, starts='Use actual ranks34 final PNGs and their internal GDINO matches.',
                reuse='Use exactly the same fresh donors and masks as the two-slot experiment for each scene/slot.',
                implementation_sha256=exp.file_hash(__file__), primary_code_sha256=exp.file_hash(exp.__file__),
                primary_protocol_sha256=exp.file_hash(exp.HERE/'protocol.json'),
                original_manifest_sha256=exp.file_hash(PANEL/'final_manifest.json'))


def repair(weights, plan, scenes, cfg):
    # Use the primary release of the decision procedure, sharing its exact donor bank.
    # Only inputs are linked; sampled materials do not need to be copied to this arm.
    with TemporaryDirectory(dir=HERE) as temporary:
        work=Path(temporary)
        for name in ('masks.json','masks','crops'):
            (work/name).symlink_to((exp.HERE/name).resolve())
        (work/'route.json').symlink_to((HERE/'route.json').resolve())
        with patch.object(exp, 'HERE', work):
            exp.repair(weights, plan, scenes, cfg)
        (HERE/'finals').mkdir(exist_ok=True)
        for png in sorted((work/'finals').glob('*.png')):
            png.replace(HERE/'finals'/png.name)
        (work/'decisions.json').replace(HERE/'decisions.json')


def score(weights, plan, scenes):
    primary_decisions=exp.read(exp.HERE/'decisions.json')
    if len(primary_decisions['rows']) != 12 or exp.file_hash(weights/'model.safetensors') != exp.WEIGHTS['owlv2']:
        raise ValueError('Both arms must be sealed and the scorer pinned')
    seal=exp.read(HERE/'decisions.json')
    if seal['route_sha256'] != exp.file_hash(HERE/'route.json'):
        raise ValueError('Changed secondary route')
    decisions={(r['sid'],r['seed']):r for r in seal['rows']}
    earlier=exp.read(PANEL/'result.json')
    if earlier['final_manifest_sha256'] != exp.file_hash(PANEL/'final_manifest.json'):
        raise ValueError('Wrong baseline measurement')
    expected={(r['sid'],r['seed']):r['ranks34'] for r in earlier['rows']}
    model=exp.OWLv2('mps',str(weights))
    observations=[]
    for r in plan['cases']:
        key=r['sid'],r['seed']
        scene, d=scenes[key[0]],decisions[key]
        source=exp.rgb(exp.PARENT/r['input_path'],r['sha256'])
        final=exp.rgb(HERE/d['final'],d['final_sha256'])
        before=exp.matches(exp.infer(model,scene,source,.30)[1])
        if before != expected[key]:
            raise ValueError(f'Four-slot starting OWLv2 identities changed for {key}')
        after=before if np.array_equal(final,source) else exp.matches(exp.infer(model,scene,final,.30)[1])
        observations.append(dict(sid=key[0],seed=key[1],n=scene.n,baseline=before,redraw=after,targeted=r['missing'],
                                 gained=sorted(set(after)-set(before)),lost=sorted(set(before)-set(after))))
    summary={name:exp.summarize(observations,name) for name in ('baseline','redraw')}
    steps=[a for d in decisions.values() for a in d['attempts'] if not a.get('skipped')]
    budget=dict(targets=sum(len(r['missing']) for r in plan['cases']),unique_draws=len(plan['targets']),
                attempted=len(steps),accepted=sum(s['accepted'] for s in steps),
                targeted_owl_misses_before=sum(len(set(r['targeted'])-set(r['baseline'])) for r in observations))
    exp.atomic_json(HERE/'result.json',dict(measurements=summary,budget=budget,rows=observations,
                                            decisions_sha256=exp.file_hash(HERE/'decisions.json')))
    print(summary,budget,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('lock','repair','score'))
    parser.add_argument('weights',type=Path,nargs='?')
    args=parser.parse_args()
    HERE.mkdir(exist_ok=True)
    spec=contract()
    if args.stage=='lock':
        exp.bind(HERE/'protocol.json',spec)
        exp.bind(HERE/'route.json',dict(protocol_sha256=exp.file_hash(HERE/'protocol.json'),**route()))
    else:
        plan=exp.read(HERE/'route.json')
        if (exp.read(HERE/'protocol.json')!=spec or
                plan!=dict(protocol_sha256=exp.file_hash(HERE/'protocol.json'),**route())):
            raise ValueError('Frozen secondary contract or route changed')
        exp.torch.set_num_threads(1)
        exp.torch.set_num_interop_threads(1)
        exp.cv2.setNumThreads(1)
        exp.torch.mps.set_per_process_memory_fraction(.46)
        scenes=exp.scene_data()
        cfg=exp.dense_study.configurations(exp.dense_study.references()[0],fixed=True)[exp.dense_study.ALTERNATE]
        start=perf_counter()
        if args.stage=='repair':
            repair(args.weights,plan,scenes,cfg)
        else:
            score(args.weights,plan,scenes)
        timing=HERE/'timing.json'
        times=exp.read(timing) if timing.exists() else {}
        times[args.stage]=perf_counter()-start
        exp.atomic_json(timing,times)
