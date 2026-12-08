"""Lock seed-donor hypothesis, run on H2 peer images, independently evaluate the sealed PNGs."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch
from PIL import Image

from ocsd.data import load_scene
from ocsd.dense_study import pilot_scenes
from ocsd.provenance import file_hash
from reports.m5_peer_dev import run as prior
from reports.m5_routing_dev import repair as metrics
from tools import seed_donor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'m5_peer_dev'
WEIGHTS = dict(gdino=Path('/tmp/ocsd_gdino_12bdfa'), clip=Path('/tmp/ocsd_clip_32bd6428'), owl=Path('/tmp/ocsd_owl_cfd3195'))


def read(path):
    return json.loads(path.read_bytes())


def protocol():
    return dict(source='All six H2 layouts, both seeds, verified peer finals.',
                source_decisions_sha256=file_hash(BASE/'repair.json'),model_sha256={k:prior.WEIGHTS[k] for k in WEIGHTS},
                code_sha256=file_hash(seed_donor.__file__),run_sha256=file_hash(__file__),
                rule='For each requested seed s compute the existing peer output at s and at s XOR 1. The auxiliary render uses identical sketch, prompt, models, configuration, and immutable peer outputs. Pair caching is only an optimization and costs two base renders for one requested output. Never use test ground-truth matches or evaluation scores in proposal selection.',
                selection='Up to two same-index, same-sketch targets with a GDINO match in the auxiliary image. Omitted receiver targets first, then largest positive auxiliary minus target crop CLIP margin, then ascending slot. Missing targets qualify irrespective of advantage.',
                rendering='Transplant the native-coordinate annotated rectangle from the immutable auxiliary scene, retaining original local context, feather inside edges by six percent of shorter side and protect all other verified masks and boxes from both scenes. Require unchanged prior GDINO matches and recovered target or strictly higher crop CLIP margin.',
                evaluation='After sealing all choices/PNGs, run OWLv2 independently on all 12 baseline/candidate full images, threshold .30, Hungarian IoU .10. Gate for considering promotion is positive paired margin over real H2 peer and strict OPR > .80. Record individual scene effects and raw gains/losses. Final claim requires independent held-out confirmation.')


def run(stage, device):
    spec=protocol()
    if stage=='lock':
        prior.bind(HERE/'lock.json',spec)
        return
    if spec != read(HERE/'lock.json'):
        raise ValueError('Registration changed')
    ref={(r['sid'],r['seed']):r for r in read(BASE/'repair.json')['rows']}
    scenes=[load_scene(str(p)) for p in pilot_scenes(2)]
    assert len(ref)==12 and all(file_hash(BASE/r['final'])==r['final_sha256'] for r in ref.values())
    rows=[]
    if stage=='repair':
        vis=SimpleNamespace(gdino=prior.model(WEIGHTS,'gdino',device),clip=prior.model(WEIGHTS,'clip',device))
        for scene in scenes:
            originals={seed:prior.image(BASE/ref[scene.sid,seed]['final']) for seed in (0,1)}
            results=seed_donor.run_pair(vis,scene,originals)
            for seed,(end,info) in results.items():
                fn=f'finals/{scene.sid}_s{seed}.png'
                rows.append(dict(sid=scene.sid,seed=seed,source_sha256=ref[scene.sid,seed]['final_sha256'],
                                 auxiliary_sha256=ref[scene.sid,seed^1]['final_sha256'],final=fn,
                                 final_sha256=metrics.write_image(HERE/fn,end),**info))
            print(scene.sid,'sealed',flush=True)
        prior.bind(HERE/'decisions.json',dict(protocol_sha256=file_hash(HERE/'lock.json'),rows=rows))
        return
    decisions=read(HERE/'decisions.json')
    assert decisions['protocol_sha256']==file_hash(HERE/'lock.json') and len(decisions['rows'])==12
    sealed={(r['sid'],r['seed']):r for r in decisions['rows']}
    assert all(file_hash(HERE/r['final'])==r['final_sha256'] for r in sealed.values())
    base_scores={(r['sid'],r['seed']):r['peer'] for r in read(BASE/'independent_cpu.json')['rows']}
    model=prior.model(WEIGHTS,'owl',device)
    for scene in scenes:
        for seed in (0,1):
            k=scene.sid,seed
            r=sealed[k]
            assert r['source_sha256']==ref[k]['final_sha256'] and r['auxiliary_sha256']==ref[scene.sid,seed^1]['final_sha256']
            pair=[metrics.matches(metrics.infer(model,scene,prior.image(p),.30)[1])
                  for p in (BASE/ref[k]['final'],HERE/r['final'])]
            before,after=pair
            assert before==base_scores[k]
            rows.append(dict(sid=scene.sid,seed=seed,n=scene.n,baseline=before,seed_transfer=after,
                             gained=sorted(set(after)-set(before)),lost=sorted(set(before)-set(after))))
    scores={name:metrics.summarize(rows,name) for name in ('baseline','seed_transfer')}
    result=dict(protocol_sha256=file_hash(HERE/'lock.json'),decisions_sha256=file_hash(HERE/'decisions.json'),rows=rows,
                metrics=scores,accepted=sum(s['accepted'] for r in sealed.values() for s in r['steps']))
    prior.bind(HERE/'score.json',result)
    print(scores,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('lock','repair','score'))
    p.add_argument('--device',choices=('cpu','mps','cuda'),default='cpu')
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device=='mps':
        torch.mps.set_per_process_memory_fraction(.40)
    run(args.stage,args.device)
