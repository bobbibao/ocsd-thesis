"""Freeze and test the clean-background M5 alternative on all six whole-render H2 winners."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch

from ocsd.data import load_scene
from ocsd.provenance import file_hash
from reports.m5_canonical_dev import run as parent
from reports.m5_peer_dev import run as ref
from reports.m5_routing_dev import repair as metric
from reports.m5_studio_dev.run import PATHS
from tools import canonical_plate as plate, canonical_library as library

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def process(action):
    old=ROOT/'reports/m5_canonical_dev'
    # Only development routing; the original method's candidate decisions or scores are never used.
    method=dict(code={str(Path(p).relative_to(ROOT)):file_hash(p) for p in (
                    __file__,plate.__file__,plate.canonical.__file__,plate.grounded_rank.__file__,library.__file__)},
                source_routing_lock=file_hash(old/'lock.json'),development_routes=file_hash(old/'route.json'),
                library_configuration=library.LOCK,checkpoints=ref.WEIGHTS,
                rationale='A pasted subject can leave visible fragments of the original object inside its box. Jointly inpaint the old appearance before inserting canonical foregrounds. Compare complete layouts; every new prefix starts from the same original winner.',
                design='Six H2 rank winners, 52 slots, one output per layout. Use existing frozen top-four routes; include all exact-phrase locally generated canonical alternatives. Choose pose by shape IoU and exemplar by geometry/CLIP. Propose complete-image prefixes of length one to four. Protect every unedited box and draw proposed objects back-to-front. Retain all previously two-view-stable GDINO objects and never lower a repaired object crop CLIP margin. Rank by count of slots with both robust grounding and positive crop CLIP, then robust count, then mean lower quartile of robust grounding quality plus 0.25 local margin. Fixed original-first/short-prefix tie priority. Freeze full images before independently scoring originals and finals with OWLv2 .30 and Hungarian IoU .10. Advance only if strictly improving H2 over rank-only; fresh holdout and original comparisons required.')
    ref.bind(HERE/'lock.json',method)
    if action=='lock':return
    cases=parent.inputs('h2')
    plans=ref.read(old/'route.json')['rows']
    if len(cases)!=6 or len(plans)!=6:raise ValueError('Expected all six complete H2 rank winners')
    if action=='render':
        vis=SimpleNamespace(gdino=ref.model(PATHS,'gdino','cpu'),clip=ref.model(PATHS,'clip','cpu'))
        rows=[]
        def gallery(obj):
            for r in library.read_entries(parent.CACHE,obj.cls,obj.phrase):
                path=parent.CACHE/r['file']
                if file_hash(path)!=r['sha256']:raise ValueError('Changed canonical object')
                with Image.open(path) as im:yield r,np.array(im.convert('RGBA'))
        for (sid,k,path,source,sha),p in zip(cases,plans,strict=True):
            if (sid,k,sha)!=(p['sid'],p['seed'],p['source']) or file_hash(source)!=sha:raise ValueError('Wrong input')
            scene=load_scene(str(path))
            im,trace=plate.render(vis,scene,ref.image(source),p,gallery)
            output=f'finals/{sid}_s{k}.png'
            rows.append(dict(sid=sid,seed=k,source_file=str(source),source_sha256=sha,final_file=output,
                             final_sha256=metric.write_image(HERE/output,im),trace=trace))
            print(sid,trace['chosen_prefix'],flush=True)
        ref.bind(HERE/'manifest.json',dict(stage='h2',lock_sha256=file_hash(HERE/'lock.json'),
                                            rows=json.loads(json.dumps(rows))))
        return
    manifest=ref.read(HERE/'manifest.json')
    assert manifest['lock_sha256']==file_hash(HERE/'lock.json') and len(manifest['rows'])==6
    assert all(file_hash(HERE/r['final_file'])==r['final_sha256'] for r in manifest['rows'])
    prior={(r['sid'],r['seed']):r['peer'] for r in ref.read(ROOT/'reports/m5_peer_dev/independent_cpu.json')['rows']}
    owl=ref.model(PATHS,'owl','cpu')
    rows=[]
    for (sid,k,path,src,sha),r in zip(cases,manifest['rows'],strict=True):
        if (sid,k,sha)!=(r['sid'],r['seed'],r['source_sha256']) or file_hash(src)!=sha:raise ValueError('Wrong source')
        scene=load_scene(str(path))
        before,after=(metric.matches(metric.infer(owl,scene,ref.image(p),.30)[1]) for p in (src,HERE/r['final_file']))
        assert before==prior[sid,k]
        rows.append(dict(sid=sid,seed=k,n=scene.n,baseline=before,plate=after))
    stats=metric.summarize(rows,'plate');baseline=metric.summarize(rows,'baseline')
    ref.bind(HERE/'score.json',dict(lock_sha256=file_hash(HERE/'lock.json'),manifest_sha256=file_hash(HERE/'manifest.json'),
                                    rows=rows,summary=stats,passed=stats['opr']>max(.8,baseline['opr'])+1e-12))
    print(stats,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('lock','render','score'));args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    process(args.action)
