"""Apply a frozen M2/M5 rescue to sealed whole renders without OWLv2-guided selection."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from PIL import Image
import torch

from ocsd.data import load_scene
from ocsd.provenance import atomic_json,file_hash
from reports.m5_peer_dev import run as ref
from reports.m5_studio_dev.run import PATHS
from reports.m5_routing_dev import repair as metric
from tools import canonical_repair as fix

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CACHE=Path.home()/'.cache/ocsd/canonical17'
read=ref.read


def inputs(stage):
    if stage=='h2':
        lock=read(ROOT/'reports/m5_rank_dev/lock.json')['inputs']
        picked=read(ROOT/'reports/m5_rank_dev/decisions.json')['pairs']
        records=[]
        for sid,k in sorted(picked.items()):
            if not sid.startswith('h2_'):
                continue
            name=ROOT/'reports/m5_peer_dev/finals'/f'{sid}_s{k}.png'
            if sha256(ref.image(name).tobytes()).hexdigest()!=lock[f'{sid}/{k}']['peer']:
                raise ValueError('H2 whole rank winner changed')
            records.append((sid,k,ROOT/'assets/heldout_v2/quickdraw'/sid,name,file_hash(name)))
        if len(records)!=6:raise ValueError('Expected all six H2 layouts')
        return records
    index=read(Path.home()/f'.cache/ocsd/colab16/{stage}/index.json')
    expected=24 if stage=='h6' else 36
    rows=[]
    for item in index['rows']:
        p=item['proposals'][item['selected']]
        rows.append((item['sid'],item['seed'],Path(item['scene_path']),Path(p['path']),p['sha256']))
    if len(rows)!=expected or len({(s,k) for s,k,*_ in rows})!=expected:
        raise ValueError('Incomplete archived panel')
    return rows


def run(stage,action):
    from tools import canonical_library as lib
    lock=HERE/'lock.json'
    spec=dict(method='OCSD SD1.5 + ControlNet; M2 additional exact-phrase single-object text-only fallback library. M5 up to four ambiguous slots; compare two canonical exemplars, orient to input silhouette, protect all other user masks, require whole-image two-view retention plus target semantic recovery. Unchanged external OWLv2 on full images after all images are sealed.',
        selection='Develop on six H2 complete rank winners. Proceed only when H2 exceeds previous ranked OCSD. Test on all archived H6 pairs before any original-pair refinements. Require positive paired improvement on H6 and OPR above 80%; then compare once on all 18 original scenes with two seeds. Original benchmark is previously observed. Declare target attained only with OPR above 80% and first on all named original comparisons; no guarantee of global optimum.',
        model_hashes=ref.WEIGHTS,
        code={str(Path(p).relative_to(ROOT)):file_hash(p) for p in [Path(__file__),lib.__file__,fix.__file__,fix.grounded_rank.__file__]},
        parent_h2=file_hash(ROOT/'reports/m5_rank_dev/decisions.json'),
        parent_packet='db2c0be4a6116142f6ed187fd8ef4270960aadf77ed79661ae4147bbb50ddf79')
    if stage=='h2':ref.bind(lock,spec)
    elif read(lock)!=spec:raise ValueError('Method lock changed')
    target=HERE if stage=='h2' else ROOT/'reports/m5_canonical_confirmation'/stage
    target.mkdir(exist_ok=True,parents=True)
    if stage=='h6' and not read(HERE/'score.json')['passed']:raise ValueError('H2 gate')
    if stage=='paper':
        check=read(target.parent/'h6/report.json')
        if not check['passed']:raise ValueError('H6 gate')
    cases=inputs(stage)
    if action=='score':
        if stage!='h2':raise ValueError('Use the separate confirmation verifier for H6 and paper')
        manifest=target/'manifest.json'
        rows=[]
        owl=ref.model(PATHS,'owl','cpu')
        known=read(ROOT/'reports/m5_peer_dev/independent_cpu.json')['rows']
        for r in read(manifest)['rows']:
            sid,k=r['sid'],r['seed'];scene=load_scene(str(ROOT/'assets/heldout_v2/quickdraw'/sid))
            if file_hash(r['source_file'])!=r['source_sha256'] or file_hash(target/r['final_file'])!=r['final_sha256']:raise ValueError('Changed RGB')
            old=next(q['peer'] for q in known if (q['sid'],q['seed'])==(sid,k))
            after=metric.matches(metric.infer(owl,scene,ref.image(target/r['final_file']),.30)[1])
            rows.append(dict(sid=sid,seed=k,n=scene.n,baseline=old,canonical=after))
        m=metric.summarize(rows,'canonical')
        ref.bind(target/'score.json',dict(rows=rows,summary=m,manifest=file_hash(manifest),
                                       passed=m['opr']>0.8472222222222223+1e-12))
        print(m,flush=True);return
    vis=SimpleNamespace(clip=ref.model(PATHS,'clip','cpu'),gdino=ref.model(PATHS,'gdino','cpu'))
    if action=='route':
        plans=[]; req={}
        for sid,k,path,im,sha in cases:
            if file_hash(im)!=sha:raise ValueError('Changed input')
            scene=load_scene(str(path));plan=fix.route(vis,scene,ref.image(im));plans.append(dict(sid=sid,seed=k,source=sha,**plan))
            for i in plan['slots']:
                obj=scene.objects[i]
                req[(obj.cls,obj.phrase)]=dict(cls=obj.cls,phrase=obj.phrase)
        ref.bind(target/'route.json',dict(lock=file_hash(lock),rows=plans))
        CACHE.mkdir(exist_ok=True,parents=True)
        requests=[req[key] for key in sorted(req)]
        atomic_json(CACHE/f'{stage}_requests.json',requests)
        ref.bind(target/'requests.json',requests)
        print(stage,'requests',len(requests),flush=True);return
    def gallery(obj):
        for entry in lib.read_entries(CACHE,obj.cls,obj.phrase):
            p=CACHE/entry['file']
            if file_hash(p)!=entry['sha256']:raise ValueError('Changed canonical foreground')
            with Image.open(p) as im:yield entry,np.array(im.convert('RGBA'))
    plans=read(target/'route.json')
    if plans['lock']!=file_hash(lock):raise ValueError('Invalid routing lock')
    rows=[]
    for (sid,k,path,im,sha),plan in zip(cases,plans['rows'],strict=True):
        if (sid,k,sha)!=(plan['sid'],plan['seed'],plan['source']) or file_hash(im)!=sha:raise ValueError('Input changed')
        outfile=target/'finals'/f'{sid}_s{k}.png'; stamp=outfile.with_suffix('.json')
        if not stamp.exists():
            scene=load_scene(str(path))
            pixels,steps=fix.render(vis,scene,ref.image(im),plan,gallery)
            crc=metric.write_image(outfile,pixels)
            atomic_json(stamp,dict(sid=sid,seed=k,source_file=str(im),source_sha256=sha,
                final_file=str(outfile.relative_to(target)),final_sha256=crc,steps=steps,lock=file_hash(lock)))
        r=read(stamp)
        if r['lock']!=file_hash(lock) or r['source_sha256']!=sha or file_hash(outfile)!=r['final_sha256']:raise ValueError('Final changed')
        rows.append(r);print(stage,sid,k,flush=True)
    ref.bind(target/'manifest.json',dict(stage=stage,lock_sha256=file_hash(lock),rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['h2','h6','paper']);p.add_argument('action',choices=['route','render','score'])
    args=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    run(args.stage,args.action)
