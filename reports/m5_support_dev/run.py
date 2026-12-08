"""Fit a support library only on generated H2 outputs and test leave-one-layout-out editing."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch

from ocsd.data import load_scene
from ocsd.dense_study import pilot_scenes
from ocsd.provenance import file_hash
from tools import support_instance, peer_instance, routed_generation as core
from reports.m5_peer_dev import run as old
from reports.m5_routing_dev import repair as metric

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PRIOR=ROOT/'reports/m5_peer_dev'
PATHS=dict(gdino=Path('/tmp/ocsd_gdino_12bdfa'),clip=Path('/tmp/ocsd_clip_32bd6428'),
           sam=Path('/tmp/ocsd_sam_87aecf'),owl=Path('/tmp/ocsd_owl_cfd3195'))
ORDER=('lock','index','bank','repair','score')

def spec():
    return dict(source_sha256=file_hash(PRIOR/'repair.json'),code_sha256={str(Path(p).relative_to(ROOT)):file_hash(p)
                for p in (__file__,support_instance.__file__,core.__file__,peer_instance.__file__)},
                model_sha256=old.WEIGHTS,
                theory='The same-class peer edit is limited to repeated objects in its input. Retrieve verified examples from other development sketches when the requested class is absent as a reliable exemplar within the current scene. Geometry, phrase and independent visual evidence constrain transfer.',
                library='Twelve H2 peer renders only, with no ground-truth evaluation detections or human selection. Candidate source slots require a GDINO match at .35 with layout IoU >=.30 and strictly positive CLIP class margin. For each source layout, class and qualifier tuple choose its highest CLIP margin; ties by seed then slot. Crop SAM foreground clipped to matched GDINO rectangle, skip masks <50 pixels, store tight lossless RGBA. Frozen library is reused at inference.',
                routing='Never use another seed of the target layout as a donor; exclude the full layout including both seeds. Require same class and compatible qualifiers; reject source-to-target aspect ratios outside [1/2,2]. Target only missing GDINO slots or nonpositive/negative competitors (strictly negative for currently matched). Donor CLIP margin must exceed zero and target margin. Missing first, then largest margin advantage; at most two. Preserve all previously GDINO-matched slots and require target recovery or strictly improved local margin after placement.',
                endpoint='After sealing all twelve output images, independently score whole RGB images using pinned OWLv2 threshold .30/IoU .10 and confirm peer original matches. Strictly >.80 and paired positive margin over peer for further investigation. Development reuse and limited class coverage constrain generalization; a fresh holdout is required. No H5 or paper images used.')
def run(stage):
    old.bind(HERE/'lock.json',spec())
    if stage=='lock':return
    paths=pilot_scenes(2)
    scenes={p.name:load_scene(str(p)) for p in paths}
    refs={(r['sid'],r['seed']):r for r in old.read(PRIOR/'repair.json')['rows']}
    if len(refs)!=12 or any(file_hash(PRIOR/r['final'])!=r['final_sha256'] for r in refs.values()):
        raise ValueError('H2 panel changed')
    source=lambda sid,seed:old.image(PRIOR/refs[sid,seed]['final'])
    prev=HERE/(ORDER[ORDER.index(stage)-1]+'.json')
    data=old.read(prev)
    if stage!='index' and data['lock']!=file_hash(HERE/'lock.json'):raise ValueError('Wrong inputs')
    rows=[]
    if stage in ('index','repair'):
        vis=SimpleNamespace(gdino=old.model(PATHS,'gdino','cpu'),clip=old.model(PATHS,'clip','cpu'))
    if stage=='index':
        for (sid,seed),r in sorted(refs.items()):
            scene=scenes[sid]
            im=source(sid,seed)
            state=core._detect(vis,scene,im,.35)
            m=core._Margins(vis.clip,scene)
            for slot,(j,iou) in enumerate(state[1]['matched']):
                if j<0 or iou<.30:continue
                obj=scene.objects[slot]
                margin=m.score(im,obj)
                if margin<=0:continue
                rows.append(dict(sid=sid,seed=seed,slot=slot,key=f'{sid}_s{seed}_n{slot}',cls=obj.cls,
                                 qualifiers=list(peer_instance.qualifiers(obj)),box=state[0][j]['box'],iou=iou,margin=margin))
            print(stage,sid,seed,flush=True)
        best={}
        for r in sorted(rows,key=lambda v:(-v['margin'],v['seed'],v['slot'])):
            key=r['sid'],r['cls'],tuple(r['qualifiers'])
            best.setdefault(key,r)
        rows=sorted(best.values(),key=lambda r:r['key'])
    elif stage=='bank':
        vis=old.model(PATHS,'sam','mps')
        for row in data['rows']:
            im=source(row['sid'],row['seed'])
            mask=peer_instance.segment(vis,im,row['box'])
            if int(mask.sum())<50:continue
            ys,xs=np.nonzero(mask)
            patch=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]
            rgba=np.dstack((im[patch],mask[patch].astype(np.uint8)*255))
            filename='bank/'+row['key']+'.png'
            (HERE/'bank').mkdir(exist_ok=True)
            Image.fromarray(rgba).save(HERE/filename)
            rows.append(dict(**row,aspect=rgba.shape[1]/rgba.shape[0],file=filename,sha256=file_hash(HERE/filename)))
            torch.mps.empty_cache()
            print(stage,row['key'],flush=True)
    elif stage=='repair':
        bank=data['rows']
        for (sid,seed),r in sorted(refs.items()):
            img,audit=support_instance.run_image(vis,scenes[sid],source(sid,seed),bank,HERE)
            fname=f'finals/{sid}_s{seed}.png'
            rows.append(dict(sid=sid,seed=seed,source_sha256=r['final_sha256'],final=fname,
                             final_sha256=metric.write_image(HERE/fname,img),**audit))
            print(stage,sid,seed,flush=True)
    else:
        decisions={(r['sid'],r['seed']):r for r in data['rows']}
        if set(decisions)!=set(refs) or any(file_hash(HERE/r['final'])!=r['final_sha256'] for r in decisions.values()):
            raise ValueError('Final outputs changed')
        model=old.model(PATHS,'owl','cpu')
        known={(r['sid'],r['seed']):r['peer'] for r in old.read(PRIOR/'independent_cpu.json')['rows']}
        for (sid,seed),r in sorted(decisions.items()):
            before=metric.matches(metric.infer(model,scenes[sid],source(sid,seed),.30)[1])
            after=metric.matches(metric.infer(model,scenes[sid],old.image(HERE/r['final']),.30)[1])
            if before!=known[sid,seed]:raise ValueError('H2 controls changed')
            rows.append(dict(sid=sid,seed=seed,n=scenes[sid].n,baseline=before,support=after,
                             gained=sorted(set(after)-set(before)),lost=sorted(set(before)-set(after))))
    result=dict(lock=file_hash(HERE/'lock.json'),previous=file_hash(prev),rows=rows)
    if stage=='score':
        result['metrics']=metric.summarize(rows,'support')
        print(result['metrics'],flush=True)
    old.bind(HERE/(stage+'.json'),json.loads(json.dumps(result)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=ORDER);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    if a.stage=='bank':torch.mps.set_per_process_memory_fraction(.46)
    run(a.stage)
