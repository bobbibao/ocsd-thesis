"""Same-seed staged reranking and best-of-two peer sampling, evaluated only after preselection."""
from pathlib import Path
import json
from zipfile import ZipFile
from io import BytesIO
from PIL import Image
import numpy as np
import torch
import cv2
from ocsd.data import load_scene
from ocsd.provenance import file_hash
from reports.m5_peer_dev import run as ref
from tools import grounded_rank as rank
from reports.m5_studio_dev.run import PATHS
from reports.m5_routing_dev.repair import infer,matches,summarize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CACHE=Path.home()/'.cache/ocsd/h3_diagnostic'
H2ZIP=Path.home()/'Downloads/ocsd_m5_h2_results.zip'


def sources():
    archive=ZipFile(H2ZIP);out=[]
    for row in ref.read(ROOT/'reports/m5_peer_dev/repair.json')['rows']:
        sid,k=row['sid'],row['seed']
        scene=ROOT/'assets/heldout_v2/quickdraw'/sid
        stem=f'{sid}_s{k}'
        items=dict(peer=ROOT/'reports/m5_peer_dev'/row['final'],four=ROOT/'reports/m5_routing_dev/redraw/four/finals'/f'{stem}.png')
        if file_hash(items['peer'])!=row['final_sha256']:raise ValueError('Changed peer source')
        pairs=[('ocsd_primary_donor','primary'),('ocsd_alternate_donor','alternate')]
        arr={n:ref.image(p) for n,p in items.items()}
        for name,label in pairs:
            prefix=f'h2/outputs/quickdraw/{name}/{stem}'
            data=archive.read(prefix+'.png')
            from hashlib import sha256
            if sha256(data).hexdigest()!=json.loads(archive.read(prefix+'.json'))['sha256']:raise ValueError('H2 donor changed')
            arr[label]=np.array(Image.open(BytesIO(data)).convert('RGB'))
        out.append(('H2',scene,k,'peer',arr))
    archive.close()
    for row in ref.read(CACHE/'inputs.json')['rows']:
        arr={}
        for name,s in row['arms'].items():
            p=CACHE/s['image']
            if file_hash(p)!=s['image_sha256']:raise ValueError('H3 donor changed')
            arr[name]=ref.image(p)
        base=row['original_selected']
        out.append(('H3',ROOT/row['scene_path'],row['seed'],base,{base:arr.pop(base),**arr}))
    return out


def run(stage):
    from hashlib import sha256
    data=sources()
    h=lambda rgb:sha256(rgb.tobytes()).hexdigest()
    ids={f'{p.name}/{k}':{n:h(im) for n,im in a.items()} for _,p,k,_,a in data}
    ref.bind(HERE/'lock.json',dict(code=file_hash(rank.__file__),driver=file_hash(__file__),inputs=ids,
        design='H2 full six paired layouts: A rank the same four available complete images in peer/four/primary/alternate order. B rank two genuine stochastic peer images per layout using seeds 0 and 1. In B there is ONE selected image per layout, compared to uniform choice over the same two; never count this as twelve candidate samples. H3 supplementary transfer on three prior diagnostic layouts uses both original donor images for A and the two original deployed donor-choice images for B. Tie order in B is ascending seed. No H5 or paper use. If either method improves H2 and exceeds .80, prefer A if it matches or exceeds B since A needs no additional rendering. Prospective B must use disjoint pairs (0,2) and (1,3) for two independent outputs. H6 is a fresh fixed test.'))
    lock=file_hash(HERE/'lock.json')
    if stage=='freeze':
        return
    if stage=='rank':
        model=ref.model(PATHS,'gdino','cpu')
        records={};pairs={}
        for split,p,k,base,arr in data:
            scene=load_scene(str(p));obs={};seen={}
            for n,rgb in arr.items():
                key=h(rgb)
                if key not in seen:seen[key]=rank.evidence(model,scene,rgb)
                obs[n]=seen[key]
            tag=f'{p.name}/{k}'
            records[tag]=dict(chosen=rank.choose(obs),base=base,evidence=obs)
            pairs.setdefault(p.name,{})[str(k)]=obs[base]
            print('rank',tag,flush=True)
        picked={sid:int(rank.choose(scores)) for sid,scores in pairs.items()}
        ref.bind(HERE/'decisions.json',json.loads(json.dumps(dict(lock=lock,rows=records,pairs=picked))))
        return
    choices=ref.read(HERE/'decisions.json')
    if choices['lock']!=lock:raise ValueError('Wrong sealed decisions')
    model=ref.model(PATHS,'owl','cpu')
    rows={'H2':[],'H3':[]}
    for split,p,k,base,arr in data:
        scene=load_scene(str(p));tag=f'{p.name}/{k}';n=choices['rows'][tag]['chosen']
        old=matches(infer(model,scene,arr[base],.30)[1])
        if split=='H2':
            r=next(r for r in ref.read(ROOT/'reports/m5_peer_dev/independent_cpu.json')['rows'] if (r['sid'],r['seed'])==(p.name,k))
            if old!=r['peer']:raise ValueError('Changed baseline score')
        new=old if h(arr[n])==h(arr[base]) else matches(infer(model,scene,arr[n],.30)[1])
        rows[split].append(dict(sid=p.name,seed=k,n=scene.n,baseline=old,stage_rank=new))
    results={}
    for split,panel in rows.items():
        same=summarize(panel,'stage_rank'); group=[]
        for sid in sorted({r['sid'] for r in panel}):
            r=next(r for r in panel if r['sid']==sid and r['seed']==choices['pairs'][sid])
            paired=[len(item['baseline'])/item['n'] for item in panel if item['sid']==sid]
            group.append(dict(sid=sid,selected_seed=r['seed'],n=r['n'],selected_opr=len(r['baseline'])/r['n'],random_opr=sum(paired)/2))
        results[split]=dict(same_seed=same,sampled_pairs=group,sampled_opr=float(np.mean([r['selected_opr'] for r in group])),random_opr=float(np.mean([r['random_opr'] for r in group])))
    ref.bind(HERE/'score.json',dict(decisions_sha256=file_hash(HERE/'decisions.json'),rows=rows,summary=results))
    print({s:(r['same_seed']['opr'],r['sampled_opr'],r['random_opr']) for s,r in results.items()})


if __name__=='__main__':
    import sys
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    run(sys.argv[1])
