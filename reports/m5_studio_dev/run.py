"""Freeze, render, seal decisions and only then independently score the H2 object-centric repair."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from PIL import Image
import torch
from ocsd import dense_study as ds
from ocsd.provenance import atomic_json, file_hash
from reports.m5_peer_dev import run as ref
from reports.m2_framing_preflight import pilot
from reports.m5_routing_dev import repair as metric
from tools import peer_instance, routed_generation as core, studio_repair as studio

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
locks=ref.WEIGHTS
ORDER=('lock','route','draw','boxes','segment','repair','score')
NAMES=dict(gdino='ocsd_gdino_12bdfa',sam='ocsd_sam_87aecf',clip='ocsd_clip_32bd6428',owl='ocsd_owl_cfd3195')
PATHS={k:Path('/tmp')/v for k,v in NAMES.items()}
WEIGHTS=Path('/tmp/ocsd_pinned_frame_weights')
origin=ROOT/'reports/m5_peer_dev'
read=ref.read


def run(stage):
    scenes,_=ref.inputs()
    recs=read(origin/'repair.json')['rows']
    expected={(s,k) for s in scenes for k in ds.SEEDS}
    sources={(r['sid'],r['seed']):r for r in recs}
    if set(sources)!=expected or len(recs)!=len(expected):
        raise ValueError('Incomplete development panel')
    for row in recs:
        if file_hash(origin/row['final'])!=row['final_sha256']:
            raise ValueError('Starting image changed')
    sha=lambda p:file_hash(Path(p))
    policy=dict(source=sha(origin/'repair.json'),code={str(Path(p).relative_to(ROOT)):sha(p) for p in
        (Path(__file__),studio.__file__,peer_instance.__file__,core.__file__,pilot.__file__)},
        scope='H2 only, six scenes times both seeds. H5 excluded. Run all phases in order. At most two object-centric redraws per output, prioritized by whole-frame GDINO missing then weakest local CLIP. Studio prompt, 45% padding, reduced scribble strength .55 and cutoff .65, frozen seed, require target plus retention of prior matches and positive local CLIP. OWLv2 full image .30/Hungarian .10 only after all decisions.',
        checkpoints=locks,sd=sha(ROOT/'reports/m2_h2_replay/generation_protocol.json'),
        rationale='Generate foreground identity separately from its final setting and impose the user sketch in early steps. This is a testable OCSD adaptation; identity/compositing decoupling is also studied by IMPRINT (CVPR 2024).',
        source_paper='https://openaccess.thecvf.com/content/CVPR2024/html/Song_IMPRINT_Generative_Object_Compositing_by_Learning_Identity-Preserving_Representation_CVPR_2024_paper.html')
    lock=HERE/'lock.json'
    ref.bind(lock,policy)
    if stage=='lock':return
    prev=HERE/(ORDER[ORDER.index(stage)-1]+'.json')
    previous=read(prev)
    if stage!='route' and previous['lock']!=sha(lock):raise ValueError('Wrong protocol')
    rows=[]
    def model(name,device='cpu'):
        return ref.model(PATHS,name,device)
    if stage in ('route','repair'):
        vis=SimpleNamespace(gdino=model('gdino'),clip=model('clip'))
    if stage=='draw':
        for name,h in read(ROOT/'reports/m2_h2_replay/generation_protocol.json')['files'].items():
            if sha(WEIGHTS/name)!=h:raise ValueError('SD/ControlNet file changed')
        eng=pilot.load_engine(WEIGHTS)
        cfg=ds.configurations(ds.references()[0],fixed=True)[ds.ALTERNATE]
    if stage=='boxes':det=model('gdino')
    if stage=='segment':sam=model('sam','mps')
    if stage=='score':owl=model('owl')
    def img(sub):
        path=HERE/sub['name']
        if sha(path)!=sub['sha256']:raise ValueError('Changed image')
        return ref.image(path)
    def store(name,arr):
        return dict(name=name,sha256=metric.write_image(HERE/name,arr))
    if stage in ('route','repair','score'):
        plans={(r['sid'],r['seed']):r for r in read(HERE/'route.json')['rows']} if stage!='route' else {}
        donors={(r['sid'],r['slot']):r for r in previous['rows']} if stage=='repair' else {}
        decisions={(r['sid'],r['seed']):r for r in previous['rows']} if stage=='score' else {}
        known={(r['sid'],r['seed']):r['peer'] for r in read(origin/'independent_cpu.json')['rows']} if stage=='score' else {}
        for (sid,seed),refrow in sorted(sources.items()):
            scene=scenes[sid]; source=ref.image(origin/refrow['final'])
            row=dict(sid=sid,seed=seed)
            if stage=='route':
                state=core._detect(vis,scene,source,.35)
                m=core._Margins(vis.clip,scene)
                margins=[m.score(source,obj) for obj in scene.objects]
                row.update(targets=studio.targets(scene,state,margins),matches=core._found(state[1]),margins=margins)
            elif stage=='repair':
                def fetch(slot):
                    r=donors[sid,slot]
                    return img(r['rgb']),img(r['mask'])[:,:,0]>127 if r['mask'] else None
                end,audit=studio.repair(vis,scene,source,plans[sid,seed]['targets'],fetch)
                row.update(steps=audit,final=store(f'finals/{sid}_s{seed}.png',end))
            else:
                end=img(decisions[sid,seed]['final'])
                before=metric.matches(metric.infer(owl,scene,source,.30)[1])
                if before!=known[sid,seed]:raise ValueError('Mismatch with H2 peer baseline')
                after=metric.matches(metric.infer(owl,scene,end,.30)[1]) if not np.array_equal(end,source) else before
                row.update(n=scene.n,baseline=before,studio=after)
            rows.append(row);print(stage,sid,seed,flush=True)
    else:
        units=sorted({(r['sid'],i) for r in previous['rows'] for i in r['targets']}) if stage=='draw' else [(r['sid'],r['slot']) for r in previous['rows']]
        for j,(sid,slot) in enumerate(units):
            obj=scenes[sid].objects[slot]; row=dict(sid=sid,slot=slot)
            if stage=='draw':
                row['rgb']=store(f'crops/{sid}_{slot}.png',studio.draw(eng,scenes[sid],slot,cfg))
            else:
                prevrow=previous['rows'][j];row.update(prevrow)
                rgb=img(row['rgb'])
                if stage=='boxes':row['box']=studio.object_box(det,rgb,obj)
                elif row['box'] is not None:
                    mask=peer_instance.segment(sam,rgb,row['box'])
                    row['mask']=store(f'masks/{sid}_{slot}.png',np.uint8(mask)*255)
                else:row['mask']=None
            rows.append(row);print(stage,sid,slot,flush=True)
            if stage in ('draw','segment'):torch.mps.empty_cache()
    result=dict(lock=sha(lock),previous=sha(prev),rows=rows)
    if stage=='score':
        result['metrics']=metric.summarize(rows,'studio');print(result['metrics'],flush=True)
    ref.bind(HERE/(stage+'.json'),result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=ORDER);args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    if args.stage in ('draw','segment'):torch.mps.set_per_process_memory_fraction(.46)
    run(args.stage)
