"""Locked H2 peer repair. Run lock, detect, route, segment, repair, score in order."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace, MethodType
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

from ocsd.data import load_scene
from ocsd.dense_study import pilot_scenes
from ocsd.matching import consistency
from ocsd.provenance import atomic_json, file_hash
from ocsd.vision import GroundingDINO, CLIPScorer, SAM, OWLv2
from reports.m2_framing_preflight.masks import extract as metal
from reports.m5_routing_dev import repair as metrics
from tools import peer_instance as peer, routed_generation as core, routed_placement

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'reports/m5_routing_dev/redraw/four'
WEIGHTS = dict(gdino='5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21',
               clip='a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb',
               sam='edfb0462392541fca9af44ff039bfb32dbd0c939997f3abb77a26e23af7afd7c',
               owl='e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7')
MODELS = dict(gdino=GroundingDINO, clip=CLIPScorer, sam=SAM, owl=OWLv2)
ORDER = ('lock','detect','route','segment','repair','score')


def read(path):
    return json.loads(path.read_bytes())


def spec():
    return dict(dataset='All six H2 development layouts, both seeds, four-slot CLIP + fresh M2 redraw finals.',
                routing='Use the untouched source image and its locked full-frame GDINO .35 / IoU .10 matches. For each target choose the matched different instance of the same class with greatest strictly superior expected-class CLIP margin; break exact ties by lower donor ID. If target has explicit qualifiers, require identical qualifier token tuple on the donor after removing class name and articles. Unqualified targets accept a more specific donor. Missing GDINO targets rank first, then decreasing donor advantage, then ascending target and donor indices. Keep at most two routes once for each source.',
                margins='Pinned CLIP ViT-L/14, existing scene-class competitor margin from square 224 crop around requested box with 0.12 margin.',
                proposal='Use original, unedited source pixels for each donor. Segment once with pinned SAM and its best predicted IoU mask on original GDINO donor box, clip to this box. Skip if fewer than 50 foreground pixels. Fit with existing premultiplied RGB fit_donor to the target box. Protect all other currently GDINO-matched masks and boxes.',
                acceptance='Apply selected proposals in frozen order. Require changed pixels, retain every previously matched ID and either recover the previously missing target under GDINO or strictly increase its crop CLIP margin. No rerouting or retries.',
                endpoint='After sealing all 12 decisions and PNG SHA256s, run independent OWLv2 .30 full-scene, class-wise Hungarian IoU .10. Verify all prior matched IDs on originals. Report paired scene means and raw gains/losses, including unchanged images.',
                source_decisions_sha256=file_hash(BASE/'decisions.json'),
                source_protocol_sha256=file_hash(BASE/'protocol.json'),
                code_sha256={str(Path(p).resolve().relative_to(ROOT)):file_hash(p) for p in
                             (Path(__file__),peer.__file__,core.__file__,routed_placement.__file__,metal.__file__)},
                checkpoints=WEIGHTS)


def inputs():
    scenes={p.name:load_scene(str(p)) for p in pilot_scenes(2)}
    rows=read(BASE/'decisions.json')['rows']
    if len(rows)!=12 or {(r['sid'],r['seed']) for r in rows}!={(s,k) for s in scenes for k in (0,1)}:
        raise ValueError('Incomplete H2 baseline')
    for r in rows:
        assert file_hash(BASE/r['final'])==r['final_sha256']
    return scenes,rows


def image(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))


def bind(path, value):
    if path.exists():
        if read(path)!=value:
            raise ValueError(f'Existing {path.name} differs from locked experiment')
    else:
        atomic_json(path,value)


def model(paths, key, device):
    if file_hash(paths[key]/'model.safetensors')!=WEIGHTS[key]:
        raise ValueError('Wrong checkpoint for '+key)
    m=MODELS[key](device,str(paths[key]))
    if key=='sam' and device=='mps':
        m.proc=metal.Processor(m.proc)
        for idx in m.model.config.vision_config.global_attn_indexes:
            layer=m.model.vision_encoder.layers[idx].attn
            layer.forward=MethodType(metal.split_heads,layer)
    return m


def run(stage, paths, device):
    start=perf_counter()
    policy=spec()
    scenes,refs=inputs()
    if stage=='lock':
        bind(HERE/'lock.json',policy)
        return
    if policy!=read(HERE/'lock.json'):
        raise ValueError('Code or protocol changed')
    previous=ORDER[ORDER.index(stage)-1]
    prior_file=HERE/(previous+'.json')
    prior=read(prior_file)
    if previous!='lock' and prior['protocol_sha256']!=file_hash(HERE/'lock.json'):
        raise ValueError('Stale input')
    rows=[]
    device_model={'detect':'gdino','route':'clip','segment':'sam','repair':'gdino','score':'owl'}[stage]
    m=model(paths,device_model,device)
    clip=model(paths,'clip',device) if stage=='repair' else None
    prev={} if stage=='detect' else {(r['sid'],r['seed']):r for r in prior['rows']}
    if stage=='score':
        observed=read(BASE/'result.json')
        assert file_hash(BASE/'decisions.json')==observed['decisions_sha256']
        old={(r['sid'],r['seed']):r['redraw'] for r in observed['rows']}
    det_store={}
    if stage in ('segment','repair'):
        det_store={(r['sid'],r['seed']):r for r in read(HERE/'detect.json')['rows']}
    if stage=='repair':
        routes={(r['sid'],r['seed']):r for r in read(HERE/'route.json')['rows']}
        if prior['previous_sha256']!=file_hash(HERE/'route.json'):
            raise ValueError('Changed frozen routes')
    for ref in refs:
        sid, seed=ref['sid'],ref['seed']
        k=sid,seed
        source=image(BASE/ref['final'])
        scene=scenes[sid]
        row=dict(sid=sid,seed=seed,input_sha256=ref['final_sha256'])
        if stage=='detect':
            dets, c=metrics.infer(m,scene,source,.35)
            if metrics.matches(c)!=ref['final_gdino']:
                raise ValueError(f'Starting GDINO changed on {k}')
            row.update(detections=dets)
        elif stage=='route':
            dets=prev[k]['detections']
            margins=core._Margins(m,scene)
            local=[margins.score(source,o) for o in scene.objects]
            candidates=peer.route(scene,(dets,consistency(scene,dets,.10)),local)
            row.update(routes=candidates,margins=local)
        elif stage=='segment':
            masks={}
            for choice in prev[k]['routes']:
                donor=choice['donor']
                if str(donor) in masks: continue
                mask=peer.segment(m,source,choice['donor_box'])
                fn=f'masks/{sid}_s{seed}_d{donor}.png'
                masks[str(donor)]=dict(path=fn,mask_sha256=metrics.write_image(HERE/fn,np.uint8(mask)*255),
                                      pixels=int(mask.sum()))
            row.update(masks=masks)
        elif stage=='repair':
            dets=det_store[k]['detections']
            state=dets,consistency(scene,dets,.10)
            masks={}
            for donor,e in prev[k]['masks'].items():
                assert file_hash(HERE/e['path'])==e['mask_sha256']
                with Image.open(HERE/e['path']) as im: masks[int(donor)] = np.array(im)>127
            choices=routes[k]['routes']
            margins=core._Margins(clip,scene)
            result,steps=peer.apply(scene,source,state,choices,masks.__getitem__,SimpleNamespace(gdino=m),margins)
            fn=f'finals/{sid}_s{seed}.png'
            row.update(final=fn,final_sha256=metrics.write_image(HERE/fn,result),steps=steps)
        else:
            p=prev[k]
            assert p['input_sha256']==ref['final_sha256'] and file_hash(HERE/p['final'])==p['final_sha256']
            before=metrics.matches(metrics.infer(m,scene,source,.30)[1]);assert before==old[k]
            final=image(HERE/p['final'])
            after=before if np.array_equal(final,source) else metrics.matches(metrics.infer(m,scene,final,.30)[1])
            row.update(n=scene.n,baseline=before,peer=after,gained=sorted(set(after)-set(before)),
                       lost=sorted(set(before)-set(after)))
        rows.append(row)
        print(stage,sid,seed,flush=True)
        if device=='mps':
            torch.mps.synchronize()
            torch.mps.empty_cache()
    report=dict(previous_sha256=file_hash(prior_file),protocol_sha256=file_hash(HERE/'lock.json'),rows=rows)
    if stage=='score':
        report['metrics']={name:metrics.summarize(rows,name) for name in ('baseline','peer')}
        report['budget']=dict(routed=sum(len(d['steps']) for d in prev.values()),
                              accepted=sum(s['accepted'] for d in prev.values() for s in d['steps']))
        print(report['metrics'],report['budget'],flush=True)
    # JSON consistently encodes detection tuples as lists.
    bind(HERE/(stage+'.json'),json.loads(json.dumps(report)))
    print('seconds',stage,round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=ORDER)
    parser.add_argument('--device',choices=('cpu','mps','cuda'),default='mps')
    for name in WEIGHTS: parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    if args.device=='mps' and args.stage!='lock': torch.mps.set_per_process_memory_fraction(.50)
    run(args.stage,vars(args),args.device)
