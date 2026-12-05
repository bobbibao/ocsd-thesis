"""Predeclared H2 test of tight-SAM aspect-preserving placement on residual misses."""
import argparse
from functools import lru_cache
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import gettempdir
from time import perf_counter

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import cv2
import numpy as np
from PIL import Image
import torch

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
ROOT=PARENT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PARENT))
from clip_router import SHA_WEIGHTS
from repair import infer, matches, scene_data, summarize, write_image
from ocsd.provenance import atomic_json, file_hash
from ocsd.vision import GroundingDINO, CLIPScorer, OWLv2
from tools.routed_generation import _Margins
from tools.routed_placement import allowed_region, choose_refit, fit_donor
from tools.verify_m2_replay import WEIGHTS

RULE=dict(
    population='All six H2 development scenes and both seeds, starting from four-slot plus fresh redraw.',
    target='All GDINO-.35 missing instance IDs at the starting state in ascending slot order. Skip any incidentally recovered earlier in the same image.',
    donors='Original wide-frame draw and seed-1010+17*slot draw, in this order. Freeze the two M2 RGB/SAM checksums per unique target. No new image generation.',
    pose='Crop to the tight SAM-mask bbox and scale uniformly to fit within the annotated target box. Centre without rotation. RGB times alpha and alpha are interpolated bilinearly and filtered over a 1px radius before compositing.',
    protect='Exclude all other currently GDINO-matched sketch masks and detection boxes. Apply the proposal only inside the annotated target box and permitted region.',
    accept='Require changed pixels, retention of every previously GDINO-matched slot and either a newly matched target or strict gain in the local CLIP margin. Among eligible proposals, prefer target matched, then larger target margin, then original draw. Otherwise keep current image.',
    endpoints='At every visit infer GDINO for the current image and both proposed images. CLIP uses the published 28 QuickDraw classes plus scene background. Seal all selected PNG hashes first; then report twelve paired OWLv2 .30 / class-Hungarian IoU .10 observations including all gains and losses and cluster-bootstrap interval. H2 is development.'
)
DRAWS=('original','fresh')


def read(path):
    return json.loads(path.read_bytes())


def sealed(path, obj):
    if path.exists() and read(path)!=obj:
        raise ValueError(f'Prior lock differs: {path.name}')
    atomic_json(path,obj)


def pixels(path, sha, mode='RGB'):
    if file_hash(path)!=sha:
        raise ValueError(f'File changed: {path.name}')
    with Image.open(path) as im:
        return np.array(im.convert(mode))


def protocol():
    sources=['redraw/four/decisions.json','redraw/four/route.json','redraw/four/protocol.json','redraw/masks.json']
    return dict(**RULE, source_files={f:file_hash(PARENT/f) for f in sources},
                dataset_sha256=file_hash(ROOT/'assets/heldout_v2/manifest.json'),
                code_sha256=file_hash(__file__), placement_sha256=file_hash(ROOT/'tools/routed_placement.py'),
                internal_clip_source_sha256=hashlib.sha256(inspect.getsource(_Margins).encode()).hexdigest(),
                checkpoints={**WEIGHTS, 'clip':SHA_WEIGHTS})


def routes():
    old=read(PARENT/'redraw/four/route.json')['cases']
    dec=read(PARENT/'redraw/four/decisions.json')['rows']
    cases_by_key={(r['sid'],r['seed']):r for r in old}
    expected={(p.name,s) for p in __import__('ocsd.dense_study',fromlist=['pilot_scenes']).pilot_scenes(2) for s in (0,1)}
    if len(dec)!=12 or len(old)!=12 or set(cases_by_key)!=expected or {(r['sid'],r['seed']) for r in dec}!=expected:
        raise ValueError('Incomplete starting panel')
    cases=[]
    for d in sorted(dec,key=lambda r:(r['sid'],r['seed'])):
        key=d['sid'],d['seed']
        n=cases_by_key[key]['n']
        src='redraw/four/'+d['final']
        if file_hash(PARENT/src)!=d['final_sha256']:
            raise ValueError('Source image changed')
        cases.append(dict(sid=key[0],seed=key[1],n=n,input_path=src,source_sha256=d['final_sha256'],
                          matched=d['final_gdino'],missing=sorted(set(range(n))-set(d['final_gdino']))))
    donor_keys=sorted({(r['sid'],i) for r in cases for i in r['missing']})
    fresh={(r['sid'],r['slot']):r for r in read(PARENT/'redraw/masks.json')['rows']}
    original={}
    for f, mask_file in ((PARENT.parent/'m2_h2_replay/generation_results.json',PARENT.parent/'m2_h2_replay/masks/masks.json'),
                         (PARENT/'generation_results.json',PARENT/'masks/masks.json')):
        rgb_rows={r['filename']:r for r in read(f)['rows']}
        for r in read(mask_file)['rows']:
            fn=r.get('filename') or r.get('stem','')+'.png'
            if fn not in rgb_rows or not fn.endswith('_framed_1.png'):
                continue
            c=rgb_rows[fn]
            donor_key=(c['sid'],c.get('slot',c.get('idx')))
            original[donor_key]=(f.parent/'crops'/fn,mask_file.parent/fn,c['sha256'],r['mask_sha256'])
    donors=[]
    for sid,slot in donor_keys:
        r=fresh[sid,slot]
        files={'original':original[sid,slot],'fresh':(PARENT/'redraw/crops'/r['filename'],
                PARENT/'redraw/masks'/r['filename'],r['sha256'],r['mask_sha256'])}
        record=dict(sid=sid,slot=slot)
        for name,(im,mask,im_sha,mask_sha) in files.items():
            if file_hash(im)!=im_sha or file_hash(mask)!=mask_sha:
                raise ValueError(f'Wrong archived donor {sid}/{slot}/{name}')
            record[name]=dict(rgb=str(im.relative_to(ROOT)),mask=str(mask.relative_to(ROOT)),
                              rgb_sha256=im_sha,mask_sha256=mask_sha)
        donors.append(record)
    return dict(protocol_sha256=file_hash(HERE/'protocol.json'),cases=cases,donors=donors)


def scratch():
    return Path(gettempdir())/('ocsd_refit_'+file_hash(HERE/'protocol.json')[:16])


def tree_stage(weights, plan):
    model=GroundingDINO('mps',str(weights))
    scenes=scene_data()
    bank={(d['sid'],d['slot']):d for d in plan['donors']}
    @lru_cache(maxsize=32)
    def donor(sid,slot,name):
        d=bank[sid,slot][name]
        return pixels(ROOT/d['rgb'],d['rgb_sha256']), pixels(ROOT/d['mask'],d['mask_sha256'],'L')>127
    grouped=[]
    for r in plan['cases']:
        scene=scenes[r['sid']]
        source=pixels(PARENT/r['input_path'],r['source_sha256'])
        stem=f"{scene.sid}_s{r['seed']}"
        nodes,transitions={},{}
        threshold=.35
        def visit(current,state,label,j):
            found=matches(state[1])
            if label not in nodes:
                file=stem+'_'+label+'.png'
                digest=write_image(scratch()/file,current)
                nodes[label]=dict(sha256=digest,file=file,matched=found)
            if j==len(r['missing']):
                return
            slot=r['missing'][j]
            transition=transitions.setdefault(label,{})
            if slot in found:
                transition[str(slot)]={'skip':True}
                visit(current,state,label,j+1)
                return
            gate=allowed_region(scene,slot,state)
            alternatives=[]
            for name in DRAWS:
                im,mask=donor(scene.sid,slot,name)
                proposal,audit=fit_donor(current,im,mask,scene.objects[slot].box,gate)
                next_state=infer(model,scene,proposal,threshold) if audit['changed_pixels'] else state
                next_matches=matches(next_state[1])
                node=f'{label}_{slot}{name[0]}'
                alternatives.append(dict(donor=name,node=node,retained_all=set(found)<=set(next_matches),
                                         target_matched=slot in next_matches,**audit))
                visit(proposal,next_state,node,j+1)
            transition[str(slot)]={'alternatives':alternatives}
            # Rejection also leaves a valid branch for later original targets.
            visit(current,state,label,j+1)
        initial=infer(model,scene,source,threshold)
        if matches(initial[1])!=r['matched']:
            raise ValueError('Starting GDINO slot set differs')
        visit(source,initial,'source',0)
        grouped.append(dict(sid=scene.sid,seed=r['seed'],nodes=nodes,transitions=transitions))
        print(stem,len(nodes),'internal states',flush=True)
    atomic_json(HERE/'tree.json',dict(route_sha256=file_hash(HERE/'route.json'),cases=grouped))


def decisions_stage(weights,plan):
    tree=read(HERE/'tree.json')
    if tree['route_sha256']!=file_hash(HERE/'route.json'):
        raise ValueError('GDINO tree does not match the route')
    by_key={(r['sid'],r['seed']):r for r in tree['cases']}
    clip=CLIPScorer('mps',str(weights))
    scenes=scene_data()
    rows,finals=[],[]
    for r in plan['cases']:
        sid,seed=r['sid'],r['seed']
        scene=scenes[sid]
        obj=by_key[sid,seed]
        node='source'
        steps=[]
        scorer=_Margins(clip,scene) if r['missing'] else None
        def image(name):
            desc=obj['nodes'][name]
            return pixels(scratch()/desc['file'],desc['sha256'])
        for slot in r['missing']:
            transition=obj['transitions'][node][str(slot)]
            if transition.get('skip'):
                steps.append(dict(slot=slot,skipped=True))
                continue
            prior=scorer.score(image(node),scene.objects[slot])
            candidates=[]
            for item in transition['alternatives']:
                margin=scorer.score(image(item['node']),scene.objects[slot])
                candidates.append(dict(**item,margin=margin))
            name=choose_refit(prior,candidates)
            steps.append(dict(slot=slot,source_node=node,margin_before=prior,chosen=name,candidates=candidates))
            if name is not None:
                node=next(c['node'] for c in candidates if c['donor']==name)
        path=f'finals/{sid}_s{seed}.png'
        sha=write_image(HERE/path,image(node))
        if sha!=obj['nodes'][node]['sha256']:
            raise ValueError('Selected state pixels changed')
        found=obj['nodes'][node]['matched']
        rows.append(dict(sid=sid,seed=seed,source_sha256=r['source_sha256'],steps=steps,final_node=node,
                         final_sha256=sha,gdino_slots=found))
        finals.append(dict(sid=sid,seed=seed,path=path,sha256=sha,gdino_slots=found))
    atomic_json(HERE/'decisions.json',dict(route_sha256=file_hash(HERE/'route.json'),
                protocol_sha256=file_hash(HERE/'protocol.json'),tree_sha256=file_hash(HERE/'tree.json'),cases=rows))
    atomic_json(HERE/'final_manifest.json',dict(decisions_sha256=file_hash(HERE/'decisions.json'),cases=finals))


def score_stage(weights,plan):
    seal=read(HERE/'final_manifest.json')
    if seal['decisions_sha256']!=file_hash(HERE/'decisions.json') or len(seal['cases'])!=12:
        raise ValueError('Incomplete final selection')
    selected={(r['sid'],r['seed']):r for r in seal['cases']}
    ref={(r['sid'],r['seed']):r['redraw'] for r in read(PARENT/'redraw/four/result.json')['rows']}
    scenes=scene_data()
    owl=OWLv2('mps',str(weights))
    rows=[]
    for r in plan['cases']:
        key=r['sid'],r['seed']
        scene=scenes[key[0]]
        d=selected[key]
        source=pixels(PARENT/r['input_path'],r['source_sha256'])
        final=pixels(HERE/d['path'],d['sha256'])
        baseline=matches(infer(owl,scene,source,.30)[1])
        if baseline!=ref[key]:
            raise ValueError(f'Baseline OWLv2 mismatch {key}')
        end=baseline if np.array_equal(source,final) else matches(infer(owl,scene,final,.30)[1])
        rows.append(dict(sid=key[0],seed=key[1],n=scene.n,baseline=baseline,refit=end,targeted=r['missing'],
                         gained=sorted(set(end)-set(baseline)),lost=sorted(set(baseline)-set(end))))
    stats={arm:summarize(rows,arm) for arm in ('baseline','refit')}
    steps=[s for r in read(HERE/'decisions.json')['cases'] for s in r['steps'] if not s.get('skipped')]
    atomic_json(HERE/'result.json',dict(protocol_sha256=file_hash(HERE/'protocol.json'),
                final_manifest_sha256=file_hash(HERE/'final_manifest.json'),decisions_sha256=seal['decisions_sha256'],
                budget=dict(targets=sum(len(r['missing']) for r in plan['cases']),fresh_denoising_calls=0,
                            proposals=2*len(steps),accepted=sum(s['chosen'] is not None for s in steps)),
                metrics=stats,rows=rows))
    print(stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['lock','tree','decide','score'])
    p.add_argument('weights',type=Path,nargs='?')
    args=p.parse_args()
    if args.stage=='lock':
        sealed(HERE/'protocol.json',protocol())
        sealed(HERE/'route.json',routes())
    else:
        plan=read(HERE/'route.json')
        if protocol()!=read(HERE/'protocol.json') or routes()!=plan:
            raise ValueError('Lock changed')
        required={'tree':WEIGHTS['gdino'],'decide':SHA_WEIGHTS,'score':WEIGHTS['owlv2']}
        if file_hash(args.weights/'model.safetensors')!=required[args.stage]:
            raise ValueError('Checkpoint differs')
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.mps.set_per_process_memory_fraction(.46)
        cv2.setNumThreads(1)
        start=perf_counter()
        {'tree':tree_stage,'decide':decisions_stage,'score':score_stage}[args.stage](args.weights,plan)
        stamp=HERE/'timing.json'
        timing=read(stamp) if stamp.exists() else {}
        timing[args.stage]=perf_counter()-start
        atomic_json(stamp,timing)
