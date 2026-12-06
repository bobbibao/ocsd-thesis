"""One internally targeted crop-conditioned SDEdit proposal per H2 development image."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import cv2
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = PARENT.parents[1]
sys.path.insert(0, str(ROOT))
from ocsd import dense_study
from ocsd.data import load_scene
from ocsd.method import img2img_start
from ocsd.methods import sdedit
from ocsd.provenance import atomic_json, file_hash
from ocsd.sketch import paste_back, sketch_to_control, square_crop
from ocsd.vision import GroundingDINO, CLIPScorer, OWLv2
from reports.m2_framing_preflight import pilot
from reports.m5_routing_dev.clip_router import SHA_WEIGHTS
from reports.m5_routing_dev.repair import matches, infer, summarize, write_image
from tools.routed_generation import _Margins
from tools.routed_placement import allowed_region
from tools.verify_m2_replay import WEIGHTS

STRENGTH = .55
STEPS = 20
MARGIN = .35
FEATHER_PX = 3
SOURCE = PARENT/'redraw/four'
RULE = dict(
    population='All 12 frozen H2 four-slot-plus-redraw images, two seeds per scene. Development only.',
    routing='Measure the established CLIP expected-class minus strongest competing class/background cosine in each annotated slot at the CURRENT endpoint, same 224px crop, sign and text vocabulary. Route only the smallest margin; ties resolve to lower slot. No external detector input.',
    input='Current RGB pixels and the isolated target sketch are cropped with square_crop, margin .35 each side, to 512. White padding outside the source image. Caption names the requested instance and original setting.',
    diffusion='One SD1.5 + ControlNet Scribble DDIM SDEdit call per input. Encode current crop to its VAE posterior mean. Noise from CPU torch.Generator with seed 500009 + 1009*scene_image_seed + 17*target_slot. Twenty schedule steps, strength .55 (11 denoising updates), original guidance 7.5, unit ControlNet and frozen SD scene negative prompt.',
    blend='Project the generated patch back through its crop transform. Edit only the supplied target sketch-instance mask, subtracting every other GDINO-matched mask and detection box. Use distance to the permitted boundary for a three-pixel inward feather. Preserve all forbidden pixels exactly.',
    accept='Require changed pixels, strictly higher target CLIP margin under the same classifier and retention of all previously matched instance IDs under the frozen full-image GDINO .35 and class IoU .10. Otherwise keep original.',
    endpoint='Seal both selected final checksums and decisions for all 12 cases before opening the external scorer. OWLv2 .30/class-Hungarian IoU .10; aggregate within scene first, then across scenes. Publish gained/lost including off-target, paired interval, costs, and every proposal.',
)


def read(path):
    return json.loads(path.read_bytes())


def bind(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f'Frozen receipt differs: {path.name}')
        return
    atomic_json(path, obj)


def image(path, sha, mode='RGB'):
    if file_hash(path) != sha:
        raise ValueError(f'Input file changed: {path.name}')
    with Image.open(path) as im:
        return np.array(im.convert(mode))


def config():
    cfg = dense_study.configurations(dense_study.references()[0],fixed=True)[dense_study.ALTERNATE]
    return cfg.replace(steps=STEPS)


def inputs():
    records = read(SOURCE/'decisions.json')['rows']
    expected = {(p.name,k) for p in dense_study.pilot_scenes(2) for k in (0,1)}
    if len(records) != 12 or {(r['sid'],r['seed']) for r in records} != expected:
        raise ValueError('Incomplete H2 endpoint')
    return sorted(records, key=lambda r:(r['sid'],r['seed']))


def plan():
    cfg = config()
    if (cfg.height,cfg.width,cfg.guidance,cfg.obj_cn_scale)!=(512,512,7.5,1.):
        raise ValueError('Unexpected diffusion settings')
    checks = read(PARENT.parent/'m2_h2_replay/generation_protocol.json')['files']
    src = []
    for r in inputs():
        if file_hash(SOURCE/r['final']) != r['final_sha256']:
            raise ValueError('Source PNG differs')
        src.append(dict(sid=r['sid'],seed=r['seed'],path=r['final'],sha256=r['final_sha256'],gdino=r['final_gdino']))
    return dict(**RULE,source_sha256=file_hash(SOURCE/'decisions.json'),sources=src,
                manifest_sha256=file_hash(ROOT/'assets/heldout_v2/manifest.json'),weights={**WEIGHTS,'clip':SHA_WEIGHTS},
                sd_files=checks,steps=STEPS,strength=STRENGTH,margin=MARGIN,feather_pixels=FEATHER_PX,
                config=cfg.to_dict(),code={str(p.relative_to(ROOT)):file_hash(p) for p in
                    [Path(__file__),Path(pilot.__file__),ROOT/'tools/routed_generation.py',ROOT/'tools/routed_placement.py',
                     ROOT/'ocsd/methods.py',ROOT/'ocsd/sketch.py',ROOT/'ocsd/engine.py']})


def from_model(stage, weights):
    model_type, sha = {'route':(CLIPScorer,SHA_WEIGHTS),'prepare':(GroundingDINO,WEIGHTS['gdino']),
                       'gdino':(GroundingDINO,WEIGHTS['gdino']),'decide':(CLIPScorer,SHA_WEIGHTS),
                       'score':(OWLv2,WEIGHTS['owlv2'])}[stage]
    if file_hash(weights/'model.safetensors') != sha:
        raise ValueError('Detector checkpoint differs')
    return model_type('mps',str(weights))


def source(r):
    return image(SOURCE/r['path'],r['sha256'])


def stage_rows(name, expected_prev):
    rec = read(HERE/(name+'.json'))
    if rec['input_sha256'] != file_hash(HERE/(expected_prev+'.json')) or len(rec['rows'])!=12:
        raise ValueError(f'Stale {name} receipt')
    return rec['rows']


def save(name, prev, rows):
    if len(rows)!=12 or len({(r['sid'],r['seed']) for r in rows})!=12:
        raise ValueError('Partial H2 panel')
    atomic_json(HERE/(name+'.json'),dict(input_sha256=file_hash(HERE/(prev+'.json')),rows=rows))


def route(model,scenes):
    rows=[]
    for r in read(HERE/'protocol.json')['sources']:
        sc=scenes[r['sid']]
        scorer=_Margins(model,sc)
        pix=source(r)
        margins=[scorer.score(pix,o) for o in sc.objects]
        slot=min(range(sc.n), key=lambda i:(margins[i],i))
        obj=sc.objects[slot]
        stem=f"{sc.sid}_s{r['seed']}"
        rows.append(dict(**r,stem=stem,n=sc.n,slot=slot,cls=obj.cls,phrase=obj.phrase,
                         prompt=f"a photo of a single {obj.phrase} {sc.bg}, natural lighting, realistic photograph",
                         margins=margins,noise_seed=500009+1009*r['seed']+17*slot))
    bind(HERE/'route.json',dict(input_sha256=file_hash(HERE/'protocol.json'),rows=rows))


def prepare(model,scenes):
    rows=[]
    for r in stage_rows('route','protocol'):
        sc=scenes[r['sid']]
        dets,check=infer(model,sc,source(r),.35)
        if matches(check)!=r['gdino']:
            raise ValueError(f"GDINO changed on {r['stem']}")
        allowed=allowed_region(sc,r['slot'],(dets,check)) & sc.objects[r['slot']].mask
        mp='masks/'+r['stem']+'.png'
        rows.append(dict(**r,mask_path=mp,mask_sha256=write_image(HERE/mp,allowed.astype(np.uint8)*255),
                         permitted_pixels=int(allowed.sum())))
    save('prepared','route',rows)


def composite(current, synthesized, info, allowed):
    """Invert the exact source crop transform and feather only into the protected target."""
    canvas=current.copy()
    sampled, footprint=paste_back(canvas,None,synthesized,np.ones(synthesized.shape[:2],bool),info)
    support=allowed & footprint
    distance=cv2.distanceTransform(support.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    alpha=np.minimum(distance/FEATHER_PX,1.)[...,None]
    out=np.rint((1-alpha)*current+alpha*sampled).clip(0,255).astype(np.uint8)
    if not np.array_equal(out[~allowed],current[~allowed]):
        raise ValueError('Protected pixels were altered')
    return out


def generate(weights,scenes):
    proto=read(HERE/'protocol.json')
    if any(file_hash(weights/f)!=h for f,h in proto['sd_files'].items()):
        raise ValueError('SD1.5 or Scribble weights changed')
    engine=pilot.load_engine(weights)
    engine.lora(False)
    cfg=config()
    rows=[]
    for r in stage_rows('prepared','route'):
        sc=scenes[r['sid']]
        obj=sc.objects[r['slot']]
        current=source(r)
        allowed=image(HERE/r['mask_path'],r['mask_sha256'],'L')>127
        initial,info=square_crop(current,obj.box,cfg.height,margin=MARGIN)
        scribble,control_info=square_crop(obj.sketch,obj.box,cfg.height,margin=MARGIN)
        if info!=control_info:
            raise ValueError('Sketch and RGB crop transforms differ')
        start=perf_counter()
        generated=sdedit(engine,initial,r['prompt'],r['noise_seed'],cfg,
                         control=engine.control_tensor(sketch_to_control(scribble)),
                         cn_scale=cfg.obj_cn_scale,strength=STRENGTH)
        if generated.dtype!=np.uint8 or generated.shape!=initial.shape or generated.std()<1.:
            raise ValueError('Invalid generated content')
        final=composite(current,generated,info,allowed)
        crop='crops/'+r['stem']+'.png'
        proposal='proposals/'+r['stem']+'.png'
        rows.append(dict(**r,crop_path=crop,crop_sha256=write_image(HERE/crop,generated),
                         proposal_path=proposal,proposal_sha256=write_image(HERE/proposal,final),
                         changed_pixels=int(np.any(final!=current,axis=2).sum()),
                         crop_info=vars(info),updates=STEPS-img2img_start(STEPS,STRENGTH),
                         sampling_seconds=perf_counter()-start))
        print(r['stem'],r['slot'],'proposal stored',flush=True)
        torch.mps.empty_cache()
    save('proposals','prepared',rows)


def gdino(model,scenes):
    rows=[]
    for r in stage_rows('proposals','prepared'):
        pix=image(HERE/r['proposal_path'],r['proposal_sha256'])
        _,c=infer(model,scenes[r['sid']],pix,.35)
        found=matches(c)
        rows.append(dict(**r,proposed_gdino=found,retains_previous=set(r['gdino'])<=set(found)))
    save('internal','proposals',rows)


def decide(model,scenes):
    rows,finals=[],[]
    for r in stage_rows('internal','proposals'):
        pix=image(HERE/r['proposal_path'],r['proposal_sha256'])
        sc=scenes[r['sid']];s=r['slot']
        scorer=_Margins(model,sc)
        after=scorer.score(pix,sc.objects[s])
        origin=source(r)
        before=scorer.score(origin,sc.objects[s])
        if before!=r['margins'][s]:
            raise ValueError('Starting CLIP margin differed from the frozen routing decision')
        accepted=bool(r['changed_pixels'] and r['retains_previous'] and after>before)
        path='finals/'+r['stem']+'.png'
        sha=write_image(HERE/path,pix if accepted else origin)
        rows.append(dict(sid=r['sid'],seed=r['seed'],slot=s,changed_pixels=r['changed_pixels'],
                         gdino_before=r['gdino'],gdino_proposal=r['proposed_gdino'],
                         source_sha256=r['sha256'],proposal_sha256=r['proposal_sha256'],
                         accepted=accepted,margin_before=before,margin_proposal=after,final_sha256=sha))
        finals.append(dict(sid=r['sid'],seed=r['seed'],slot=s,path=path,sha256=sha))
    save('decisions','internal',rows)
    atomic_json(HERE/'final_manifest.json',dict(decisions_sha256=file_hash(HERE/'decisions.json'),
                                               protocol_sha256=file_hash(HERE/'protocol.json'),cases=finals))


def score(model,scenes):
    seal=read(HERE/'final_manifest.json')
    if (seal['decisions_sha256']!=file_hash(HERE/'decisions.json') or len(seal['cases'])!=12
            or seal['protocol_sha256']!=file_hash(HERE/'protocol.json')):
        raise ValueError('Incomplete final decisions')
    finals={(r['sid'],r['seed']):r for r in seal['cases']}
    archived={(r['sid'],r['seed']):r['redraw'] for r in read(SOURCE/'result.json')['rows']}
    decisions={(r['sid'],r['seed']):r for r in stage_rows('decisions','internal')}
    rows=[]
    for r in stage_rows('route','protocol'):
        key=r['sid'],r['seed']
        sc=scenes[key[0]]
        d=finals[key]
        origin=source(r);final=image(HERE/d['path'],d['sha256'])
        before=matches(infer(model,sc,origin,.30)[1])
        if before!=archived[key]:
            raise ValueError(f'External baseline differs on {key}')
        after=before if np.array_equal(origin,final) else matches(infer(model,sc,final,.30)[1])
        rows.append(dict(sid=key[0],seed=key[1],n=sc.n,baseline=before,roi=after,targeted=[r['slot']],
                         accepted=decisions[key]['accepted'],gained=sorted(set(after)-set(before)),
                         lost=sorted(set(before)-set(after))))
    metrics={arm:summarize(rows,arm) for arm in ('baseline','roi')}
    budget=dict(proposals=len(rows),accepted=sum(r['accepted'] for r in rows),
                targeted_misses_before=sum(r['targeted'][0] not in r['baseline'] for r in rows),
                DDIM_updates=12*(STEPS-img2img_start(STEPS,STRENGTH)))
    atomic_json(HERE/'result.json',dict(final_manifest_sha256=file_hash(HERE/'final_manifest.json'),
                decisions_sha256=seal['decisions_sha256'],protocol_sha256=seal['protocol_sha256'],
                metrics=metrics,rows=rows,budget=budget))
    print(metrics,budget,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('lock','route','prepare','generate','gdino','decide','score'))
    parser.add_argument('weights',type=Path,nargs='?')
    args=parser.parse_args()
    protocol=plan()
    if args.stage=='lock':
        bind(HERE/'protocol.json',protocol)
        sys.exit()
    if read(HERE/'protocol.json')!=json.loads(json.dumps(protocol)):
        raise ValueError('Study changed after lock')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.mps.set_per_process_memory_fraction(.46)
    cv2.setNumThreads(1)
    scenes={p.name:load_scene(str(p)) for p in dense_study.pilot_scenes(2)}
    start=perf_counter()
    if args.stage=='generate':
        generate(args.weights,scenes)
    else:
        fn={'route':route,'prepare':prepare,'gdino':gdino,'decide':decide,'score':score}[args.stage]
        fn(from_model(args.stage,args.weights),scenes)
    stamp=HERE/'timing.json'
    times=read(stamp) if stamp.exists() else {}
    times[args.stage]=perf_counter()-start
    atomic_json(stamp,times)
