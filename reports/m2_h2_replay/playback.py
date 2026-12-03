"""Retrospective paired insertion into the 12 archived H2 final images. OWLv2 scored last."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import cv2
import numpy as np
from PIL import Image
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from ocsd import dense_study as study
from ocsd.data import load_scene
from ocsd.matching import consistency, verify_score
from ocsd.method import ObjectResult, compose_foreground, protect_regions
from ocsd.provenance import file_hash, atomic_json
from ocsd.sketch import square_crop
from ocsd.vision import GroundingDINO, OWLv2

ARCHIVE='3844b809c0eb74d8bdf3f7ad2cc7ee6adca4fd3b985de56519af879cc9c4754e'
ARMS=('old','framed')
PLAN=dict(source=ARCHIVE, scope='H2 retrospective diagnostic after failed H2 gate. Twelve selected final images, no overwriting originals.',
          input_rule='All and only final_missing_ids in each locked Grounding DINO log; no external detector used to target or to choose a proposal.',
          objects='Use raw draw 1, M2 seed 0, each target from its own H2 sketch. Compare ordinary and framed second-draw sources, production GDINO/SAM masks, own crop coordinates, production placement search and overlap order.',
          operation='Paste the new foreground into the archived complete image, protecting matched sketch masks and Grounding DINO boxes. This local test omits latent denoising and the primary/alternate ranker. Each arm tested independently.',
          acceptance='Accept one grouped insertion only when internal Grounding DINO verify_score strictly increases and no previously matched slot is lost. Empty target set returns archived image. Lock all decisions before external scoring.',
          endpoint='Same full-image OWLv2 0.30, same class matching IoU 0.10, equal weight per scene after averaging its two seeds. Report ungated diagnosis and accepted images. Stronger signal needs framed > old and > archived, with no claim of fresh holdout performance.')

def image_rgb(path):
    with Image.open(path) as im:return np.array(im.convert('RGB'))

def case(archive, choice):
    sid,seed=choice['sid'],choice['seed']
    stem='h2/outputs/quickdraw/{selected}/{sid}_s{seed}'.format(**choice)
    blob=archive.read(stem+'.png')
    assert hashlib.sha256(blob).hexdigest()==choice['image_sha256']
    log=json.loads(archive.read(stem+'.json'))
    scene=load_scene(str(ROOT/'assets/heldout_v2/quickdraw'/sid))
    return scene,log,image_rgb(io.BytesIO(blob))

def slots(check):
    return [i for i,(j,_) in enumerate(check['matched']) if j>=0]

def insert_and_lock(z, model):
    plan=json.loads(z.read('protocol.json'))
    cfg=study.configurations(study.references()[0],fixed=True)[study.ALTERNATE]
    decisions=[]
    for choice in json.loads(z.read('h2/choices.json')):
        scene,log,bg=case(z,choice)
        stem=f"{scene.sid}_s{choice['seed']}"
        classes=[o.cls for o in scene.objects]
        dets=model(bg,classes,thr=log['cfg']['verify_thr'])
        before=consistency(scene,dets,.10)
        miss=sorted(set(range(scene.n))-set(slots(before)))
        if miss!=sorted(log['donor_repair']['final_missing_ids']):
            raise ValueError(f"GDINO differs from frozen Colab state: {stem}")
        for arm in ARMS:
            row=dict(sid=scene.sid,seed=choice['seed'],arm=arm,target=miss,archived_gdino=slots(before),changed_pixels=0,accepted=False)
            proposed=bg
            if miss:
                objects=[None]*scene.n
                for i in miss:
                    name=f'{scene.sid}_{i}_{arm}_1.png'
                    rgb=image_rgb(HERE/'crops'/name)
                    with Image.open(HERE/'masks'/name) as im:mask=np.array(im.convert('L'))>127
                    o=scene.objects[i]
                    sk,info=square_crop(o.sketch,o.box,512,margin=.35 if arm=='framed' else .12)
                    objects[i]=ObjectResult(rgb,mask,info,0.,2,sk,candidate_index=1)
                fg,placed,covered=compose_foreground(scene,objects,cfg)
                edit=protect_regions(covered,[o.mask for o in scene.objects],before,dets)
                proposed=np.where(edit[...,None],fg,bg)
                after=consistency(scene,model(proposed,classes,thr=log['cfg']['verify_thr']),.10)
                after_slots=slots(after)
                row.update(gdino_proposed=after_slots, changed_pixels=int(np.any(bg!=proposed,axis=2).sum()),
                           added_pixels_by_slot={i:int((placed[i]&edit).sum()) for i in miss},
                           accepted=bool(verify_score(after)>verify_score(before) and set(slots(before))<=set(after_slots)))
            out=HERE/'proposals'/arm/(stem+'.png');out.parent.mkdir(exist_ok=True,parents=True)
            Image.fromarray(proposed).save(out)
            row['proposal_sha256']=file_hash(out)
            decisions.append(row)
    atomic_json(HERE/'internal_decisions.json',decisions)

def evaluate(z, model):
    panel={(row['method'],row['sid'],int(row['seed'])):json.loads(row['matched_slots']) for row in csv.DictReader(io.StringIO(z.read('h2/arm_scores.csv').decode()))}
    decisions={(r['sid'],r['seed'],r['arm']):r for r in json.loads((HERE/'internal_decisions.json').read_text())}
    results=[]
    for choice in json.loads(z.read('h2/choices.json')):
        scene,log,bg=case(z,choice)
        seed=choice['seed']
        classes=[o.cls for o in scene.objects]
        old=slots(consistency(scene,model(bg,classes,thr=.3),.1))
        if old!=panel[choice['selected'],scene.sid,seed]:raise ValueError(f"OWLv2 differs for {scene.sid}/{seed}")
        row=dict(sid=scene.sid,seed=seed,n=scene.n,original=old)
        for arm in ARMS:
            d=decisions[scene.sid,seed,arm]
            img=HERE/'proposals'/arm/f'{scene.sid}_s{seed}.png'
            assert file_hash(img)==d['proposal_sha256']
            found=slots(consistency(scene,model(image_rgb(img),classes,thr=.30),.1)) if d['changed_pixels'] else old
            row[arm+'_proposal']=found
            row[arm]=found if d['accepted'] else old
        results.append(row)
    metrics={}
    for name in ('original','old','framed','old_proposal','framed_proposal'):
        by_scene={}
        for row in results:by_scene.setdefault(row['sid'],[]).append(len(row[name])/row['n'])
        metrics[name]=dict(opr=float(np.mean([np.mean(v) for v in by_scene.values()])),raw=sum(len(r[name]) for r in results),
                           gained=sum(len(set(r[name])-set(r['original'])) for r in results),
                           lost=sum(len(set(r['original'])-set(r[name])) for r in results))
    atomic_json(HERE/'playback_result.json',dict(decisions_sha256=file_hash(HERE/'internal_decisions.json'), metrics=metrics, rows=results))
    print(metrics,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['plan','insert','score'])
    parser.add_argument('archive',type=Path)
    parser.add_argument('weights',type=Path,nargs='?')
    args=parser.parse_args()
    assert file_hash(args.archive)==ARCHIVE
    protocol=HERE/'playback_protocol.json'
    if args.stage=='plan':
        atomic_json(protocol,PLAN)
    else:
        assert json.loads(protocol.read_text())==PLAN
        torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
        torch.mps.set_per_process_memory_fraction(.46)
        with ZipFile(args.archive) as z:
            if args.stage=='insert':insert_and_lock(z,GroundingDINO('mps',str(args.weights)))
            else:evaluate(z,OWLv2('mps',str(args.weights)))
