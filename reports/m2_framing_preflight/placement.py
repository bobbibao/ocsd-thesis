"""Development diagnostic: compare raw M2 draw #1 after segmentation and placement at scene scale."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import cv2
import numpy as np
from PIL import Image
import torch

from pilot import HERE, ROOT, P, load_engine
from ocsd import dense_study, method
from ocsd.data import load_scene
from ocsd.matching import match_objects
from ocsd.sketch import square_crop, sketch_to_control
from ocsd.vision import OWLv2

OUT = HERE/"placement"
CASES = defaultdict(list)
for sid, slot in P["cases"]:
    CASES[sid].append(slot)

def config():
    p, _ = dense_study.references()
    return dense_study.configurations(p, fixed=True)[dense_study.ALTERNATE]

def scene_for(sid):
    return load_scene(str(ROOT/"assets/heldout_v3/quickdraw"/sid))

def lock():
    OUT.mkdir(exist_ok=True)
    plan = dict(cases=dict(CASES),seed=0,steps=config().steps,arms=["backdrop","old","framed"],
                rule="Each scene starts from one shared SD1.5 + scribble ControlNet scene-caption backdrop. Overlay fixed M2 draw 1 for all specified slots in that scene using their actual GDINO+SAM masks and production occlusion/placement grid. Other slots have no M2 overlay. No M3, M4 refinement or M5 repair.",
                endpoint="Full 512x512 OWLv2 .30; canonical one-to-one same-class matching IoU .10 for all slots. Prespecified useful direction: framed gains more target slots than it loses vs old and preserves all previously matched nontargets. Report cases and both gains/losses regardless. This is a stage-level mechanistic test.")
    path=OUT/"protocol.json"
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError("protocol changed")
    path.write_text(json.dumps(plan,indent=2)+"\n")

def backdrop(weights):
    eng=load_engine(weights)
    cfg=config()
    for sid in CASES:
        scene=scene_for(sid)
        destination=OUT/f"{sid}_backdrop.png"
        if destination.exists():continue
        control=eng.control_tensor(sketch_to_control(scene.sketch))
        eng.lora(False)
        pixels=method.sample(eng,[scene.caption],[0],cfg,control,cfg.cn_scale)[0]
        if pixels.shape!=(512,512,3) or pixels.std()<1:raise RuntimeError(sid)
        Image.fromarray(pixels).save(destination)
        torch.mps.empty_cache()
        print("Generated",sid,flush=True)

def target_hits(model, image, gt):
    dets=model(image, [name for name,_ in gt], thr=.30)
    return [i for i,(j,_) in enumerate(match_objects(gt,dets,.10)) if j>=0]

def evaluate(weights):
    model=OWLv2("mps",str(weights))
    cfg=config()
    cases=[]
    for sid,slots in CASES.items():
        scene=scene_for(sid)
        gt=[(obj.cls,obj.box) for obj in scene.objects]
        with Image.open(OUT/f"{sid}_backdrop.png") as im:bg=np.array(im.convert("RGB"))
        hits={"backdrop":target_hits(model,bg,gt)}
        crops=[]
        for arm in ("old","framed"):
            sources=[None]*scene.n
            for idx in slots:
                prefix=f"{sid}_{idx}_{arm}_1"
                with Image.open(HERE/(prefix+".png")) as im: rgb=np.array(im.convert("RGB"))
                with Image.open(HERE/"masks"/(prefix+".png")) as im: mask=np.array(im.convert("L"))>127
                obj=scene.objects[idx]
                sketch,info=square_crop(obj.sketch,obj.box,512,margin=.35 if arm=="framed" else .12)
                masked=np.where(mask[...,None],rgb,255).astype(np.uint8)
                crop_hits=model(masked,[n for n,_ in gt],thr=.30)
                j,iou=match_objects([(obj.cls,info.scene_to_crop(obj.box))],crop_hits,.10)[0]
                crops.append(dict(slot=idx,arm=arm,matched=j>=0,iou=iou,mask_fraction=float(mask.mean())))
                sources[idx]=method.ObjectResult(rgb,mask,info,0.,2,sketch,candidate_index=1)
            fg,_,cover=method.compose_foreground(scene,sources,cfg)
            canvas=np.where(cover[...,None],fg,bg)
            hits[arm]=target_hits(model,canvas,gt)
            Image.fromarray(canvas).save(OUT/f"{sid}_{arm}.png")
        cases.append(dict(sid=sid,slots=slots,n=scene.n,masked_crops=crops,matched_slots=hits))
    path=OUT/"outcomes.json"
    path.write_text(json.dumps(cases,indent=2)+"\n")
    print([(r["sid"],r["slots"],r["matched_slots"]) for r in cases],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["backdrop","measure"])
    parser.add_argument("weights",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.mps.set_per_process_memory_fraction(.46)
    lock()
    (backdrop if args.stage=="backdrop" else evaluate)(args.weights)
