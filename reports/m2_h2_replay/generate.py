"""Freeze selected H2 routes, then sample raw M2 draw 1 at its existing production seed."""
import argparse
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import cv2
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "m2_framing_preflight"))
from pilot import load_engine
from ocsd import method, dense_study
from ocsd.data import load_scene
from ocsd.provenance import atomic_json, digest, file_hash
from ocsd.sketch import square_crop


class Captured(Exception):
    """End object_branch immediately after generating raw pixels, prior to ranking."""


def freeze(archive, weights):
    if file_hash(archive) != "3844b809c0eb74d8bdf3f7ad2cc7ee6adca4fd3b985de56519af879cc9c4754e":
        raise ValueError("Unexpected archive")
    rows, keys = [], set()
    configs = dense_study.configurations(dense_study.references()[0], fixed=True)
    current = configs[dense_study.ALTERNATE]
    paths = dense_study.pilot_scenes(2)
    scenes = {p.name: load_scene(str(p)) for p in paths}
    with ZipFile(archive) as z:
        choices = json.loads(z.read("h2/choices.json"))
        old_plan = json.loads(z.read("protocol.json"))
        assert len(choices) == 12 and set((r["sid"],r["seed"]) for r in choices)=={(sid,seed) for sid in scenes for seed in (0,1)}
        for c in choices:
            sid, seed, arm = c["sid"], c["seed"], c["selected"]
            stem = f"h2/outputs/quickdraw/{arm}/{sid}_s{seed}"
            blob=z.read(stem+".json")
            log=json.loads(blob)
            assert digest(log["cfg"])==digest(old_plan["arms"][arm])==digest(configs[arm].to_dict())
            ids = log["donor_repair"]["final_missing_ids"]
            assert len(set(ids))==len(ids) and all(0<=i<scenes[sid].n for i in ids)
            assert log["sha256"]==c["image_sha256"]==hashlib.sha256(z.read(stem+".png")).hexdigest()
            rows.append(dict(sid=sid,seed=seed,selected=arm,final_missing_ids=ids,image_sha256=log["sha256"],log_sha256=hashlib.sha256(blob).hexdigest()))
            keys.update((sid,i) for i in ids)
    targets=[dict(sid=sid,slot=i,cls=scenes[sid].objects[i].cls,phrase=scenes[sid].objects[i].phrase,
                  draw_seed=17*i+1,scene_meta_sha256=file_hash(ROOT/"assets/heldout_v2/quickdraw"/sid/"scene.json"))
             for sid,i in sorted(keys)]
    assert current.K==2 and current.obj_steps==20 and current.height==current.width==512 and not current.m2_per_seed
    metadata=dict(archive_sha256=file_hash(archive),source_protocol_sha256=digest(old_plan),split="H2 retrospective development",
                  definition="All final_missing_ids in selected Grounding DINO logs. Draw index 1, scene-bank seed 0, before scoring/ranking.",
                  backend="Pinned fp16 SD1.5+scribble CN on Metal, fp16 CLIP source upcast to fp32, serial CFG and single-head-sliced self-attention. Draw 0 not generated, since the M2 draws denoise independently.",
                  selected_logs=rows,targets=targets,config=current.to_dict(),framed_option={"m2_frame_second":True},
                  generation_sha256=file_hash(__file__),production_sha256=file_hash(method.__file__),
                  local_engine_sha256=file_hash(HERE.parent/"m2_framing_preflight/pilot.py"),
                  model_revisions=old_plan["models"],
                  files={str(p.relative_to(weights)):file_hash(p) for p in sorted(weights.rglob("*.safetensors"))})
    out=HERE/"generation_protocol.json"
    if out.exists() and digest(json.loads(out.read_text()))!=digest(metadata):raise ValueError("Generation plan changed")
    if not out.exists():atomic_json(out,metadata)
    print("Frozen",len(targets),"targets",file_hash(out),flush=True)
    return targets,current,scenes,file_hash(out)


def run(args):
    targets,cfg,scenes,contract=freeze(args.archive,args.weights)
    rows=[]
    dst=HERE/"crops"
    dst.mkdir(exist_ok=True)
    original=method.sample
    eng=load_engine(args.weights)
    for target in targets:
        sid,slot=target["sid"],target["slot"]
        scene=scenes[sid]
        for arm in ("old","framed"):
            stem=f"{sid}_{slot}_{arm}_1"
            path=dst/(stem+".png"); receipt=dst/(stem+".json")
            if receipt.exists():
                old=json.loads(receipt.read_text())
                if old["generation_protocol_sha256"]==contract and path.is_file() and file_hash(path)==old["sha256"]:
                    rows.append(old);continue
            def capture(*a,**kw):
                assert a[2]==[17*slot,17*slot+1] and kw["steps"]==20 and a[4].shape[0]==2
                single=list(a)
                single[1]=[a[1][1]]; single[2]=[a[2][1]]; single[4]=a[4][1:2]
                pixels=original(*single,**kw)[0]
                if pixels.shape!=(512,512,3) or pixels.dtype!=np.uint8 or np.std(pixels)<1:raise RuntimeError(stem)
                temp=io.BytesIO(); Image.fromarray(pixels).save(temp,format="PNG")
                path.write_bytes(temp.getvalue())
                Image.open(path).verify()
                obj=scene.objects[slot]
                _,info=square_crop(obj.sketch,obj.box,512,margin=.35 if arm=="framed" else .12)
                row=dict(sid=sid,slot=slot,cls=obj.cls,arm=arm,filename=path.name,sha256=file_hash(path),
                         seed=single[2][0],prompt=single[1][0],crop_info=info.__dict__,generation_protocol_sha256=contract)
                atomic_json(receipt,row)
                rows.append(row)
                print("Saved",path.name,flush=True)
                raise Captured
            try:
                with patch.object(method,"sample",capture):
                    method.object_branch(eng,None,scene,cfg.replace(m2_frame_second=arm=="framed"),0,object_indices=[slot])
            except Captured: pass
            torch.mps.empty_cache()
    assert len(rows)==2*len(targets) and all(file_hash(dst/r["filename"])==r["sha256"] for r in rows)
    atomic_json(HERE/"generation_results.json",dict(generation_protocol_sha256=contract,rows=rows))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("weights",type=Path)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.mps.set_per_process_memory_fraction(.46)
    run(p.parse_args())
