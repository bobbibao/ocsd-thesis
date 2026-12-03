"""Run the predeclared four-slot H3 M2 probe. Store the protocol next to this script."""
from pathlib import Path
from unittest.mock import patch
import argparse, hashlib, json, os, sys, time
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
import cv2
from ocsd import method, dense_study
from ocsd.data import load_scene
from ocsd.engine import Engine
from ocsd.matching import match_objects
from ocsd.sketch import square_crop

P = json.loads((HERE / "protocol.json").read_text())

def load_engine(weights):
    from transformers import CLIPTokenizer, CLIPTextModel
    from diffusers import UNet2DConditionModel, DDIMScheduler, AutoencoderKL, ControlNetModel
    sd = weights / 'sd'
    tok = CLIPTokenizer.from_pretrained(str(sd / 'tokenizer'))
    te = CLIPTextModel.from_pretrained(str(sd / 'text_encoder'), variant='fp16', dtype=torch.float32).to('mps')
    half = dict(variant='fp16', torch_dtype=torch.float16)
    unet = UNet2DConditionModel.from_pretrained(str(sd / 'unet'), **half).to('mps')
    vae = AutoencoderKL.from_pretrained(str(sd / 'vae'), **half).to('mps')
    scheduler = DDIMScheduler.from_pretrained(str(sd / 'scheduler'))
    cn = ControlNetModel.from_pretrained(str(weights / 'cn'), **half).to('mps')
    for m in (te, unet, vae, cn):
        m.eval().requires_grad_(False)
    eng = Engine(tok, te, unet, vae, scheduler, cn, None, 'mps', torch.float16)
    from diffusers.models.attention_processor import SlicedAttnProcessor
    for net in (unet, cn):
        net.set_attn_processor({name: SlicedAttnProcessor(1) if name.endswith("attn1.processor") else processor
                                for name, processor in net.attn_processors.items()})
    def cfg_serial(z, t, emb_c, emb_u, guidance, control=None, cn_scale=0., adapter_states=None):
        u = eng.unet_eps(z, t, emb_u, control, cn_scale, adapter_states, cond_flags=[False])
        c = eng.unet_eps(z, t, emb_c, control, cn_scale, adapter_states, cond_flags=[True])
        return u + guidance * (c - u)
    eng.cfg_eps = cfg_serial
    return eng

def generate(weights):
    eng = load_engine(weights)
    original = method.sample
    cfg = dense_study.configurations(dense_study.references()[0],fixed=True)[dense_study.ALTERNATE]
    assert cfg.K == 2 and cfg.obj_steps == 20 and cfg.height == 512
    for sid, idx in P['cases']:
        scene=load_scene(str(ROOT/'assets/heldout_v3/quickdraw'/sid))
        for arm in P['paired_arms']:
            prefix=f'{sid}_{idx}_{arm}'
            stamp=HERE/(prefix+'.json')
            if stamp.exists():continue
            started=time.monotonic()
            def capture(*args, **kwargs):
                print(f'Generating {prefix}', flush=True)
                changed = list(args)
                result = []
                for k in range(2):
                    source=HERE/f'{sid}_{idx}_old_0.png'
                    if arm == 'framed' and k == 0:
                        result.append(np.array(Image.open(source).convert('RGB')))
                        continue
                    changed[1] = [args[1][k]]
                    changed[2] = [args[2][k]]
                    changed[4] = args[4][k:k+1]
                    result.append(original(*changed, **kwargs)[0])
                    torch.mps.empty_cache()
                rgb=np.stack(result)
                assert rgb.shape == (2,512,512,3) and all(float(np.std(im)) > 1 for im in rgb)
                for k,im in enumerate(rgb):
                    Image.fromarray(im).save(HERE/f'{prefix}_{k}.png')
                return rgb
            with patch.object(method,'sample',capture):
                method.object_branch(eng,None,scene,cfg.replace(m2_frame_second=arm=='framed'),0,object_indices=[idx])
            stamp.write_text(json.dumps({'seconds':time.monotonic()-started, 'driver_gb':torch.mps.driver_allocated_memory()/2**30}))
            print(f'Completed {prefix}',stamp.read_text(),flush=True)
            torch.mps.empty_cache()

def score(weights):
    from ocsd.vision import OWLv2
    model=OWLv2('mps',str(weights))
    rows=[]
    for sid, idx in P['cases']:
        scene=load_scene(str(ROOT/'assets/heldout_v3/quickdraw'/sid)); obj=scene.objects[idx]
        for arm in P['paired_arms']:
            for k in (0,1):
                path=HERE/f'{sid}_{idx}_{arm}_{k}.png'
                img=np.array(Image.open(path).convert("RGB"))
                _,info=square_crop(obj.sketch,obj.box,512,margin=.35 if (arm=='framed' and k==1) else .12)
                x0,y0,x1,y1=obj.box
                gt=[(obj.cls,[(x0-info.x0)*512/info.side,(y0-info.y0)*512/info.side,(x1-info.x0)*512/info.side,(y1-info.y0)*512/info.side])]
                dets=model(img,[o.cls for o in scene.objects],thr=.3)
                j,iou=match_objects(gt,dets,.1)[0]
                d=dets[j] if j>=0 else None
                margin=None if d is None else min(d['box'][0],d['box'][1],512-d['box'][2],512-d['box'][3])/512
                rows.append(dict(sid=sid,idx=idx,cls=obj.cls,arm=arm,k=k,matched=j>=0,iou=float(iou),box=d['box'] if d else None,
                                 score=d['score'] if d else None,margin=margin,complete=bool(margin is not None and margin >=.05),
                                 png_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (HERE/'results.json').write_text(json.dumps(dict(protocol_sha256=hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest(),rows=rows),indent=2))
    for r in rows:
        if r['k']==1:print(r['sid'],r['idx'],r['arm'],r['matched'],r['complete'],r['margin'],flush=True)

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['generate','score'])
    parser.add_argument('weights',type=Path)
    args=parser.parse_args()
    torch.mps.set_per_process_memory_fraction(.46)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    (generate if args.stage=='generate' else score)(args.weights)
