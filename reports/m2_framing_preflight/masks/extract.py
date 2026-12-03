"""Recover the M2 masks on paired candidate-1 samples. Run boxes, then masks."""
import argparse
import json
import os
from pathlib import Path
import sys
import types

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
ROOT = SOURCE.parents[1]
sys.path.insert(0, str(ROOT))
from ocsd.data import load_scene
from ocsd.provenance import atomic_json, file_hash
from ocsd.sketch import bbox_of, mask_iou, square_crop
from ocsd.vision import GroundingDINO, SAM

MODEL_SHA = {"boxes": "5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21",
             "masks": "edfb0462392541fca9af44ff039bfb32dbd0c939997f3abb77a26e23af7afd7c"}


def split_heads(self, hidden_states, output_attentions=False):
    """Compute each global attention head in fp32, avoiding a 16-head 4096² bias."""
    assert not output_attentions and not self.training
    batch, h, w, channels = hidden_states.shape
    n = h * w
    heads = self.num_attention_heads
    qkv = self.qkv(hidden_states).reshape(batch, n, 3, heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.reshape(3, batch * heads, n, -1).unbind(0)
    units = []
    for i in range(batch * heads):
        qq = q[i:i+1]
        bias = self.get_decomposed_rel_pos(qq, self.rel_pos_h, self.rel_pos_w, (h,w), (h,w)).reshape(1,1,n,n)
        units.append(F.scaled_dot_product_attention(qq[:,None], k[i:i+1,None], v[i:i+1,None], attn_mask=bias)[0,0])
        torch.mps.synchronize()
        del bias
    output = torch.stack(units).reshape(batch,heads,h,w,-1).permute(0,2,3,1,4).reshape(batch,h,w,channels)
    return self.proj(output), None


class Processor:
    """Cast NumPy-normalised fp64 box coordinates on CPU before moving to Metal."""
    def __init__(self, processor):
        self.processor = processor
        self.image_processor = processor.image_processor

    def __call__(self, *args, **kwargs):
        batch = self.processor(*args, **kwargs)
        for key, tensor in list(batch.items()):
            if torch.is_tensor(tensor) and tensor.dtype == torch.float64:
                batch[key] = tensor.float()
        return batch


def run(stage, weights):
    if file_hash(weights / "model.safetensors") != MODEL_SHA[stage]:
        raise ValueError("Weights differ from the pinned checkpoint")
    model = (GroundingDINO if stage == "boxes" else SAM)("mps", str(weights))
    if stage == "masks":
        model.proc = Processor(model.proc)
        for i in model.model.config.vision_config.global_attn_indexes:
            layer = model.model.vision_encoder.layers[i].attn
            layer.forward = types.MethodType(split_heads, layer)
    source = json.loads((SOURCE / "results.json").read_text())
    boxes = json.loads((HERE / "boxes.json").read_text()) if stage == "masks" else {}
    rows = []
    for r in source["rows"]:
        if r["k"] != 1:
            continue
        slot, sid, arm = r["idx"],r["sid"],r["arm"]
        scene = load_scene(str(ROOT/"assets/heldout_v3/quickdraw"/sid))
        obj = scene.objects[slot]
        stem = f"{sid}_{slot}_{arm}_1"
        path = SOURCE / (stem + ".png")
        if file_hash(path) != r["png_sha256"]:
            raise ValueError("Changed M2 source image")
        image = np.array(Image.open(path).convert("RGB"))
        raw, info = square_crop((obj.mask*255).astype("uint8"), obj.box,512,
                                margin=.35 if arm=="framed" else .12,fill=0)
        target = raw>127
        row = dict(sid=sid, slot=slot, cls=obj.cls, arm=arm, stem=stem, image_sha256=r["png_sha256"], frame=info.__dict__)
        if stage == "boxes":
            dets = model(image,[obj.cls],thr=.25)
            d = max(dets,key=lambda d:d["score"]) if dets else None
            coords, score = (d["box"],d["score"]) if d else (bbox_of(target),0.)
            row.update(box=[float(v) for v in coords], confidence=float(score), fallback_box=d is None)
        else:
            b = next(b for b in boxes["rows"] if b["stem"]==stem)
            assert b["image_sha256"]==row["image_sha256"]
            mask = model(image,b["box"])
            fallback = int(mask.sum())<50
            if fallback:
                mask = target.copy()
            name = stem+".png"
            Image.fromarray(mask.astype("uint8")*255).save(HERE/name)
            row.update(mask_sha256=file_hash(HERE/name), mask_path=name, fallback_mask=fallback,
                       pixels=int(mask.sum()), sketch_iou=mask_iou(mask,target), borders=list(map(bool,(
                           mask[0,:].any(),mask[-1,:].any(),mask[:,0].any(),mask[:,-1].any()))))
        print(stem,row.get("confidence",row.get("pixels")),flush=True)
        rows.append(row)
        torch.mps.synchronize()
        torch.mps.empty_cache()
    atomic_json(HERE / (stage+".json"),dict(checkpoint=MODEL_SHA[stage],device="mps fp32",rows=rows))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["boxes","masks"]);parser.add_argument("weights",type=Path)
    args=parser.parse_args()
    torch.mps.set_per_process_memory_fraction(.48)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    run(args.stage,args.weights)
