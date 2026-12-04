"""Generate the framed M2 candidate for every additional CLIP-routed H2 slot and recover its M2 mask."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import types

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import cv2
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from ocsd import dense_study, method
from ocsd.data import load_scene
from ocsd.provenance import atomic_json, file_hash
from ocsd.sketch import bbox_of, sketch_to_control, square_crop
from ocsd.vision import GroundingDINO, SAM
from reports.m2_framing_preflight import pilot
from reports.m2_framing_preflight.masks import extract as metal

PRIOR = HERE.parent / "m2_h2_replay"


def load(path):
    return json.loads(path.read_text())


def target_cases(choices):
    records = load(choices)["cases"]
    keys = [(r["sid"], r["seed"]) for r in records]
    scenes = {p.name: load_scene(str(p)) for p in dense_study.pilot_scenes(2)}
    if len(keys) != 12 or set(keys) != {(sid, k) for sid in scenes for k in (0, 1)}:
        raise ValueError("Incomplete routing panel")
    targets = set()
    for r in records:
        chosen = r["selected"]
        if len(chosen) > 2 or len(set(chosen)) != len(chosen):
            raise ValueError("Unexpected extra-slot budget")
        for i in chosen:
            if type(i) != int or not 0 <= i < scenes[r["sid"]].n:
                raise ValueError("Invalid target index")
            targets.add((r["sid"], i))
    return scenes, sorted(targets)


def object_patch(scene, i, cfg):
    obj = scene.objects[i]
    crop, info = square_crop(obj.sketch, obj.box, cfg.height, margin=.35)
    target, _ = square_crop((obj.mask * 255).astype("uint8"), obj.box, cfg.height, margin=.35, fill=0)
    phrase = obj.phrase if cfg.use_user_phrase else obj.cls
    prompt = cfg.obj_prompt_tmpl.format(phrase=phrase, bg=scene.bg)
    prompt += f", one complete {obj.cls}, entire subject visible, empty space on all sides"
    return info, target > 127, prompt, sketch_to_control(crop)


def from_disk(path, sha):
    return path.is_file() and file_hash(path) == sha


def generate(choices, weights):
    scenes, targets = target_cases(choices)
    cfg = dense_study.configurations(dense_study.references()[0], fixed=True)[dense_study.ALTERNATE]
    if cfg.K != 2 or cfg.m2_per_seed or cfg.obj_steps != 20:
        raise ValueError("Expected the frozen two-draw M2 configuration")
    previous = load(PRIOR / "generation_protocol.json")
    for name, sha in previous["files"].items():
        if not from_disk(weights/name, sha):
            raise ValueError(f"SD/ControlNet file differs from prior run: {name}")
    config_id = file_hash(choices)
    control = {r["filename"]:r for r in load(PRIOR/"generation_results.json")["rows"]}
    rows = []
    engine = None
    dest = HERE/"crops"
    dest.mkdir(exist_ok=True)
    for sid, slot in targets:
        scene = scenes[sid]
        info, _, prompt, sketch = object_patch(scene, slot, cfg)
        name = f"{sid}_{slot}_framed_1.png"
        image = dest/name
        stamp = image.with_suffix(".json")
        if stamp.exists():
            prior = load(stamp)
            if (prior.get("choices_sha256") == config_id and prior.get("prompt") == prompt
                    and from_disk(image, prior["sha256"])):
                rows.append(prior)
                continue
        if name in control:
            cached = control[name]
            if cached["prompt"] != prompt or not from_disk(PRIOR/"crops"/name, cached["sha256"]):
                raise ValueError("Cached candidate mismatch")
            shutil.copyfile(PRIOR/"crops"/name, image)
        else:
            if engine is None:
                engine = pilot.load_engine(weights)
                engine.lora(False)
            rgb = method.sample(engine, [prompt], [17*slot+1], cfg, engine.control_tensor(sketch),
                                cfg.obj_cn_scale, steps=cfg.obj_steps, neg=cfg.obj_negative_prompt,
                                cn_end=cfg.obj_cn_end)[0]
            if rgb.shape != (512,512,3) or rgb.dtype != np.uint8 or rgb.std() < 1:
                raise ValueError(f"Invalid candidate for {sid}/{slot}")
            Image.fromarray(rgb).save(image)
            torch.mps.empty_cache()
        row = dict(sid=sid, slot=slot, cls=scene.objects[slot].cls, arm="framed", filename=name,
                   seed=17*slot+1, crop_info=info.__dict__, prompt=prompt, sha256=file_hash(image),
                   choices_sha256=config_id, reused=name in control)
        atomic_json(stamp, row)
        rows.append(row)
        print("Stored", name, flush=True)
    atomic_json(HERE/"generation_results.json", dict(choices_sha256=config_id, rows=rows))


def segment(stage, choices, weights):
    scenes, targets = target_cases(choices)
    receipt = load(HERE/"generation_results.json")
    if (receipt["choices_sha256"] != file_hash(choices)
            or [(r["sid"],r["slot"]) for r in receipt["rows"]] != targets
            or file_hash(weights/"model.safetensors") != metal.MODEL_SHA[stage]):
        raise ValueError("Segmenter input or weights changed")
    dest = HERE/"masks"
    dest.mkdir(exist_ok=True)
    source_id = file_hash(HERE/"generation_results.json")
    if stage == "masks":
        boxes = load(dest/"boxes.json")
        if boxes["input_sha256"] != source_id:
            raise ValueError("Wrong detection panel")
        box_rows = {(r["sid"],r["slot"]):r for r in boxes["rows"]}
        model = SAM("mps", str(weights))
        model.proc = metal.Processor(model.proc)
        for i in model.model.config.vision_config.global_attn_indexes:
            layer = model.model.vision_encoder.layers[i].attn
            layer.forward = types.MethodType(metal.split_heads, layer)
    else:
        model = GroundingDINO("mps", str(weights))
    rows = []
    for r in receipt["rows"]:
        sid, slot, name = r["sid"], r["slot"], r["filename"]
        img = HERE/"crops"/name
        if not from_disk(img,r["sha256"]):
            raise ValueError(f"Corrupt crop {name}")
        with Image.open(img) as im:
            rgb = np.array(im.convert("RGB"))
        obj = scenes[sid].objects[slot]
        target, _ = square_crop((obj.mask*255).astype("uint8"), obj.box, 512, margin=.35, fill=0)
        row = dict(sid=sid, slot=slot, arm="framed", filename=name, image_sha256=r["sha256"])
        if stage == "boxes":
            dets = model(rgb, [obj.cls], thr=.25)
            best = max(dets,key=lambda d:d["score"]) if dets else None
            box = best["box"] if best else bbox_of(target>127)
            row.update(box=list(map(float,box)), fallback_box=best is None)
        else:
            mask = model(rgb,box_rows[sid,slot]["box"])
            fallback = mask.sum() < 50
            if fallback:
                mask = target > 127
            Image.fromarray(mask.astype("uint8")*255).save(dest/name)
            row.update(mask_sha256=file_hash(dest/name), fallback_mask=bool(fallback), pixels=int(mask.sum()))
        rows.append(row)
        torch.mps.synchronize()
        torch.mps.empty_cache()
    atomic_json(dest/(stage+".json"), dict(input_sha256=source_id,checkpoint=metal.MODEL_SHA[stage],rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("generate","boxes","masks"))
    parser.add_argument("weights",type=Path)
    parser.add_argument("--choices",type=Path,default=HERE/"choices.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.mps.set_per_process_memory_fraction(.46)
    cv2.setNumThreads(1)
    if args.stage == "generate":
        generate(args.choices,args.weights)
    else:
        segment(args.stage,args.choices,args.weights)
