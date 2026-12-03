"""Recompute canonical M2 masks for all H2 paired candidate-1 crops with pinned weights."""
import argparse
import importlib.util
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

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
ROOT = SOURCE.parents[1]
sys.path.insert(0, str(ROOT))
from ocsd.data import load_scene
from ocsd.provenance import atomic_json, file_hash
from ocsd.sketch import bbox_of, mask_iou, square_crop
from ocsd.vision import GroundingDINO, SAM

SPEC = importlib.util.spec_from_file_location("metal_sam", ROOT/"reports/m2_framing_preflight/masks/extract.py")
metal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metal)


def sources():
    plan = json.loads((SOURCE/"generation_protocol.json").read_text())
    receipt = json.loads((SOURCE/"generation_results.json").read_text())
    expected = {(r["sid"], r["slot"], arm) for r in plan["targets"] for arm in ("old", "framed")}
    rows = receipt["rows"]
    if len(rows) != len(expected) or expected != {(r["sid"], r["slot"], r["arm"]) for r in rows}:
        raise ValueError("Generation receipt is incomplete")
    for row in rows:
        sid, i, arm = row["sid"], row["slot"], row["arm"]
        name = f"{sid}_{i}_{arm}_1.png"
        if Path(row["filename"]).name != name or file_hash(SOURCE/"crops"/name) != row["sha256"]:
            raise ValueError(f"Unexpected input for {name}")
    return rows


def segment(stage, weights):
    rows = sources()
    if file_hash(weights/"model.safetensors") != metal.MODEL_SHA[stage]:
        raise ValueError("Unexpected checkpoint")
    model = (GroundingDINO if stage == "boxes" else SAM)("mps", str(weights))
    boxes = {}
    if stage == "masks":
        model.proc = metal.Processor(model.proc)
        for i in model.model.config.vision_config.global_attn_indexes:
            layer = model.model.vision_encoder.layers[i].attn
            layer.forward = types.MethodType(metal.split_heads, layer)
        header = json.loads((HERE/"boxes.json").read_text())
        if header["generation_sha256"] != file_hash(SOURCE/"generation_results.json"):
            raise ValueError("Box records do not match generation receipt")
        boxes = {r["stem"]: r for r in header["rows"]}
    output = []
    for row in rows:
        sid, slot, arm = row["sid"], row["slot"], row["arm"]
        stem = f"{sid}_{slot}_{arm}_1"
        name = stem+".png"
        obj = load_scene(str(ROOT/"assets/heldout_v2/quickdraw"/sid)).objects[slot]
        if obj.cls != row["cls"]:
            raise ValueError(f"Class mismatch for {stem}")
        with Image.open(SOURCE/"crops"/name) as original:
            image = np.array(original.convert("RGB"))
        raw, info = square_crop((obj.mask*255).astype("uint8"), obj.box, 512,
                                margin=.35 if arm == "framed" else .12, fill=0)
        target = raw > 127
        record = dict(sid=sid, slot=slot, cls=obj.cls, arm=arm, stem=stem, image_sha256=row["sha256"],
                      frame=info.__dict__)
        if stage == "boxes":
            detections = model(image, [obj.cls], thr=.25)
            best = max(detections, key=lambda d: d["score"]) if detections else None
            box, score = (best["box"],best["score"]) if best else (bbox_of(target),0.)
            record.update(box=[float(v) for v in box], confidence=float(score), fallback_box=not bool(best))
        else:
            b = boxes[stem]
            if b["image_sha256"] != row["sha256"] or b["frame"] != info.__dict__:
                raise ValueError(f"Source frame changed for {stem}")
            mask = model(image, b["box"])
            fallback = mask.sum() < 50
            if fallback:
                mask = target.copy()
            Image.fromarray(mask.astype("uint8")*255).save(HERE/name)
            record.update(mask_sha256=file_hash(HERE/name), mask_path=name, fallback_mask=bool(fallback),
                          pixels=int(mask.sum()), sketch_iou=mask_iou(mask,target))
        output.append(record)
        print(stem, record.get("pixels",record.get("confidence")), flush=True)
        torch.mps.synchronize()
        torch.mps.empty_cache()
    atomic_json(HERE/(stage+".json"), dict(checkpoint=metal.MODEL_SHA[stage], device="mps fp32",
                generation_sha256=file_hash(SOURCE/"generation_results.json"),
                boxes_sha256=file_hash(HERE/"boxes.json") if stage == "masks" else None, rows=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("boxes","masks"))
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.mps.set_per_process_memory_fraction(.48)
    cv2.setNumThreads(1)
    segment(args.stage, args.weights)
