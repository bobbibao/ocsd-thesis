"""Auxiliary geometric control for the fixed four-slot M2 probe.

Project the unmodified baseline candidate into the wider frame on white.
Compare using identical detector settings and target coordinates. Endpoint
measures a detected box and edge clearance, not an anatomical annotation.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from ocsd.data import load_scene
from ocsd.matching import match_objects
from ocsd.sketch import square_crop
from ocsd.vision import OWLv2


def padded(image, old, wide):
    # PIL affine maps output pixel coordinates back into the original crop.
    ratio = wide.side / old.side
    dx = (wide.x0 - old.x0) * old.size / old.side
    dy = (wide.y0 - old.y0) * old.size / old.side
    return image.transform((wide.size, wide.size), Image.Transform.AFFINE,
                           (ratio, 0, dx, 0, ratio, dy), Image.Resampling.BICUBIC,
                           fillcolor=(255, 255, 255))


def probe(model):
    rows = []
    for sid, index in json.loads((HERE / "protocol.json").read_text())["cases"]:
        scene = load_scene(str(ROOT / "assets/heldout_v3/quickdraw" / sid))
        obj = scene.objects[index]
        _, old = square_crop(obj.sketch, obj.box, 512, margin=.12)
        _, wide = square_crop(obj.sketch, obj.box, 512, margin=.35)
        with Image.open(HERE / f"{sid}_{index}_old_1.png") as image:
            canvas = padded(image.convert("RGB"), old, wide)
        detections = model(np.asarray(canvas), [o.cls for o in scene.objects], thr=.30)
        j, iou = match_objects([(obj.cls, wide.scene_to_crop(obj.box))], detections, iou_thr=.10)[0]
        box = detections[j]["box"] if j >= 0 else None
        edge = min(box[0], box[1], 512-box[2], 512-box[3])/512 if box else None
        rows.append(dict(sid=sid, slot=index, cls=obj.cls, matched=j >= 0,
                         clearance=edge, passes=edge is not None and edge >= .05, iou=iou))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = probe(OWLv2("mps", str(args.weights)))
    (HERE/"padding_control.json").write_text(json.dumps(rows, indent=2) + "\n")
    print([(r["cls"], r["passes"]) for r in rows])
