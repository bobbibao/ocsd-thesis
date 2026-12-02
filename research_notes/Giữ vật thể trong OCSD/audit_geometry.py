"""Geometry of labeled INPUT regions. No synthetic outputs and no claim about achieved OPR."""
from collections import Counter
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def summary(objects, scenes):
    return {
        "scenes": len(scenes),
        "objects": len(objects),
        "scenes_with_repeat": sum(s["repeat"] for s in scenes),
        "repeated_class_objects": sum(o["same"] for o in objects),
        "bottom_order_simulation_count_below_50pct_visible": sum(o["visible"] < .5 for o in objects),
        "bottom_order_simulation_min_visible": min(o["visible"] for o in objects),
        "pixels_target_percentile_10_50_90": np.percentile([o["area"] for o in objects],[10,50,90]).tolist(),
        "cells16_percentile_10_50_90": np.percentile([o["cells16"] for o in objects],[10,50,90]).tolist(),
        "cells16_fewer_than_3": sum(o["cells16"] < 3 for o in objects),
        "cells16_within_4": sum(o["cells16"] <= 4 for o in objects),
        "cells8_disappearing_before_fallback": sum(o["cells8"] == 0 for o in objects),
        "cells16_disappearing_before_fallback": sum(o["cells16"] == 0 for o in objects),
        "any_mask_overlap": sum(o["overlap"] > 0 for o in objects),
        "mask_fraction_overlapped_gt25pct": sum(o["overlap"] > .25 for o in objects),
        "unavailable_if_all_others_protected_box_gt50pct": sum(o["boxlock"] > .5 for o in objects),
        "any_sameclass_box_iou_above_0_5_pairs": sum(s["nms"] for s in scenes),
    }


def main():
    combined, groups = [], []
    for v in (2,3):
        objects, scenes = [], []
        for directory in sorted((ROOT / f"assets/heldout_v{v}/quickdraw").glob("*8p*")):
            meta = json.loads((directory / "scene.json").read_text())
            with np.load(directory / "masks.npz") as f:
                ms = f["masks"].astype(bool)
            boxes = np.stack([np.array(o['box']).astype(int) for o in meta["objects"]])
            classes = [o["cls"] for o in meta["objects"]]
            freq = Counter(classes)
            bms = np.zeros_like(ms)
            for i,(x0,y0,x1,y1) in enumerate(boxes):
                bms[i,y0:y1,x0:x1] = True
            assert ms.shape[1:] == (512,512)
            front = sorted(range(len(ms)),key=lambda i: boxes[i,3])
            nms = sum(classes[i]==classes[j] and (bms[i]&bms[j]).sum()/(bms[i]|bms[j]).sum()>.5
                      for i,j in itertools.combinations(range(len(ms)),2))
            for k,i in enumerate(front):
                target = ms[i]
                a = target.sum()
                masked = (target & ms[front[k+1:]].any(axis=0)).sum()
                others = np.arange(len(ms)) != i
                others_boxes = bms[others].any(axis=0)
                cells = {}
                for r in (8,16):
                    area = target.reshape(r,512//r,r,512//r).mean(axis=(1,3))
                    cells[r] = int((area > .3).sum())
                objects.append(dict(area=int(a), same=freq[classes[i]] > 1, visible=1-float(masked/a),
                                    overlap=float((target & ms[others].any(axis=0)).sum()/a),
                                    boxlock=float((target & others_boxes).sum()/a), cells16=cells[16],cells8=cells[8]))
            scenes.append(dict(sid=meta["sid"],repeat=max(freq.values())>1,nms=int(nms)))
        print(f"H{v}",json.dumps(summary(objects,scenes),ensure_ascii=False))
        combined.extend(objects)
        groups.extend(scenes)
    print("pooled",json.dumps(summary(combined,groups),ensure_ascii=False))


if __name__ == "__main__":
    main()
