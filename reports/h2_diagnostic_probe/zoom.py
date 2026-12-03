"""Post-hoc H2 local-view probes with each detector at its frozen threshold."""
import argparse
import csv
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from zipfile import ZipFile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ocsd.matching import match_objects
from ocsd.vision import GroundingDINO, OWLv2

WEIGHTS = {
    "owlv2": "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7",
    "gdino": "5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21",
}
ARCHIVE = "3844b809c0eb74d8bdf3f7ad2cc7ee6adca4fd3b985de56519af879cc9c4754e"


def square(box, width, height):
    x0, y0, x1, y1 = box
    side = min(width, height, math.ceil(1.5 * max(x1 - x0, y1 - y0)))
    x = max(0, min(width - side, round((x1 + x0 - side) / 2)))
    y = max(0, min(height - side, round((y1 + y0 - side) / 2)))
    return x, y, side


def matched(gt, detections):
    return [i for i, (j, _) in enumerate(match_objects(gt, detections, iou_thr=.1)) if j >= 0]


def diagnose(archive, model, detector):
    choices = json.loads(archive.read("h2/choices.json"))
    panel = csv.DictReader(io.StringIO(archive.read("h2/arm_scores.csv").decode()))
    expected = {(r["sid"], int(r["seed"]), r["method"]): json.loads(r["matched_slots"]) for r in panel}
    results = []
    for choice in choices:
        sid, seed, arm = choice["sid"], choice["seed"], choice["selected"]
        objects = json.loads((ROOT / "assets/heldout_v2/quickdraw" / sid / "scene.json").read_text())["objects"]
        gt = [(o["cls"], o["box"]) for o in objects]
        classes = sorted({c for c, _ in gt})
        prefix = f"h2/outputs/quickdraw/{arm}/{sid}_s{seed}"
        raw = archive.read(prefix + ".png")
        assert hashlib.sha256(raw).hexdigest() == choice["image_sha256"]
        pixels = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
        if detector == "gdino":
            log = json.loads(archive.read(prefix + ".json"))
            threshold = log["cfg"]["verify_thr"]
            archived = [i for i in range(len(gt)) if i not in log["donor_repair"]["final_missing_ids"]]
        else:
            threshold = .3
            archived = expected[sid, seed, arm]
        full = matched(gt, model(pixels, classes, thr=threshold))
        if full != archived:
            raise ValueError(f"Full-image {detector} did not reproduce Colab for {sid}/{seed}: {full} vs {archived}")
        for i, (cls, box) in enumerate(gt):
            x, y, side = square(box, pixels.shape[1], pixels.shape[0])
            crop = pixels[y:y + side, x:x + side]
            dets = model(crop, classes, thr=threshold)
            for det in dets:
                l, t, r, b = det["box"]
                det["box"] = (l + x, t + y, r + x, b + y)
            # Match against all same-class neighbours in scene coordinates.
            results.append(dict(sid=sid, seed=seed, slot=i, cls=cls, crop=[x,y,side],
                                full=i in full, zoom=i in matched(gt, dets)))
        print(sid, seed, flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--detector", choices=list(WEIGHTS), default="owlv2")
    args = parser.parse_args()
    weights_hash = WEIGHTS[args.detector]
    for path, expected_hash in ((args.archive, ARCHIVE), (args.weights / "model.safetensors", weights_hash)):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                raise ValueError(f"Unexpected input: {path}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    with ZipFile(args.archive) as archive:
        detector_class = GroundingDINO if args.detector == "gdino" else OWLv2
        rows = diagnose(archive, detector_class(device=device, model_id=str(args.weights)), args.detector)
    print(Counter((r["full"], r["zoom"]) for r in rows))
    args.output.write_text(json.dumps(dict(weights_sha256=weights_hash, archive_sha256=ARCHIVE,
                                          device=device, rows=rows), indent=2) + "\n")
