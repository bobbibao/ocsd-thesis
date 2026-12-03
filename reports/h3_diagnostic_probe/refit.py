"""Re-fit available, internally missed primary/alternate M2 silhouettes on archived H3 outputs."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ocsd.matching import match_objects
from ocsd.vision import OWLv2

RGB_ROOT = "dev/outputs/quickdraw"
ARM = "ocsd_alternate_donor"
ARCHIVE_HASH = "85fbea14a90da953731ffa9f04625fc97ed1f5675c8e99848e49bbda7f3fa8e9"
WEIGHTS_HASH = "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7"


def read_pixels(archive, path, mode):
    return np.array(Image.open(io.BytesIO(archive.read(path))).convert(mode))


def refit(image, rgb, mask, box, protected):
    components, n = label(mask, structure=np.ones((3, 3)))
    if not n:
        return
    biggest = 1 + int(np.bincount(components.ravel())[1:].argmax())
    alpha = (components == biggest).astype(np.float32)
    ys, xs = np.nonzero(alpha)
    bounds = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
    alpha, rgb = alpha[bounds], rgb[bounds]
    x0, y0, x1, y1 = map(round, box)
    h, w = alpha.shape
    scale = min((x1-x0) / w, (y1-y0) / h)
    target = max(1, round(w*scale)), max(1, round(h*scale))
    interpolation = cv2.INTER_AREA if scale <= 1 else cv2.INTER_LINEAR
    color = cv2.resize(rgb.astype(np.float32) * alpha[..., None], target, interpolation=interpolation)
    alpha = cv2.resize(alpha, target, interpolation=interpolation)
    left, top = x0 + (x1-x0-target[0])//2, y0 + (y1-y0-target[1])//2
    where = np.s_[top:top+target[1], left:left+target[0]]
    pixels = image[where]
    active = ~protected[where]
    composite = color + (1-alpha[..., None])*pixels
    pixels[active] = np.rint(composite[active]).clip(0, 255).astype(np.uint8)


def run(archive, model):
    names = set(archive.namelist())
    csv_name = f"dev/scores/quickdraw/per_image_{ARM}.csv"
    rows = csv.DictReader(io.StringIO(archive.read(csv_name).decode()))
    results = []
    for row in rows:
        sid, seed = row["sid"], int(row["seed"])
        stem = f"{RGB_ROOT}/{ARM}/{sid}_s{seed}"
        if stem + ".png" not in names:
            continue
        directory = ROOT / "assets/heldout_v3/quickdraw" / sid
        objects = json.loads((directory / "scene.json").read_text())["objects"]
        with np.load(directory / "masks.npz") as data:
            masks = data["masks"].astype(bool)
        log = json.loads(archive.read(stem + ".json"))
        missing = set(log["donor_repair"]["final_missing_ids"])
        protected = np.zeros(masks.shape[1:], dtype=bool)
        for i, mask in enumerate(masks):
            if i not in missing:
                protected |= mask
        bank = f"{RGB_ROOT}/_objects/{log['m2_key']}/{sid}"
        slots = sorted((i for i in missing if all(
            f"{bank}/{prefix}_{i:02d}.png" in names for prefix in ["obj","mask","alt","altmask"])),
            key=lambda i: objects[i]["box"][3])
        base = read_pixels(archive, stem + ".png", "RGB")
        gt = [(o["cls"], o["box"]) for o in objects]
        outcomes = {}
        for arm in ("original", "primary", "alternate"):
            pixels = base.copy()
            if arm != "original":
                p, m = ("obj", "mask") if arm == "primary" else ("alt", "altmask")
                for slot in slots:
                    refit(pixels, read_pixels(archive, f"{bank}/{p}_{slot:02d}.png", "RGB"),
                          read_pixels(archive, f"{bank}/{m}_{slot:02d}.png", "L") > 127,
                          gt[slot][1], protected)
                assert np.array_equal(base[protected], pixels[protected])
            if arm != "original" and np.array_equal(base, pixels):
                outcomes[arm] = dict(outcomes["original"])
                continue
            det = model(pixels, [c for c, _ in gt], thr=.3)
            matches = match_objects(gt, det, iou_thr=.1)
            found = [i for i, (j, _) in enumerate(matches) if j >= 0]
            outcomes[arm] = dict(matched=found, opr=len(found)/len(gt), changed_pixels=int(np.any(pixels!=base,axis=2).sum()))
        results.append(dict(sid=sid, seed=seed, eligible=slots,
                            archived_matched=json.loads(row["matched_slots"]), metrics=outcomes))
        print(sid, seed, slots, [v["matched"] for v in outcomes.values()], flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for path, expected in ((args.zip, ARCHIVE_HASH),(args.weights/"model.safetensors", WEIGHTS_HASH)):
        with path.open("rb") as src:
            if hashlib.file_digest(src,"sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected input: {path.name}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    with ZipFile(args.zip) as archive:
        cases = run(archive, OWLv2(device=device, model_id=str(args.weights)))
    means = {k:mean(row["metrics"][k]["opr"] for row in cases) for k in cases[0]["metrics"]}
    payload = dict(source_sha256=ARCHIVE_HASH, weights_sha256=WEIGHTS_HASH, device=device, cases=cases, scene_seed_macro=means)
    args.output.write_text(json.dumps(payload,indent=2)+"\n")
