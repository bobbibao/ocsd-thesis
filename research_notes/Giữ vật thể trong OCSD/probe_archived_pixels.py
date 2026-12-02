"""Re-run OWLv2 on real M2 pixels and paired, downsampled presentation JPEGs."""
import argparse
import hashlib
import io
import json
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ocsd.matching import match_objects
from ocsd.provenance import MODEL_REVISIONS
from ocsd.vision import OWLv2

MODEL_ID = "google/owlv2-base-patch16-ensemble"
REVISION = "cfd3195ba4ea9592eec887ded089f4c08eff231d"
WEIGHTS_SHA = "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7"
ARCHIVES = {
    "bgswap_qd_3_medium_003_s0_final.zip": "b4d79706d882d74828005d2a9fddc13b223b8e2f17db1edb8b91859d1f590b97",
    "slide_images_m4_study_v1.zip": "999e60587b3429c361da462d1c449247b99ca61e32f079e2e2932fe3834f60b4",
}


def check_sha(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected hash for {path.name}")


def rgb(archive, name):
    return Image.open(io.BytesIO(archive.read(name))).convert("RGB")


def match_ids(detector, image, objects):
    # Input scene annotations are always in 512x512 coordinates.
    w, h = image.size
    gt = [(o["cls"], [a * b / 512 for a, b in zip(o["box"], (w, h, w, h))]) for o in objects]
    dets = detector(np.array(image), [o["cls"] for o in objects], thr=0.3)
    return {i for i, (j, _) in enumerate(match_objects(gt, dets, iou_thr=0.1)) if j >= 0}


def m2_probe(detector, archive, slides):
    name = next(n for n in archive.namelist() if n.endswith("/bgswap.json"))
    prefix = name.rsplit("/", 1)[0]
    meta = json.loads(archive.read(name))
    objects = json.loads(slides.read(f"scenes/{meta['sid']}/scene.json"))["objects"]
    labels = [o["cls"] for o in objects]
    records, pool, selected = [], [], []
    for i, scoring in enumerate(meta["m2_scores"]):
        cls = scoring["cls"]
        assert labels[i] == cls and len(scoring["candidates"]) == 2
        images = []
        selected.append(scoring["selected"])
        for k, cand in enumerate(scoring["candidates"]):
            im = rgb(archive, f"{prefix}/M2/obj{i + 1}_{cls}_cand{k + 1}.jpg")
            assert im.size == (512, 512)
            dets = detector(np.array(im), labels, thr=0.3)
            own = [d for d in dets if d["cls"] == cls]
            records.append(dict(slot=i + 1, cls=cls, candidate=k + 1, primary=k == selected[i],
                                m2_gdino=cand["conf"], m2_total=cand["total"],
                                owl_same_class_boxes=len(own),
                                owl_top_score=round(max((d["score"] for d in own), default=0), 5)))
            images.append(im)
        pool.append(images)

    # In this normalized rendering test there is no SAM, crop selection or diffusion.
    # Keep the entire raw candidate field-of-view and impose the same resize on both arms.
    selections = {"all_primary": selected, "all_runner_up": [1-k for k in selected]}
    for i in range(len(selected)):
        choice = selected.copy()
        choice[i] = 1 - choice[i]
        selections[f"only_slot_{i+1}_runner_up"] = choice
    placements = {}
    for condition, choice in selections.items():
        canvas = Image.new("RGB", (512, 512), "white")
        for i, k in enumerate(choice):
            x0, y0, x1, y1 = map(int, objects[i]["box"])
            canvas.paste(pool[i][k].resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS), (x0, y0))
        found = match_ids(detector, canvas, objects)
        placements[condition] = sorted(i+1 for i in found)
    return {"sid": meta["sid"], "seed": meta["seed"], "raw_crops": records,
            "thumbnail_canvas_matched_slot_ids_1based": placements}


def dense_probe(detector, slides):
    members = sorted(n for n in slides.namelist() if n.startswith("ocsd_final/qd_8p_") and n.endswith(".jpg"))
    counts = Counter()
    ratios = {k: [] for k in ("ocsd", "collage", "best_whole_image", "slot_union")}
    for name in members:
        base = Path(name).name
        sid = base.rsplit("_s", 1)[0]
        objects = json.loads(slides.read(f"scenes/{sid}/scene.json"))["objects"]
        ids = []
        for folder in ("ocsd_final", "collage"):
            im = rgb(slides, f"{folder}/{base}")
            assert im.size == (384, 384)
            ids.append(match_ids(detector, im, objects))
        old, donor = ids
        n = len(objects)
        assert n >= 8
        counts.update(dict(slots=n, both=len(old & donor), only_ocsd=len(old-donor),
                           only_collage=len(donor-old), neither=n-len(old|donor)))
        for k, v in (("ocsd", len(old)), ("collage", len(donor)), ("best_whole_image", max(map(len, ids))),
                     ("slot_union", len(old | donor))):
            ratios[k].append(v/n)
    return dict(jpegs_per_method=len(members), resolution=384, counts=dict(counts),
                scene_macro={k: mean(v) for k,v in ratios.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive_dir", type=Path)
    ap.add_argument("--weights", type=Path, help="Optional local snapshot from the pinned revision")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    paths = [args.archive_dir.expanduser() / name for name in ARCHIVES]
    for p in paths:
        check_sha(p, ARCHIVES[p.name])
    if args.weights:
        check_sha(args.weights / "model.safetensors", WEIGHTS_SHA)
        model = str(args.weights)
    else:
        MODEL_REVISIONS[MODEL_ID] = REVISION
        model = MODEL_ID
    detector = OWLv2(device=args.device, model_id=model)
    with ZipFile(paths[0]) as raw, ZipFile(paths[1]) as slides:
        results = dict(model=MODEL_ID, revision=REVISION, weights_sha256=WEIGHTS_SHA,
                       device=args.device, torch_version=str(torch.__version__), transformers=version("transformers"),
                       score_threshold=0.3, matching_iou_threshold=0.1,
                       archive_sha256=ARCHIVES, crop_probe=m2_probe(detector, raw, slides),
                       dense_jpeg_probe=dense_probe(detector, slides))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
