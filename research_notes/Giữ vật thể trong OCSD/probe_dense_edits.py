"""Independent-detector test of local JPEG compositing, with zero OCSD generation or tuning."""
import argparse
import gc
import json
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import torch

from probe_archived_pixels import ARCHIVES, MODEL_ID, REVISION, WEIGHTS_SHA, check_sha, rgb
from ocsd.matching import match_objects
from ocsd.provenance import MODEL_REVISIONS
from ocsd.vision import GroundingDINO, OWLv2

GD_ID = "IDEA-Research/grounding-dino-base"
GD_REV = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"
GD_SHA = "5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21"


def detection(detector, image, objects, threshold):
    h, w = image.shape[:2]
    gt = [(o["cls"], [b * s / 512 for b, s in zip(o["box"], (w, h, w, h))]) for o in objects]
    dets = detector(image, [cls for cls, _ in gt], thr=threshold)
    matched = match_objects(gt, dets, iou_thr=0.1)
    ids = {i for i, (j, _) in enumerate(matched) if j >= 0}
    return gt, dets, matched, ids


def box_slice(box, w, h):
    x0, y0, x1, y1 = box
    return (slice(max(0, min(h, int(np.floor(y0)))), max(0, min(h, int(np.ceil(y1))))),
            slice(max(0, min(w, int(np.floor(x0)))), max(0, min(w, int(np.ceil(x1))))))


def edit(gdino, slides):
    prepared = []
    names = sorted(n for n in slides.namelist() if n.startswith("ocsd_final/qd_8p_") and n.endswith(".jpg"))
    if len(names) != 9:
        raise ValueError("Unexpected slide panel")
    for name in names:
        base = Path(name).name
        sid = base.rsplit("_s", 1)[0]
        objects = json.loads(slides.read(f"scenes/{sid}/scene.json"))["objects"]
        original = np.asarray(rgb(slides, name))
        donor = np.asarray(rgb(slides, "collage/" + base))
        if not (original.shape == donor.shape == (384, 384, 3) and len(objects) >= 8):
            raise ValueError(f"Invalid dense JPEG pair for {sid}")
        gt, dets, matched, found = detection(gdino, original, objects, .35)
        # Jointly edit the union of missing target boxes, excluding every preserved
        # target box and its actual matched detection box. OWLv2 is used only after all edits.
        h, w = original.shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        for i, (_, box) in enumerate(gt):
            if i not in found:
                mask[box_slice(box, w, h)] = True
        for i in sorted(found):
            mask[box_slice(gt[i][1], w, h)] = False
            mask[box_slice(dets[matched[i][0]]["box"], w, h)] = False
        edited = np.where(mask[..., None], donor, original)
        after = detection(gdino, edited, objects, .35)[-1] if mask.any() else found
        # Strict structural acceptance, evaluated solely by the generator-side detector.
        accept = after > found
        prepared.append((objects, original, edited, dict(sid=sid, seed=0, n=len(objects),
            gdino_before=sorted(found), gdino_after=sorted(after), edit_pixels=int(mask.sum()),
            gdino_accepted=accept)))
    return prepared


def evaluate(owl, prepared):
    rows = []
    for objects, original, edited, row in prepared:
        before = detection(owl, original, objects, .3)[-1]
        raw = detection(owl, edited, objects, .3)[-1]
        accepted = raw if row["gdino_accepted"] else before
        row.update(owl_before=sorted(before), owl_after_ungated=sorted(raw),
                   owl_after_gated=sorted(accepted))
        rows.append(row)
    summary = {}
    for key in ("owl_before", "owl_after_ungated", "owl_after_gated"):
        summary[key] = dict(matches=sum(len(row[key]) for row in rows),
            scene_macro_opr=mean(len(row[key]) / row["n"] for row in rows),
            gained=sum(len(set(row[key]) - set(row["owl_before"])) for row in rows),
            lost=sum(len(set(row["owl_before"]) - set(row[key])) for row in rows))
    routed_miss = [set(range(row["n"])) - set(row["owl_before"]) - set(row["gdino_before"]) for row in rows]
    mass = mean(len(ids) / row["n"] for ids, row in zip(routed_miss, rows))
    baseline = summary["owl_before"]["scene_macro_opr"]
    routing = dict(owl_misses=sum(row["n"] - len(row["owl_before"]) for row in rows),
                   owl_misses_routed=sum(map(len, routed_miss)), routed_miss_macro_mass=mass,
                   fraction_owl_missed_mass_routed=mass / (1 - baseline),
                   ideal_opr_if_only_routed_slots_can_change=baseline + mass)
    return dict(scenes=len(rows), seed=0, slots=sum(row["n"] for row in rows),
                gdino_acceptances=sum(row["gdino_accepted"] for row in rows),
                summary=summary, routing=routing, scenes_detail=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slides_zip", type=Path)
    ap.add_argument("--gdino", type=Path, help="Local snapshot of the pinned model")
    ap.add_argument("--owl", type=Path, help="Local snapshot of the pinned model")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    source = "slide_images_m4_study_v1.zip"
    check_sha(args.slides_zip, ARCHIVES[source])
    MODEL_REVISIONS.update({str(args.gdino or GD_ID): GD_REV, str(args.owl or MODEL_ID): REVISION})
    for folder, expected in ((args.gdino, GD_SHA), (args.owl, WEIGHTS_SHA)):
        if folder:
            check_sha(folder / "model.safetensors", expected)
    gdino = GroundingDINO(args.device, str(args.gdino or GD_ID))
    with ZipFile(args.slides_zip) as slides:
        prepared = edit(gdino, slides)
    del gdino
    gc.collect()
    if args.device == "mps":
        torch.mps.empty_cache()
    owl = OWLv2(args.device, str(args.owl or MODEL_ID))
    results = evaluate(owl, prepared)
    results.update(archive_sha256=ARCHIVES[source], gdino_revision=GD_REV, gdino_sha256=GD_SHA,
        owl_revision=REVISION, owl_sha256=WEIGHTS_SHA, gdino_threshold=.35, owl_threshold=.3,
        iou_threshold=.1, slot_indices="zero based indices in sketch order", device=args.device,
        torch_version=str(torch.__version__), transformers_version=version("transformers"),
        diagnosis="384px JPEG diagnostic only. External collage donor, hard box paste, no diffusion.")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
