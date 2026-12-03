"""Recompute the M5 decisions and scene-balanced OWLv2 OPR of a dense H2 pixel replay."""
import argparse
import gc
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from ocsd import dense_study as study
from ocsd.config import AUX_MODELS
from ocsd.data import load_scene
from ocsd.matching import consistency, verify_score
from ocsd.provenance import MODEL_REVISIONS, atomic_json, file_hash
from ocsd.vision import GroundingDINO, OWLv2

ARMS = ("old", "framed")
WEIGHTS = {
    "gdino": "5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21",
    "owlv2": "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7",
}


def read_evidence(archive, scenes):
    if any(n > 1 for n in Counter(archive.namelist()).values()):
        raise ValueError("Duplicate evidence ZIP member")
    manifest = json.loads(archive.read("manifest.json"))
    if type(manifest["version"]) is not int or manifest["version"] != 1:
        raise ValueError("Unsupported evidence manifest")
    cases, pixels, seen = manifest["cases"], {}, set()
    expected = {(sid, seed) for sid in scenes for seed in study.SEEDS}
    for row in cases:
        sid, seed, n = row["sid"], row["seed"], row["n_obj"]
        if type(seed) is not int or (sid, seed) not in expected or (sid, seed) in seen:
            raise ValueError(f"Unexpected or duplicate H2 image identity {sid}/{seed}")
        seen.add((sid, seed))
        if type(n) is not int or n != scenes[sid].n:
            raise ValueError(f"Incorrect object count for {sid}/{seed}")
        slots = row["source_gdino_slots"]
        if (not isinstance(slots, list) or any(type(i) is not int or not 0 <= i < n for i in slots)
                or len(set(slots)) != len(slots)):
            raise ValueError(f"Invalid archived M5 matches for {sid}/{seed}")
        for name in ("source", *ARMS):
            sha = row[name + "_sha256"]
            if not re.fullmatch("[0-9a-f]{64}", sha):
                raise ValueError("Invalid evidence SHA-256")
            if sha in pixels:
                continue
            data = archive.read(f"pixels/{sha}.png")
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"Evidence hash mismatch for {sid}/{seed}/{name}")
            with Image.open(io.BytesIO(data)) as image:
                if image.format != "PNG" or image.size != (512, 512) or image.mode != "RGB":
                    raise ValueError(f"Expected 512 x 512 RGB PNG for {sid}/{seed}/{name}")
                rgb = np.array(image)
            pixels[sha] = (hashlib.sha256(rgb.tobytes()).digest(), rgb)
    if seen != expected:
        raise ValueError("Incomplete H2 scene and seed panel")
    return sorted(cases, key=lambda row: (row["sid"], row["seed"])), pixels


def detect_panel(cases, pixels, scenes, detector, threshold):
    results, cache = {}, {}
    for row in cases:
        scene = scenes[row["sid"]]
        key = row["sid"], row["seed"]
        results[key] = {}
        for name in ("source", *ARMS):
            pixel_sha, image = pixels[row[name + "_sha256"]]
            identity = scene.sid, pixel_sha
            if identity not in cache:
                detections = detector(image, [o.cls for o in scene.objects], thr=threshold)
                score = consistency(scene, detections, iou_thr=.10)
                matched = [i for i, (j, _) in enumerate(score["matched"]) if j >= 0]
                cache[identity] = dict(slots=matched, score=float(verify_score(score)))
            results[key][name] = cache[identity]
    return results


def choose(cases, internal):
    decisions = {}
    for row in cases:
        key = row["sid"], row["seed"]
        source = internal[key]["source"]
        record = dict(sid=key[0], seed=key[1], measured_source=source,
                      archived_source_slots=row["source_gdino_slots"],
                      source_slots_reproduced=set(source["slots"]) == set(row["source_gdino_slots"]))
        for arm in ARMS:
            proposal = internal[key][arm]
            accepted = (len(source["slots"]) < row["n_obj"]
                        and proposal["score"] > source["score"]
                        and set(source["slots"]).issubset(proposal["slots"]))
            record[arm] = dict(proposal=proposal, accepted=accepted)
        decisions[key] = record
    return decisions


def summarize(rows):
    metrics = {}
    for name in ("original", *ARMS, "old_proposal", "framed_proposal"):
        by_scene = defaultdict(list)
        gained = lost = raw = 0
        for row in rows:
            original, found = set(row["original"]), set(row[name])
            gained += len(found - original)
            lost += len(original - found)
            raw += len(found)
            by_scene[row["sid"]].append(len(found) / row["n"])
        metrics[name] = dict(opr=mean(mean(scores) for scores in by_scene.values()),
                             raw=raw, gained=gained, lost=lost)
    return metrics


def score_checkpoint(name, local, device, cases, pixels, scenes, locks):
    factory, threshold = (GroundingDINO, .35) if name == "gdino" else (OWLv2, .30)
    repo = AUX_MODELS[name]
    if local is not None and file_hash(local / "model.safetensors") != WEIGHTS[name]:
        raise ValueError(f"Unexpected {name} weights in {local}")
    saved = MODEL_REVISIONS.copy()
    try:
        MODEL_REVISIONS.clear()
        if local is None:
            MODEL_REVISIONS[repo] = locks[repo]
        detector = factory(device, str(local) if local is not None else repo)
        return detect_panel(cases, pixels, scenes, detector, threshold)
    finally:
        MODEL_REVISIONS.clear()
        MODEL_REVISIONS.update(saved)


def run(evidence, output, device, gdino_path=None, owl_path=None):
    paths = study.pilot_scenes(2)
    scenes = {p.name: load_scene(str(p)) for p in paths}
    with ZipFile(evidence) as archive:
        cases, pixels = read_evidence(archive, scenes)
    model_manifest = study.ROOT / "docs/paper3_20261105/run_manifest.json"
    locks = json.loads(model_manifest.read_text())["model_revisions"]
    print(f"Grounding DINO · {len(cases)} H2 cases · {device}", flush=True)
    internal = score_checkpoint("gdino", gdino_path, device, cases, pixels, scenes, locks)
    decisions = choose(cases, internal)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    print("Grounding DINO decisions fixed. Evaluating complete images with OWLv2.", flush=True)
    external = score_checkpoint("owlv2", owl_path, device, cases, pixels, scenes, locks)
    rows = []
    for case in cases:
        key = case["sid"], case["seed"]
        original = external[key]["source"]["slots"]
        row = dict(sid=key[0], seed=key[1], n=case["n_obj"], original=original)
        for arm in ARMS:
            proposal = external[key][arm]["slots"]
            row[arm + "_proposal"] = proposal
            row[arm] = proposal if decisions[key][arm]["accepted"] else original
        rows.append(row)
    mismatches = [[sid, seed] for (sid, seed), r in decisions.items() if not r["source_slots_reproduced"]]
    report = dict(scope="H2 retrospective pixel replay", device=device,
                  evidence_sha256=file_hash(evidence), total_requested=sum(row["n"] for row in rows),
                  model_revisions={AUX_MODELS[n]: locks[AUX_MODELS[n]] for n in WEIGHTS},
                  source_gdino_discrepancies=mismatches, decisions=list(decisions.values()),
                  metrics=summarize(rows), rows=rows)
    atomic_json(output, report)
    for arm in ("original", *ARMS):
        r = report["metrics"][arm]
        print(f"{arm}: {r['opr']:.2%}, {r['raw']}/{report['total_requested']}, +{r['gained']}/-{r['lost']}")
    if mismatches:
        print(f"Grounding DINO source matches differ from the archive for {len(mismatches)} image(s).")
    print(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--gdino-path", type=Path)
    parser.add_argument("--owl-path", type=Path)
    args = parser.parse_args()
    run(args.evidence, args.output, args.device, args.gdino_path, args.owl_path)
