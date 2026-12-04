"""Paired comparison of the frozen expanded M5 route on twelve existing H2 scenes/seeds."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from ocsd import dense_study
from ocsd.data import load_scene
from ocsd.m4_study import boot
from ocsd.matching import consistency, verify_score
from ocsd.method import ObjectResult, compose_foreground, protect_regions
from ocsd.provenance import atomic_json, file_hash
from ocsd.sketch import square_crop
from ocsd.vision import GroundingDINO, OWLv2
from tools.verify_m2_replay import WEIGHTS

PRIOR = HERE.parent / "m2_h2_replay"
EVIDENCE = PRIOR / "ocsd_m2_h2_evidence.zip"
LOCK = HERE / "repair_protocol.json"
EVIDENCE_SHA = "90bb90a0f2d52721a81a92faf12f6a66cd161be54bb43ee5ce42b2954528e3f7"
DESIGN = {
    "split": "H2 retrospective development, six sketches and two seeds, starting from the 73.26% late-framed images.",
    "route": "The CLIP routing file is sealed before repair. Apply its selected internal matches in rank order. Exclude all originally internally missing slots. Maximum two attempts per image.",
    "proposal": "Seed-shared raw M2 draw index 1, original slot, margin 0.35, fixed frame text. Use GDINO/SAM, baseline mask-IoU placement, hard pixel insertion, no refinement.",
    "protection": "Exclude the current target from the protection map. Protect every other currently GDINO-matched target sketch mask and detector box.",
    "acceptance": "After each proposed insertion require changed pixels, strictly increased full-scene verify_score, and retention of every previously matched GDINO slot including the edited slot. Use a rejected proposal only in a separate always-apply diagnostic trajectory.",
    "evaluation": "Lock all 12 internal decisions first. Independent OWLv2, full scene, .30 detection and .10 same-class Hungarian IoU; mean seeds then mean scenes. Report paired slot gains/losses, cost and scene bootstrap CI.",
}


def load(path):
    return json.loads(Path(path).read_text())


def packet():
    if file_hash(EVIDENCE) != EVIDENCE_SHA:
        raise ValueError("The original pixel evidence ZIP differs from the locked source")
    decisions = {(r["sid"], r["seed"]): r for r in load(PRIOR/"internal_decisions.json") if r["arm"] == "framed"}
    choices = load(HERE/"choices.json")["cases"]
    routes = {(c["sid"], c["seed"]): c for c in choices}
    with ZipFile(EVIDENCE) as z:
        cases = json.loads(z.read("manifest.json"))["cases"]
        if len(cases) != 12 or len(choices) != 12 or len(routes) != 12 or set(routes) != set(decisions):
            raise ValueError("Incomplete or duplicated H2 cases")
        for row in cases:
            key = row["sid"], row["seed"]
            decision, route = decisions[key], routes[key]
            digest = row["framed_sha256" if decision["accepted"] else "source_sha256"]
            data = z.read("pixels/"+digest+".png")
            if route["source_sha256"] != digest or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Source mismatch for {key}")
            internal = decision["gdino_proposed"] if decision["accepted"] else decision["archived_gdino"]
            selected = route["selected"]
            if (len(set(selected)) != len(selected) or len(selected) > 2
                    or not set(selected) <= set(internal) - set(decision["target"])):
                raise ValueError(f"Invalid repair route for {key}")
            yield row, route, internal, np.array(Image.open(io.BytesIO(data)).convert("RGB"))


def scene_data():
    return {p.name: load_scene(str(p)) for p in dense_study.pilot_scenes(2)}


def input_paths(sid, slot):
    filename = f"{sid}_{slot}_framed_1.png"
    for base in (HERE, PRIOR):
        crop = base / "crops" / filename
        mask = base / "masks" / filename
        if crop.is_file() and mask.is_file():
            return crop, mask
    raise FileNotFoundError(filename)


@lru_cache(maxsize=64)
def material(sid, slot):
    crop, mask = input_paths(sid, slot)
    with Image.open(crop) as im:
        rgb = np.array(im.convert("RGB"))
    with Image.open(mask) as im:
        matte = np.array(im.convert("L")) > 127
    if rgb.shape != (512, 512, 3) or matte.shape != (512,512) or not matte.any():
        raise ValueError(f"Invalid framed donor at {sid}/{slot}")
    return rgb, matte, file_hash(crop), file_hash(mask)


def make_proposal(scene, slot, current, dets, before, cfg):
    obj = scene.objects[slot]
    rgb, mask, crop_sha, mask_sha = material(scene.sid, slot)
    sk, info = square_crop(obj.sketch, obj.box, 512, margin=.35)
    assets = [None] * scene.n
    assets[slot] = ObjectResult(rgb, mask, info, 0., 2, sk, candidate_index=1)
    fg, _, covered = compose_foreground(scene, assets, cfg)
    keep = list(before["matched"])
    keep[slot] = (-1, 0.)
    edit = protect_regions(covered, [o.mask for o in scene.objects], {"matched":keep}, dets)
    proposed = np.where(edit[...,None], fg, current)
    audit = dict(slot=slot, cls=obj.cls, crop_sha256=crop_sha, mask_sha256=mask_sha,
                 covered=int(covered.sum()), allowed=int(edit.sum()), changed_pixels=int(np.any(proposed != current, axis=2).sum()))
    return proposed, audit


def matches(check):
    return [i for i, (idx, _) in enumerate(check["matched"]) if idx >= 0]


def write_image(path, image):
    path.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(image).save(path)
    return file_hash(path)


def infer(model, scene, image, threshold):
    dets = model(image, [o.cls for o in scene.objects], thr=threshold)
    return dets, consistency(scene, dets, .10)


def repair_case(model, cfg, scene, baseline, route, expected):
    cache = {}
    def detect(image):
        key = hashlib.sha256(image.tobytes()).digest()
        if key not in cache:
            cache[key] = infer(model, scene, image, .35)
        return cache[key]
    _, initial = detect(baseline)
    if matches(initial) != expected:
        raise ValueError(f"Original internal matches diverged for {scene.sid}/{route['seed']}")
    output = {}
    for arm in ("strict", "always"):
        current = baseline
        cumulative = []
        for slot in route["selected"]:
            dets, before = detect(current)
            proposed, step = make_proposal(scene, slot, current, dets, before, cfg)
            _, after = detect(proposed)
            retained = set(matches(before)) <= set(matches(after))
            strict_accept = bool(step["changed_pixels"] and retained and verify_score(after) > verify_score(before))
            step.update(before=matches(before), proposed=matches(after), score_before=float(verify_score(before)),
                        score_proposed=float(verify_score(after)), passes=strict_accept)
            cumulative.append(step)
            if arm == "always" or strict_accept:
                current = proposed
        dst = HERE / "finals" / arm / f"{scene.sid}_s{route['seed']}.png"
        output[arm] = dict(attempts=cumulative, final_sha256=write_image(dst, current))
    output["gdino_calls_including_diagnostic"] = len(cache)
    return output


def run_repair(model):
    scenes = scene_data()
    cfg = dense_study.configurations(dense_study.references()[0],fixed=True)[dense_study.ALTERNATE]
    decisions = []
    for row, route, expected, baseline in packet():
        scene = scenes[row["sid"]]
        outcome = repair_case(model, cfg, scene, baseline, route, expected)
        decisions.append(dict(sid=scene.sid, seed=row["seed"], source_sha256=route["source_sha256"],
                              selected=route["selected"], original_gdino=expected, **outcome))
        print(scene.sid, row["seed"], route["selected"], flush=True)
    atomic_json(HERE/"repair_decisions.json", dict(protocol_sha256=file_hash(LOCK),
                choices_sha256=file_hash(HERE/"choices.json"), cases=decisions))


def summarize(rows, arm):
    by_scene = defaultdict(list)
    gains = losses = raw = 0
    total = sum(r["n"] for r in rows)
    for row in rows:
        before, after = set(row["baseline"]), set(row[arm])
        gains += len(after-before)
        losses += len(before-after)
        raw += len(after)
        by_scene[row["sid"]].append((len(before)/row["n"], len(after)/row["n"]))
    paired = {}
    for sid, observations in sorted(by_scene.items()):
        before = mean(v[0] for v in observations)
        after = mean(v[1] for v in observations)
        paired[sid] = dict(baseline=before, opr=after, delta=after-before)
    _, lo, hi = boot(np.array([r["delta"] for r in paired.values()]))
    return dict(opr=mean(r["opr"] for r in paired.values()), raw=raw, requested=total,
                gained=gains, lost=losses, per_scene=paired, paired_interval=[lo,hi])


def run_score(model):
    pack = load(HERE/"repair_decisions.json")
    if pack["choices_sha256"] != file_hash(HERE/"choices.json") or pack["protocol_sha256"] != file_hash(LOCK):
        raise ValueError("Route or repair protocol changed after decisions")
    decisions = {(r["sid"],r["seed"]):r for r in pack["cases"]}
    reference = {(r["sid"],r["seed"]):r["framed"] for r in load(PRIOR/"independent_verification.json")["rows"]}
    scenes, rows = scene_data(), []
    for row, route, _, base in packet():
        key = row["sid"],row["seed"]
        scene = scenes[key[0]]
        observed = matches(infer(model,scene,base,.30)[1])
        if observed != reference[key]:
            raise ValueError(f"OWLv2 did not reproduce per-slot baseline for {key}")
        record = dict(sid=key[0], seed=key[1], n=scene.n, baseline=observed)
        for arm in ("strict","always"):
            r = decisions[key][arm]
            path = HERE/"finals"/arm/f"{key[0]}_s{key[1]}.png"
            if file_hash(path) != r["final_sha256"]:
                raise ValueError(f"Changed endpoint image for {key}/{arm}")
            with Image.open(path) as im:
                pixels = np.array(im.convert("RGB"))
            record[arm] = observed if np.array_equal(pixels,base) else matches(infer(model,scene,pixels,.30)[1])
        rows.append(record)
    unique = {(d['sid'],i) for d in decisions.values() for i in d['selected']}
    cached = sum((PRIOR/'crops'/f"{sid}_{i}_framed_1.png").is_file() for sid,i in unique)
    budget = dict(occurrences=sum(len(d["selected"]) for d in decisions.values()), unique_draws=len(unique),
                  reused_from_prior=cached, newly_generated=len(unique)-cached,
                  accepted=sum(s["passes"] for d in decisions.values() for s in d["strict"]["attempts"]))
    scores = {arm:summarize(rows,arm) for arm in ("baseline","strict","always")}
    atomic_json(HERE/"repair_result.json", dict(scope="H2 retrospective development", decisions_sha256=file_hash(HERE/"repair_decisions.json"),
                                                metrics=scores, budget=budget, rows=rows))
    for arm,r in scores.items():
        print(f"{arm}: {r['opr']:.2%}, {r['raw']}/{r['requested']}, +{r['gained']}/-{r['lost']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock","repair","score"))
    parser.add_argument("weights", type=Path, nargs="?")
    parser.add_argument("--device", choices=("cpu","mps","cuda"), default="mps")
    args = parser.parse_args()
    protocol = dict(**DESIGN, evidence_sha256=EVIDENCE_SHA, implementation_sha256=file_hash(__file__))
    if args.stage == "lock":
        if LOCK.exists() and load(LOCK) != protocol:
            raise ValueError("Repair design differs from existing protocol")
        atomic_json(LOCK,protocol)
    else:
        if not LOCK.exists() or load(LOCK) != protocol:
            raise ValueError("Repair protocol differs from the pre-locked design")
        name = "gdino" if args.stage == "repair" else "owlv2"
        if file_hash(args.weights/"model.safetensors") != WEIGHTS[name]:
            raise ValueError("Invalid model weights")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cv2.setNumThreads(1)
        if args.device=="mps":
            torch.mps.set_per_process_memory_fraction(.46)
        cls = GroundingDINO if name == "gdino" else OWLv2
        worker = run_repair if name == "gdino" else run_score
        worker(cls(args.device,str(args.weights)))
