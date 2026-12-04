"""Frozen next-two-rank ablation on the same 12 H2 development images.

Run stages lock, generate, boxes, masks, prepare, choose, score in separate processes.
Models use one Metal device and a single CPU thread. The external scorer runs last.
"""
import argparse
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent
sys.path.insert(0, str(OLD))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import donors
import repair
import clip_accept
from clip_router import SHA_WEIGHTS
from ocsd.vision import CLIPScorer, GroundingDINO, OWLv2
from ocsd.provenance import atomic_json, file_hash
from repair import load
from PIL import Image
import cv2
import numpy as np
import torch

CHOICES = HERE / "choices.json"
PROTOCOL = HERE / "protocol.json"
TREE = HERE / "tree.json"
DECISIONS = HERE / "decisions.json"
SCRATCH = Path(os.environ.get("OCSD_RANK34_SCRATCH", "/tmp/ocsd_ranks34_states"))
IMPLEMENTATION = ["clip_accept.py", "repair.py", "clip_router.py", "donors.py"]
PRIOR_INPUTS = ["choices.json", "protocol.json", "clip_accept_decisions.json", "clip_accept_tree.json", "clip_accept_protocol.json"]
STUDY = {
    "scope": "Prospectively fixed next-two-rank ablation on the same six H2 development scenes and two seeds.",
    "baseline": "Full-scene pixels selected by the prior two-rank CLIP acceptance study, with its final GDINO slot identities.",
    "route": "Take ranks three and four from the original eligible margin ordering, sorting ascending by margin and slot ID. Never rescore order. One attempt per rank.",
    "proposal": clip_accept.RULE["edit"],
    "protection": clip_accept.RULE["protection"],
    "acceptance": clip_accept.RULE["accept"],
    "scoring": "Seal all final PNG digests before scoring. Reproduce every previous matched slot for the starting images using full-scene OWLv2 at 0.30 and IoU 0.10. Report scene-macro OPR, paired gain/loss, and scene-bootstrap paired interval.",
}


def keyed(pack):
    result = {(r["sid"], r["seed"]): r for r in pack["cases"]}
    if len(result) != len(pack["cases"]) or len(result) != 12:
        raise ValueError("Incomplete baseline panel")
    return result


def fixed(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f"Frozen artifact differs: {path}")
    else:
        atomic_json(path, value)


def protocol():
    return dict(**STUDY, choices_sha256=file_hash(CHOICES), source_files={p: file_hash(OLD/p) for p in PRIOR_INPUTS},
                code_sha256=file_hash(__file__), reused_implementations={p: file_hash(OLD/p) for p in IMPLEMENTATION})


def lock():
    original, tree, decisions = (load(OLD/name) for name in ("choices.json", "clip_accept_tree.json", "clip_accept_decisions.json"))
    old_choice = file_hash(OLD/"choices.json")
    old_protocol = file_hash(OLD/"clip_accept_protocol.json")
    if original["protocol_sha256"] != file_hash(OLD/"protocol.json") or decisions["tree_sha256"] != file_hash(OLD/"clip_accept_tree.json"):
        raise ValueError("Previous route or decision tree changed")
    for pack in (tree, decisions):
        if pack["choices_sha256"] != old_choice or pack["protocol_sha256"] != old_protocol:
            raise ValueError("Previous input receipt differs")
    old_tree, old_decisions = keyed(tree), keyed(decisions)
    rows = []
    for k, r in keyed(original).items():
        dec, states = old_decisions[k], old_tree[k]
        old_slot_order = [s["slot"] for s in sorted((s for s in r["scores"] if s["eligible"]), key=lambda s:(s["margin"],s["slot"]))]
        if sorted(old_slot_order) != sorted(r["eligible"]) or old_slot_order[:2] != r["selected"]:
            raise ValueError(f"Prior route mismatch {k}")
        if [step["slot"] for step in dec["steps"]] != r["selected"] or states["selected"] != r["selected"]:
            raise ValueError(f"Prior steps mismatch {k}")
        final = dec["final_node"]
        image = Path("clip_accept_states") / f"{k[0]}_s{k[1]}_{final}.png"
        src = states["nodes"][final]
        if src["sha256"] != dec["final_sha256"] or file_hash(OLD/image) != dec["final_sha256"]:
            raise ValueError(f"Baseline image mismatch {k}")
        selected = old_slot_order[2:4]
        if len(selected) != 2 or not set(selected) <= set(src["slots"]):
            raise ValueError(f"Unroutable baseline {k}")
        rows.append(dict(sid=k[0], seed=k[1], original_ranked=old_slot_order,
                         selected=selected, source_file=str(image), source_sha256=src["sha256"], source_slots=src["slots"]))
    fixed(CHOICES, dict(original_choices_sha256=old_choice, prior_decisions_sha256=file_hash(OLD/"clip_accept_decisions.json"), cases=rows))
    fixed(PROTOCOL, protocol())


def packet():
    for case in load(CHOICES)["cases"]:
        p = OLD / case["source_file"]
        if file_hash(p) != case["source_sha256"]:
            raise ValueError(f"Invalid accepted baseline {p}")
        with Image.open(p) as im:
            yield case, case, case["source_slots"], np.array(im.convert("RGB"))


def reuse_donors():
    # Original donor generator already imports earlier M2 H2 donors and validates their receipt.
    # In addition reuse a top-two donor only after validating its stamp, raw PNG and lock.
    pack = load(OLD/"generation_results.json")
    original_sha = file_hash(OLD/"choices.json")
    if pack["choices_sha256"] != original_sha:
        raise ValueError("Previous donor receipt changed")
    scenes, targets = donors.target_cases(CHOICES)
    cfg = donors.dense_study.configurations(donors.dense_study.references()[0],fixed=True)[donors.dense_study.ALTERNATE]
    available = {(r["sid"],r["slot"]):r for r in pack["rows"]}
    dest = HERE/"crops"
    dest.mkdir(exist_ok=True)
    for key in targets:
        if key not in available:
            continue
        r = available[key]
        src = OLD/"crops"/r["filename"]
        info, _, prompt, _ = donors.object_patch(scenes[key[0]],key[1],cfg)
        if (file_hash(src) != r["sha256"] or r["choices_sha256"] != original_sha or
                info.__dict__ != r["crop_info"] or prompt != r["prompt"] or r["seed"] != 17*key[1]+1):
            raise ValueError(f"Cached donor mismatch {key}")
        dst = dest/src.name
        shutil.copyfile(src,dst)
        atomic_json(dst.with_suffix(".json"), dict(r, choices_sha256=file_hash(CHOICES), reused=True, source_choices_sha256=original_sha))


def save_finals():
    tree, dec = load(TREE), load(DECISIONS)
    clip_accept.verify_inputs(tree)
    clip_accept.verify_inputs(dec)
    if dec["tree_sha256"] != file_hash(TREE):
        raise ValueError("Decision tree differs")
    states = keyed(tree)
    dest = HERE/"finals"
    dest.mkdir(exist_ok=True)
    files = []
    for k,r in keyed(dec).items():
        node = r["final_node"]
        src = clip_accept.file_for(states[k],node)
        if file_hash(src) != r["final_sha256"] or r["final_sha256"] != states[k]["nodes"][node]["sha256"]:
            raise ValueError(f"Final image identity differs {k}")
        dst = dest/f"{k[0]}_s{k[1]}.png"
        shutil.copyfile(src,dst)
        files.append(dict(sid=k[0],seed=k[1],path=str(dst.relative_to(HERE)),sha256=file_hash(dst),gdino_slots=states[k]["nodes"][node]["slots"]))
    fixed(HERE/"final_manifest.json",dict(decisions_sha256=file_hash(DECISIONS),cases=files))


def score(model):
    manifest, sealed, baseline = load(HERE/"final_manifest.json"),load(DECISIONS),load(OLD/"clip_accept_result.json")
    clip_accept.verify_inputs(sealed)
    if (manifest["decisions_sha256"] != file_hash(DECISIONS) or sealed["tree_sha256"] != file_hash(TREE)
            or baseline["decisions_sha256"] != file_hash(OLD/"clip_accept_decisions.json")):
        raise ValueError("Score inputs differ")
    refs = {(r["sid"],r["seed"]):r["clip_accept"] for r in baseline["rows"]}
    scenes, finals = repair.scene_data(), keyed(manifest)
    rows = []
    for case, _, _, source in packet():
        k = case["sid"],case["seed"]
        scene = scenes[k[0]]
        found = repair.matches(repair.infer(model,scene,source,.30)[1])
        if found != refs[k]:
            raise ValueError(f"External baseline differs {k}")
        endpoint = finals[k]
        p = HERE/endpoint["path"]
        if file_hash(p) != endpoint["sha256"]:
            raise ValueError(f"Final pixels differ {k}")
        with Image.open(p) as im:
            after = repair.matches(repair.infer(model,scene,np.array(im.convert("RGB")),.30)[1])
        rows.append(dict(sid=k[0],seed=k[1],n=scene.n,baseline=found,ranks34=after,gained=sorted(set(after)-set(found)),lost=sorted(set(found)-set(after))))
    gen = load(HERE/"generation_results.json")["rows"]
    steps = [s for d in sealed["cases"] for s in d["steps"]]
    result = dict(protocol_sha256=file_hash(PROTOCOL),final_manifest_sha256=file_hash(HERE/"final_manifest.json"),
                  decisions_sha256=file_hash(DECISIONS),old_result_sha256=file_hash(OLD/"clip_accept_result.json"),
                  metrics={arm:repair.summarize(rows,arm) for arm in ("baseline","ranks34")}, attempts=len(steps),
                  accepted=sum(s["accepted"] for s in steps), unique_donors=len(gen), reused_donors=sum(r["reused"] for r in gen), rows=rows)
    atomic_json(HERE/"result.json",result)
    print(result["metrics"]["ranks34"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("lock","generate","boxes","masks","prepare","choose","score"))
    parser.add_argument("weights",nargs="?",type=Path)
    args = parser.parse_args()
    if args.stage == "lock":
        lock()
        return
    if protocol() != load(PROTOCOL):
        raise ValueError("Protocol fingerprint changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.mps.set_per_process_memory_fraction(.46)
    repair.HERE = donors.HERE = clip_accept.HERE = HERE
    clip_accept.PROTOCOL, clip_accept.TREE, clip_accept.DECISIONS = PROTOCOL,TREE,DECISIONS
    clip_accept.SCRATCH, clip_accept.packet = SCRATCH,packet
    if args.stage == "generate":
        reuse_donors()
        donors.generate(CHOICES,args.weights)
    elif args.stage in ("boxes","masks"):
        donors.segment(args.stage,CHOICES,args.weights)
    else:
        stages = {"prepare":(GroundingDINO,repair.WEIGHTS["gdino"],clip_accept.prepare),
                  "choose":(CLIPScorer,SHA_WEIGHTS,clip_accept.choose),
                  "score":(OWLv2,repair.WEIGHTS["owlv2"],score)}
        cls, sha, worker = stages[args.stage]
        if file_hash(args.weights/"model.safetensors") != sha:
            raise ValueError("Unexpected model checkpoint")
        worker(cls("mps",str(args.weights)))
        if args.stage == "choose":
            save_finals()


if __name__ == "__main__":
    main()
