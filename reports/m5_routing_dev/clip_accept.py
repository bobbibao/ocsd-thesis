"""Predeclared H2 ablation of internal CLIP acceptance on the fixed two-slot route.

Enumerate possible states with GDINO, unload it, then decide using CLIP and
the recorded GDINO constraints. Score selected full images in a fresh process.
"""
import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from clip_router import SHA_WEIGHTS, rank_slots
from repair import (DESIGN, EVIDENCE_SHA, HERE, LOCK, PRIOR, WEIGHTS, atomic_json,
                    dense_study, file_hash, infer, load, make_proposal, matches,
                    packet, scene_data, summarize, write_image)
from ocsd.vision import CLIPScorer, GroundingDINO, OWLv2

PROTOCOL = HERE/"clip_accept_protocol.json"
TREE = HERE/"clip_accept_tree.json"
DECISIONS = HERE/"clip_accept_decisions.json"
SCRATCH = HERE/"clip_accept_states"
RULE = {
    "scope":"H2 retrospective secondary ablation, same 12 images and starting state as strict repair.",
    "route":"Use exactly the ordered zero-to-two suspects in the already frozen CLIP route.",
    "edit":DESIGN["proposal"],
    "protection":DESIGN["protection"],
    "accept":"Apply an edit only if pixels change, the edited slot's CLIP margin (expected class cosine minus strongest other class/background cosine) strictly increases, and the full-scene GDINO .35 retains every previously matched ID including the edited slot. CLIP scoring is identical to the route, with text classes and crop geometry fixed. One proposal per slot, no resorting or retries.",
    "evaluation":DESIGN["evaluation"],
}


def file_for(row, node):
    return SCRATCH / f"{row['sid']}_s{row['seed']}_{node}.png"


def verify_inputs(pack):
    if pack["choices_sha256"] != file_hash(HERE/"choices.json") or pack["protocol_sha256"] != file_hash(PROTOCOL):
        raise ValueError("Frozen input identity differs")


def prepare(model):
    scenes=scene_data()
    cfg=dense_study.configurations(dense_study.references()[0],fixed=True)[dense_study.ALTERNATE]
    cases=[]
    for row,route,expected,source in packet():
        scene=scenes[row["sid"]]
        source_dets,basecheck=infer(model,scene,source,.35)
        if matches(basecheck)!=expected:
            raise ValueError(f"GDINO baseline differs for {scene.sid}/{row['seed']}")
        tree={}
        def add(name,current,parent=None,step=None):
            if name=="source":
                dets,check=source_dets,basecheck
            else:
                dets,check=infer(model,scene,current,.35)
            tree[name]=dict(parent=parent,step=step,slots=matches(check),sha256=write_image(file_for(row,name),current))
            return dets,check
        # Keep the full detection coordinates on this actual state for protection.
        add("source",source)
        selects=route["selected"]
        if selects:
            p0,info0=make_proposal(scene,selects[0],source,source_dets,basecheck,cfg)
            pd,pc=add("first",p0,"source",info0)
            if len(selects)==2:
                for label,pixels,dets,check in (("source",source,source_dets,basecheck),("first",p0,pd,pc)):
                    p1,info1=make_proposal(scene,selects[1],pixels,dets,check,cfg)
                    add("second_from_"+label,p1,label,info1)
        cases.append(dict(sid=scene.sid,seed=row["seed"],source_sha256=route["source_sha256"],selected=selects,n=scene.n,nodes=tree))
        print(scene.sid,row["seed"],"internal states ready",flush=True)
    atomic_json(TREE,dict(choices_sha256=file_hash(HERE/"choices.json"),protocol_sha256=file_hash(PROTOCOL),cases=cases))


def pixels(row,node):
    path=file_for(row,node)
    if file_hash(path)!=row["nodes"][node]["sha256"]:
        raise ValueError(f"State pixels changed {path.name}")
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def choose(model):
    state=load(TREE)
    verify_inputs(state)
    scenes=scene_data()
    decisions=[]
    for row in state["cases"]:
        scene=scenes[row["sid"]]
        @lru_cache(maxsize=4)
        def margins(node):
            _,records=rank_slots(model,pixels(row,node),scene,range(scene.n))
            return {r["slot"]:r["margin"] for r in records}
        path="source"
        steps=[]
        for i,slot in enumerate(row["selected"]):
            proposal="first" if i==0 else "second_from_"+path
            before,after=row["nodes"][path],row["nodes"][proposal]
            prior_margin=margins(path)[slot]
            next_margin=margins(proposal)[slot]
            retain=set(before["slots"])<=set(after["slots"])
            accepted=bool(after["step"]["changed_pixels"] and retain and next_margin>prior_margin)
            steps.append(dict(source_node=path,proposal_node=proposal,slot=slot,margin_before=prior_margin,
                              margin_after=next_margin,retained_all=retain,accepted=accepted))
            if accepted:
                path=proposal
        decisions.append(dict(sid=row["sid"],seed=row["seed"],steps=steps,final_node=path,
                              final_sha256=row["nodes"][path]["sha256"]))
    atomic_json(DECISIONS,dict(protocol_sha256=file_hash(PROTOCOL),tree_sha256=file_hash(TREE),
                               choices_sha256=file_hash(HERE/"choices.json"),cases=decisions))


def score(model):
    state,decisions=load(TREE),load(DECISIONS)
    verify_inputs(state)
    verify_inputs(decisions)
    if decisions["tree_sha256"]!=file_hash(TREE):
        raise ValueError("GDINO state tree changed since decisions")
    scenes=scene_data()
    references={(r["sid"],r["seed"]):r["framed"] for r in load(PRIOR/"independent_verification.json")["rows"]}
    indexed={(r["sid"],r["seed"]):r for r in decisions["cases"]}
    rows=[]
    for row in state["cases"]:
        key=row["sid"],row["seed"]
        scene=scenes[key[0]]
        base=matches(infer(model,scene,pixels(row,"source"),.30)[1])
        if base!=references[key]:
            raise ValueError(f"OWLv2 baseline mismatch {key}")
        d=indexed[key]
        final=d["final_node"]
        if d["final_sha256"]!=row["nodes"][final]["sha256"]:
            raise ValueError(f"Selected image differs {key}")
        found=base if final=="source" else matches(infer(model,scene,pixels(row,final),.30)[1])
        rows.append(dict(sid=key[0],seed=key[1],n=scene.n,baseline=base,clip_accept=found))
    metrics={name:summarize(rows,name) for name in ("baseline","clip_accept")}
    accepted=sum(s["accepted"] for d in decisions["cases"] for s in d["steps"])
    budget=sum(len(d["steps"]) for d in decisions["cases"])
    atomic_json(HERE/"clip_accept_result.json",dict(scope=RULE["scope"],decisions_sha256=file_hash(DECISIONS),
                                                    metrics=metrics,accepted=accepted,attempts=budget,rows=rows))
    print("CLIP gate",metrics["clip_accept"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("lock","prepare","choose","score"))
    parser.add_argument("weights",type=Path,nargs="?")
    parser.add_argument("--device",choices=("cpu","mps","cuda"),default="mps")
    args=parser.parse_args()
    frozen=dict(**RULE,evidence_sha256=EVIDENCE_SHA,choices_sha256=file_hash(HERE/"choices.json"),
                original_repair_protocol_sha256=file_hash(LOCK),original_repair_code_sha256=file_hash(HERE/"repair.py"),
                clip_router_sha256=file_hash(HERE/"clip_router.py"),code_sha256=file_hash(__file__))
    if args.stage=="lock":
        if PROTOCOL.exists() and load(PROTOCOL)!=frozen:
            raise ValueError("CLIP acceptance protocol already frozen with different contents")
        atomic_json(PROTOCOL,frozen)
    else:
        if load(PROTOCOL)!=frozen:
            raise ValueError("CLIP protocol differs")
        expected={"prepare":WEIGHTS["gdino"],"choose":SHA_WEIGHTS,"score":WEIGHTS["owlv2"]}[args.stage]
        if file_hash(args.weights/"model.safetensors")!=expected:
            raise ValueError("Unexpected model")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cv2.setNumThreads(1)
        if args.device=="mps":
            torch.mps.set_per_process_memory_fraction(.46)
        model_class={"prepare":GroundingDINO,"choose":CLIPScorer,"score":OWLv2}[args.stage]
        worker={"prepare":prepare,"choose":choose,"score":score}[args.stage]
        worker(model_class(args.device,str(args.weights)))
