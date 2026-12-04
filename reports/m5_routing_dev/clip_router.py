"""Rank GDINO-accepted slots by independent crop CLIP margin. No OWLv2 import or labels."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import cv2
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from ocsd.data import QD_CLASSES, load_scene
from ocsd.provenance import atomic_json, digest, file_hash
from ocsd.sketch import article, square_crop
from ocsd.vision import CLIPScorer

REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
SHA_WEIGHTS = "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb"
BUDGET = 2
SPEC = {
    "population": "All 12 recorded H2 image identities, start from prior framed proposal if internally accepted and otherwise original source.",
    "exclusions": "Previously routed Grounding DINO missing IDs are excluded even if now recovered; only current Grounding DINO matches are eligible.",
    "input": "Center a square crop on each requested sketch box, side 1.24 times larger than maximum box dimension, using OCSD square_crop (.12 per side), render 224 RGB.",
    "model": "openai/clip-vit-large-patch14",
    "model_revision": REVISION,
    "weight_sha256": SHA_WEIGHTS,
    "classes": sorted(set(QD_CLASSES.values())),
    "queries": "One English 'a photo of {indefinite article} {class}.' per QuickDraw class and one 'a photo of the scenery {scene.bg}.' per scene.",
    "score": "Cosine similarity to expected class minus strongest alternative (any other class or scene background). Lower margin ranks first; tie goes to lower input slot index.",
    "budget": BUDGET,
    "decision": "Take lowest two eligible margins per image or all eligible if fewer. Apply same rule to every scene and seed.",
    "outcome": "After saving choices, compare to external slot matches. Report precision, recall among remaining misses, correct slots at risk, and the upper bound if only selected slot outcomes could change. Only measured edited full images have OPR."
}

def rank_slots(model, pixels, scene, eligible_slots):
    """Return two suspect IDs and diagnostic margins for all slots, using only model inputs."""
    classes = sorted(set(QD_CLASSES.values()) | {o.cls for o in scene.objects})
    texts = [f"a photo of {article(c)} {c}." for c in classes]
    labels = [*classes, "scene background"]
    embeddings = model.text_emb([*texts, f"a photo of the scenery {scene.bg}."])
    records = []
    for idx, obj in enumerate(scene.objects):
        crop, _ = square_crop(pixels, obj.box, 224, margin=.12)
        scores = (model.image_emb([crop]) @ embeddings.T)[0].cpu().numpy()
        assert np.isfinite(scores).all()
        target = classes.index(obj.cls)
        best = max((j for j in range(len(labels)) if j != target), key=lambda j: scores[j])
        records.append(dict(slot=idx, cls=obj.cls, eligible=idx in eligible_slots,
                            target_cosine=float(scores[target]), strongest_other=labels[best],
                            other_cosine=float(scores[best]), margin=float(scores[target] - scores[best])))
    ranked = sorted((r for r in records if r["eligible"]), key=lambda r: (r["margin"], r["slot"]))
    return [r["slot"] for r in ranked[:BUDGET]], records


def scan(archive_path, decisions_path, weights, device, output):
    frozen = json.loads((HERE / "protocol.json").read_text())
    assert frozen["rule"] == SPEC and file_hash(archive_path) == frozen["archive_sha256"]
    assert file_hash(decisions_path) == frozen["previous_internal_decisions_sha256"]
    assert file_hash(weights / "model.safetensors") == SHA_WEIGHTS
    accepted = {(r["sid"], r["seed"]):r for r in json.loads(decisions_path.read_text()) if r["arm"] == "framed"}
    model = CLIPScorer(device=device, model_id=str(weights))
    rows = []
    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))["cases"]
        assert set(accepted) == {(r["sid"], r["seed"]) for r in manifest} and len(manifest) == 12
        for r in manifest:
            sid, seed = r["sid"], r["seed"]
            prev = accepted[sid, seed]
            sha = r["framed_sha256"] if prev["accepted"] else r["source_sha256"]
            if prev["accepted"]:
                assert prev["proposal_sha256"] == sha
            raw = archive.read("pixels/"+sha+".png")
            assert hashlib.sha256(raw).hexdigest() == sha
            with Image.open(io.BytesIO(raw)) as im:
                pixels = np.array(im.convert("RGB"))
            scene = load_scene(str(ROOT / "assets/heldout_v2/quickdraw" / sid))
            current = prev["gdino_proposed"] if prev["accepted"] else prev["archived_gdino"]
            eligible = set(current) - set(prev["target"])
            assert eligible == set(prev["archived_gdino"])
            selected, scores = rank_slots(model, pixels, scene, eligible)
            rows.append(dict(sid=sid, seed=seed, source_sha256=sha, selected=selected,
                             eligible=sorted(eligible), scores=scores))
            print(sid, seed, selected, flush=True)
    atomic_json(output, dict(protocol_sha256=file_hash(HERE/"protocol.json"), cases=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze","scan"])
    parser.add_argument("--archive", type=Path, default=ROOT/"reports/m2_h2_replay/ocsd_m2_h2_evidence.zip")
    parser.add_argument("--internal", type=Path, default=ROOT/"reports/m2_h2_replay/internal_decisions.json")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE/"choices.json")
    parser.add_argument("--device", choices=["cpu","mps","cuda"], default="mps")
    args = parser.parse_args()
    if args.stage == "freeze":
        plan = dict(rule=SPEC, archive_sha256=file_hash(args.archive),
                    previous_internal_decisions_sha256=file_hash(args.internal),
                    code_sha256=file_hash(__file__))
        path = HERE/"protocol.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError("Refusing to replace a different frozen protocol.")
        atomic_json(path, plan)
    else:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cv2.setNumThreads(1)
        if args.device=="mps":
            torch.mps.set_per_process_memory_fraction(.40)
        scan(args.archive, args.internal, args.weights, args.device, args.output)
