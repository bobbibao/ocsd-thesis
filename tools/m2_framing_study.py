"""Paired H3-only test of whole-object framing in M2 with two candidates per slot."""
import argparse
import gc
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from ocsd import dense_study as study
from ocsd.data import load_scene
from ocsd.matching import consistency, match_objects
from ocsd.methods import m2_dir_key
from ocsd.provenance import (MODEL_REVISIONS, atomic_json, digest, file_hash,
                             runtime_versions, source_identity)
from ocsd.sketch import CropInfo

CONTROL = "ocsd_alternate_donor"
FRAMED = "ocsd_m2_framed"
STAGES = ("m4_canvas", "m4_refined", "final")
ZIP_NAME = "ocsd_m2_framing_h3_results.zip"


def read_json(path):
    return json.loads(Path(path).read_text())


def plan_study():
    ref, _ = study.references()
    base = study.configurations(ref, fixed=True)[study.ALTERNATE]
    configs = {CONTROL: base, FRAMED: base.replace(m2_frame_second=True)}
    if (base.K != 2 or base.m2_per_seed or base.m5_repair_donor != "alternate"
            or m2_dir_key(base, 0) == m2_dir_key(configs[FRAMED], 0)):
        raise ValueError("The study needs two separate, seed-shared M2 banks with two candidates each")
    paths = study.pilot_scenes(3)
    models = read_json(study.ROOT / "docs/paper3_20261105/run_manifest.json")["model_revisions"]
    protocol = dict(split="H3 development only", scenes=[p.name for p in paths], seeds=list(study.SEEDS),
                    arms={k: v.to_dict() for k, v in configs.items()}, endpoint="final scene-macro OPR",
                    evaluator="owlv2", det_thr=.30, iou_thr=.10, target_opr=.80,
                    continuation="Candidate must exceed both 80% and its paired control on H3. No automatic holdout.",
                    manifest_sha256=file_hash(study.ROOT / "assets/heldout_v3/manifest.json"),
                    models=models, libraries=runtime_versions(), code=source_identity(), study_sha256=file_hash(__file__))
    return protocol, paths, configs


def render(folder, paths, configs):
    import torch
    from ocsd.engine import Engine
    from ocsd.runner import Runner
    from ocsd.vision import Vision

    cache = os.environ.get("HF_HOME")
    vis = Vision("cuda", cache_dir=cache)
    engine = Engine.from_pretrained("sd15", "cuda", True, load_adapter=False, cache_dir=cache)
    runner = Runner(engine, vis, str(folder / "outputs"), variants=configs, baselines={}, capture_dense_stages=True)
    runner.run(list(map(str, paths)), list(configs), study.SEEDS, "quickdraw")
    for path in paths:
        scene = load_scene(str(path))
        for arm in configs:
            for seed in study.SEEDS:
                if not runner.valid_image("quickdraw", arm, scene, seed):
                    raise RuntimeError(f"Incomplete or damaged stage evidence for {arm}/{scene.sid}/{seed}. Resume this run.")
    del runner, engine
    vis.unload()
    gc.collect()
    torch.cuda.empty_cache()


def rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def assess_bank(folder, bank, scene, arm, detect):
    """Probe each candidate before and after applying its own M2 mask in its own crop coordinates."""
    meta_path = bank / "objects.json"
    meta = read_json(meta_path)
    evidence = folder / "m2_reviews" / arm / scene.sid
    receipt = evidence / "scores.json"
    bank_hash = file_hash(meta_path)
    if receipt.exists():
        cached = read_json(receipt)
        if (cached["m2_bank_sha256"] == bank_hash and len(cached["slots"]) == 2 * scene.n
                and set(cached["previews"]) == {f"slot_{i:02}.jpg" for i in range(scene.n)} and all(
                (evidence / name).is_file() and file_hash(evidence / name) == sha
                for name, sha in cached["previews"].items())):
            return cached["slots"]
    evidence.mkdir(parents=True, exist_ok=True)
    classes = [obj.cls for obj in scene.objects]
    rows, hashes = [], {}
    for slot, (obj, record) in enumerate(zip(scene.objects, meta["objects"], strict=True)):
        panels = []
        for rank, image_prefix, mask_prefix in (("primary", "obj", "mask"), ("alternate", "alt", "altmask")):
            details = record if rank == "primary" else record["alternate"]
            info = CropInfo(**details.get("info", record["info"]))
            target = [(obj.cls, info.scene_to_crop(obj.box))]
            crop = rgb(bank / f"{image_prefix}_{slot:02}.png")
            with Image.open(bank / f"{mask_prefix}_{slot:02}.png") as image:
                mask = np.array(image.convert("L")) > 127
            masked = np.where(mask[..., None], crop, np.uint8(255))
            row = dict(sid=scene.sid, method=arm, slot=slot, cls=obj.cls, rank=rank,
                       candidate_index=details["candidate_index"], source_sha256=meta["checksums"][f"{image_prefix}_{slot:02}.png"],
                       mask_sha256=meta["checksums"][f"{mask_prefix}_{slot:02}.png"])
            for label, pixels in (("raw", crop), ("masked", masked)):
                detected = detect(pixels, classes, thr=.3)
                row[label] = match_objects(target, detected, iou_thr=.1)[0][0] >= 0
                panels.append(Image.fromarray(pixels).resize((192, 192), Image.Resampling.LANCZOS))
            rows.append(row)
        strip = Image.new("RGB", (4 * 192, 192))
        for column, panel in enumerate(panels):
            strip.paste(panel, (column * 192, 0))
        name = f"slot_{slot:02}.jpg"
        strip.save(evidence / name, quality=90)
        hashes[name] = file_hash(evidence / name)
    atomic_json(receipt, dict(m2_bank_sha256=bank_hash, slots=rows, previews=hashes,
                              columns=["primary raw", "primary masked", "alternate raw", "alternate masked"]))
    return rows


def assess_scene(folder, scene, arm, seed, log, detect):
    """The final endpoint calls the same detector and class-Hungarian rule as metrics._eval_one."""
    outputs = folder / "outputs"
    stem = outputs / "quickdraw" / arm / f"{scene.sid}_s{seed}"
    trace = stem.parent / "_diagnostics" / stem.name
    receipt = folder / "stage_scores" / arm / f"{stem.name}.json"
    signature = digest([log["sha256"], log["diagnostics"], log["m2_bank_sha256"]])
    if receipt.exists():
        cached = read_json(receipt)
        if cached["input_id"] == signature:
            return cached["stages"]
    rows = []
    classes = [o.cls for o in scene.objects]
    for stage in STAGES:
        path = stem.with_suffix(".png") if stage == "final" else trace / f"{stage}.png"
        detections = detect(rgb(path), classes, thr=.30)
        result = consistency(scene, detections, iou_thr=.10)
        slots = [i for i, (match, _) in enumerate(result["matched"]) if match >= 0]
        rows.append(dict(method=arm, sid=scene.sid, stage=stage, seed=seed, n_obj=scene.n,
                         n_preserved=len(slots), matched_slots=json.dumps(slots),
                         **{key: float(result[key]) for key in study.METRICS}))
    atomic_json(receipt, dict(input_id=signature, stages=rows))
    return rows


def measure(folder, paths, configs, detect):
    rows, bank_rows, costs, files = [], [], [], set()
    for path in paths:
        scene = load_scene(str(path))
        for arm, cfg in configs.items():
            bank_key = m2_dir_key(cfg, study.SEEDS[0])
            bank = folder / "outputs/quickdraw/_objects" / bank_key / scene.sid
            bank_rows.extend(assess_bank(folder, bank, scene, arm, detect))
            files.add(bank / "objects.json")
            for seed in study.SEEDS:
                stem = folder / "outputs/quickdraw" / arm / f"{scene.sid}_s{seed}"
                log_path = stem.with_suffix(".json")
                log = read_json(log_path)
                if (log["m2_key"] != bank_key or log["m2_bank_sha256"] != file_hash(bank / "objects.json")
                        or digest(log["cfg"]) != digest(cfg.to_dict()) or log["donor_repair"]["extra_m2_samples"] != 0):
                    raise ValueError("Run record does not match the locked M2 bank and configuration")
                rows.extend(assess_scene(folder, scene, arm, seed, log, detect))
                costs.append(dict(method=arm, sid=scene.sid, seed=seed, render_s=log["scene_time"],
                                  prep_m2_s=log["prep_times"]["m2"], prep_m3_s=log["prep_times"]["m3"],
                                  m2_candidates=log["donor_repair"]["m2_candidates"],
                                  m2_unet_samples=log["prep_compute"]["m2"]["unet_sample_calls"],
                                  repairs=log["donor_repair"]["repair_steps"]))
                files.update([log_path, stem.with_suffix(".png"), *(folder / "outputs" / key for key in log["diagnostics"])])
        print(f"OWLv2 finished {scene.sid}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(bank_rows), pd.DataFrame(costs), files


def transitions(scores, bank):
    placements = []
    for row in scores.itertuples():
        matched = set(json.loads(row.matched_slots))
        if len(matched) != row.n_preserved or not matched <= set(range(row.n_obj)):
            raise ValueError("Invalid scene match indices")
        for slot in range(row.n_obj):
            placements.append(dict(method=row.method, sid=row.sid, seed=row.seed, slot=slot,
                                   stage=row.stage, found=slot in matched))
    keys = ["method", "sid", "slot"]
    stages = pd.DataFrame(placements).pivot(index=[*keys, "seed"], columns="stage", values="found").reset_index()
    primary = bank[bank["rank"] == "primary"][[*keys, "cls", "candidate_index", "raw", "masked"]]
    result = stages.merge(primary, on=keys, how="left", validate="many_to_one")
    if result.isna().any().any():
        raise ValueError("Missing stage-level slot observation")
    return result.rename(columns={"candidate_index": "primary_index", "raw": "m2_raw", "masked": "m2_masked"})


def summarize(scores, bank, costs, paths):
    for stage in STAGES:
        study.check_panel(scores[scores.stage == stage], [p.name for p in paths], (CONTROL, FRAMED))
    final = scores[scores.stage == "final"]
    means = study.scene_means(final).to_dict("index")
    per_arm = {}
    for arm in (CONTROL, FRAMED):
        data = costs[costs.method == arm]
        prep = data.groupby("sid")[["prep_m2_s", "prep_m3_s"]].mean().sum()
        per_arm[arm] = dict(render_s=float(data.render_s.sum()), prep_s_per_scene_summed=prep.to_dict(),
                            m2_candidates_per_scene_summed=int(data.groupby("sid").m2_candidates.first().sum()),
                            m2_unet_samples_per_scene_summed=int(data.groupby("sid").m2_unet_samples.first().sum()),
                            m5_repair_steps=int(data.repairs.sum()))
    for key in ("m2_candidates_per_scene_summed", "m2_unet_samples_per_scene_summed"):
        if per_arm[CONTROL][key] != per_arm[FRAMED][key]:
            raise ValueError("The two M2 arms consumed different sampling budgets")
    base, candidate = means[CONTROL]["opr"], means[FRAMED]["opr"]
    _, lo, hi = study.m4_study.boot(final[final.method == FRAMED].groupby("sid").opr.mean().to_numpy())
    effect = study.paired_slot_effect(final, CONTROL, FRAMED)
    return dict(scope="H3 development", scenes=len(paths), final_images=len(final), means=means,
                paired_final=effect, framed_opr_ci95=[lo, hi], cost=per_arm, m2_crop_observations=len(bank),
                dev_gate_met=study.above_opr(candidate, .80) and study.above_opr(candidate, base))


def run(drive):
    import torch
    from ocsd.vision import Vision

    plan, paths, configs = plan_study()
    contract = digest(plan)
    folder = Path(drive) / "m2_framing_h3_v1" / contract[:16]
    archive = folder / ZIP_NAME
    completed = folder / "completed.json"
    if completed.exists() and archive.exists():
        receipt = read_json(completed)
        if receipt["contract"] == contract and receipt["archive_sha256"] == file_hash(archive):
            return archive
    if not torch.cuda.is_available():
        raise RuntimeError("Chọn runtime GPU trên Colab.")
    MODEL_REVISIONS.clear()
    MODEL_REVISIONS.update(plan["models"])
    protocol = folder / "protocol.json"
    if protocol.exists() and digest(read_json(protocol)) != contract:
        raise ValueError("Protocol differs from previously locked H3 study")
    atomic_json(protocol, plan)
    render(folder, paths, configs)
    vis = Vision("cuda", cache_dir=os.environ.get("HF_HOME"))
    try:
        scores, bank, costs, files = measure(folder, paths, configs, vis.owlv2)
    finally:
        vis.unload()
    report = summarize(scores, bank, costs, paths)
    report["contract"] = contract
    for name, frame in (("stage_scores", scores), ("m2_slots", bank), ("costs", costs),
                        ("slot_transitions", transitions(scores, bank))):
        csv_path = folder / (name + ".csv")
        frame.to_csv(csv_path, index=False)
        files.add(csv_path)
    atomic_json(folder / "report.json", report)
    files.update([protocol, folder / "report.json", *(folder / "m2_reviews").rglob("*.jpg"), *(folder / "m2_reviews").rglob("scores.json")])
    manifest = folder / "evidence_sha256.json"
    atomic_json(manifest, {str(p.relative_to(folder)): file_hash(p) for p in sorted(files)})
    with NamedTemporaryFile(dir=folder, suffix=".zip", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=2) as output:
            for p in sorted(files | {manifest}):
                output.write(p, p.relative_to(folder))
        os.replace(tmp, archive)
    finally:
        tmp.unlink(missing_ok=True)
    atomic_json(completed, dict(contract=contract, archive_sha256=file_hash(archive)))
    print(f"H3 OPR control {report['means'][CONTROL]['opr']:.2%}, framed {report['means'][FRAMED]['opr']:.2%}", flush=True)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    result = run(args.drive_root)
    print(str(result), flush=True)
    if args.receipt:
        args.receipt.write_text(str(result))
