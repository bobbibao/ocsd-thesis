"""Frozen two-donor M5 verification on H2, then the original 18-scene benchmark."""
import argparse
import gc
import json
import math
import os
from pathlib import Path

import pandas as pd

from ocsd import dense_study as study
from ocsd.provenance import MODEL_REVISIONS, atomic_json, digest, file_hash, runtime_versions, source_identity
from tools import donor_replay

ARMS = donor_replay.DONORS
STATS = ["method", "sid", "seed", "n_obj", "n_preserved", "matched_slots", *study.METRICS]


def render(folder, paths, configs):
    import torch
    from ocsd.data import load_scene
    from ocsd.engine import Engine
    from ocsd.runner import Runner
    from ocsd.vision import Vision

    if not torch.cuda.is_available():
        raise RuntimeError("Chọn runtime GPU trên Colab.")
    cache = os.environ.get("HF_HOME")
    vis = Vision("cuda", cache_dir=cache)
    eng = Engine.from_pretrained("sd15", "cuda", True, load_adapter=False, cache_dir=cache)
    runner = Runner(eng, vis, str(folder / "outputs"), variants=configs, baselines={})
    runner.run([str(p) for p in paths], list(ARMS), study.SEEDS, "quickdraw")
    for path in paths:
        scene = load_scene(str(path))
        if not all(runner.valid_image("quickdraw", arm, scene, seed) for arm in ARMS for seed in study.SEEDS):
            raise RuntimeError(f"Incomplete rendering for {scene.sid}. Resume this stage.")
    del runner, eng
    vis.unload()
    gc.collect()
    torch.cuda.empty_cache()


def score(folder, paths, configs):
    from ocsd.metrics import evaluate_images
    from ocsd.vision import Vision

    vis = Vision("cuda", cache_dir=os.environ.get("HF_HOME"))
    try:
        return evaluate_images(str(folder / "outputs"), "", "quickdraw", list(configs), study.SEEDS,
                               vis, str(folder / "scores"), detector="owlv2", det_thr=.3, iou_thr=.1,
                               include_real=False, scene_dirs=[str(p) for p in paths])
    finally:
        vis.unload()


def select_from_outputs(folder, paths):
    """Select from M5 logs only, validating the files that OWLv2 will score."""
    plan = json.loads((folder.parent / "protocol.json").read_text())
    choices = []
    for path in sorted(paths):
        sid = path.name
        n = json.loads((path / "scene.json").read_text())["n_obj"]
        for seed in study.SEEDS:
            records = []
            for arm in ARMS:
                stem = folder / "outputs/quickdraw" / arm / f"{sid}_s{seed}"
                log = json.loads(stem.with_suffix(".json").read_text())
                if ((log["method"], log["sid"], log["seed"], log["n_obj"]) != (arm, sid, seed, n)
                        or digest(log["cfg"]) != digest(plan["arms"][arm])
                        or file_hash(stem.with_suffix(".png")) != log["sha256"]
                        or not math.isfinite(log["scene_time"]) or log["scene_time"] < 0):
                    raise ValueError(f"Render identity differs from the protocol for {arm}/{sid}/{seed}")
                records.append(log)
            arm, scores = donor_replay.select_donor(*records)
            choices.append(dict(sid=sid, seed=seed, n_obj=n, selected=arm, internal_scores=scores,
                                image_sha256=records[ARMS.index(arm)]["sha256"],
                                two_render_seconds=sum(log["scene_time"] for log in records)))
    return choices


def freeze(path, value):
    if path.exists():
        if digest(json.loads(path.read_text())) != digest(value):
            raise ValueError(f"Stored {path.name} differs from this run")
    else:
        atomic_json(path, value)


def summarize(frame, paths, choices):
    frame = frame[STATS].copy()
    study.check_panel(frame, [p.name for p in paths], ARMS)
    indexed = frame.set_index(["sid", "seed", "method"], drop=False)
    rows = []
    for choice in choices:
        key = choice["sid"], choice["seed"]
        n = choice["n_obj"]
        for arm in ARMS:
            row = indexed.loc[(*key, arm)]
            slots = json.loads(row["matched_slots"])
            if (row.n_obj != n or not isinstance(slots, list) or len(slots) != len(set(slots))
                    or any(type(i) is not int or i < 0 or i >= n for i in slots)
                    or len(slots) != row.n_preserved or not math.isclose(len(slots)/n, row.opr)):
                raise ValueError(f"OWLv2 slot matches disagree with OPR for {arm}/{key}")
        rows.append(indexed.loc[(*key, choice["selected"])].to_dict())
    selected = pd.DataFrame(rows).assign(method=study.FINAL)
    study.check_panel(selected, [p.name for p in paths], [study.FINAL])
    means = study.scene_means(selected).loc[study.FINAL].to_dict()
    _, lo, hi = study.m4_study.boot(selected.groupby("sid").opr.mean().to_numpy())
    per_arm = study.scene_means(frame).to_dict("index")
    differences = {}
    for arm in ARMS:
        by_scene = frame[frame.method == arm].groupby("sid").opr.mean()
        delta, low, high = study.m4_study.boot((selected.groupby("sid").opr.mean() - by_scene).to_numpy())
        differences[arm] = dict(delta=delta, ci95=[low, high])
    result = dict(means=means, arm_means=per_arm, paired_vs_arm=differences,
                  opr_ci95=[lo, hi], target_opr=study.TARGET_OPR,
                  passed=study.above_opr(means["opr"], study.TARGET_OPR),
                  scenes=len(paths), images_selected=len(selected), renders=len(frame),
                  raw_matched=int(selected.n_preserved.sum()), raw_requested=int(selected.n_obj.sum()),
                  selected_counts=pd.Series([c["selected"] for c in choices]).value_counts().to_dict(),
                  total_render_seconds_excluding_shared_preparation=sum(c["two_render_seconds"] for c in choices))
    return result, selected


def run(drive, stage="h2"):
    if stage not in ("h2", "paper"):
        raise ValueError("Stage must be h2 or paper")
    p, historical = study.references()
    all_cfg = study.configurations(p, fixed=True)
    configs = {arm: all_cfg[arm] for arm in ARMS}
    h2 = study.pilot_scenes(2)
    if set(s.name for s in h2) & (set(donor_replay.H3_SCENES) | set(p["scenes"])):
        raise ValueError("H2 overlaps development or paper scenes")
    revisions = json.loads((study.ROOT / "docs/paper3_20261105/run_manifest.json").read_text())["model_revisions"]
    MODEL_REVISIONS.update(revisions)
    plan = dict(selector="last accepted M5 verify_score; primary on exact tie",
                arms={a: c.to_dict() for a, c in configs.items()}, h2=[s.name for s in h2], paper=p["scenes"],
                seeds=list(study.SEEDS), target_opr=study.TARGET_OPR, evaluator="owlv2", det_thr=.3, iou_thr=.1,
                h2_manifest_sha256=file_hash(study.ROOT / "assets/heldout_v2/manifest.json"),
                reference=p, code=source_identity(), models=revisions, libraries=runtime_versions(),
                selector_sha256=file_hash(donor_replay.__file__), study_sha256=file_hash(__file__))
    contract = digest(plan)
    root = Path(drive) / "donor_verify_sd15_v1" / contract[:16]
    freeze(root / "protocol.json", plan)
    print(f"Run directory: {root}", flush=True)
    stages = [("h2", h2)]
    if stage == "paper" and not (root / "h2/report.json").is_file():
        raise FileNotFoundError("Hoàn tất H2 trước khi chọn paper.")
    if stage == "paper":
        stages.append(("paper", None))
    for name, paths in stages:
        if paths is None:
            paths = study.paper_scenes(drive, p)
        folder = root / name
        choice_file = folder / "choices.json"
        report_path = folder / "report.json"
        panel_path = folder / "arm_scores.csv"
        if report_path.exists() and not choice_file.is_file():
            raise ValueError("Missing pre-evaluation selection lock")
        if not choice_file.exists():
            render(folder, paths, configs)
        choices = select_from_outputs(folder, paths)
        freeze(choice_file, choices)
        if report_path.exists():
            prior = json.loads(report_path.read_text())
            if prior["arm_scores_sha256"] != file_hash(panel_path):
                raise ValueError("Cached per-image scores have changed")
        else:
            measured = score(folder, paths, configs)
            study.check_panel(measured, [s.name for s in paths], ARMS)
            measured[STATS].to_csv(panel_path, index=False)
        frame = pd.read_csv(panel_path, float_precision="round_trip")
        result, selected = summarize(frame, paths, choices)
        if name == "paper":
            result["paper_comparison"] = study.compare(selected, historical, p)
            result["h2_sha256"] = file_hash(root / "h2/report.json")
        result.update(stage=name, contract=contract, choices_sha256=file_hash(choice_file),
                      arm_scores_sha256=file_hash(panel_path))
        freeze(report_path, result)
        print(f"{name}: OPR = {result['means']['opr']:.4%}, 95% CI {result['opr_ci95']}.", flush=True)
        if name == "h2" and not result["passed"]:
            print("H2 chưa vượt 80%. Dừng trước benchmark 18 cảnh.", flush=True)
            break
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("h2", "paper"), default="h2")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    report = run(args.drive_root, args.stage)
    if args.receipt:
        args.receipt.write_text(str(report))
