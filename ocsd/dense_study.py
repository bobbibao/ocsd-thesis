"""Dense-scene SD 1.5 experiment. Run with python -m ocsd.dense_study --help."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import m4_study
from .config import OCSDConfig
from .provenance import MODEL_REVISIONS, atomic_json, digest, file_hash, source_identity

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/dense_sd15_v1"
REF = "ocsd_final"
FINAL = "ocsd_dense"
CANDIDATES = ("ocsd_dense_s20", "ocsd_dense_s10")
PRIMARY = "ocsd_primary_donor"
ALTERNATE = "ocsd_alternate_donor"
SEEDS = (0, 1)
METRICS = ["opr", "miou", "ra", "count_acc"]
TARGET_OPR = 0.80
TIE_TOLERANCE = 1e-12


def check_panel(frame, scenes, arms):
    """Require every paired observation once before selecting or reporting."""
    expected = {(a, s, k) for a in arms for s in scenes for k in SEEDS}
    keys = list(frame[["method", "sid", "seed"]].itertuples(index=False, name=None))
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Incomplete or duplicate scene/seed/method rows")
    values = frame[METRICS].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Missing or invalid structural metric in the dense panel")


def references():
    p = json.loads((ASSETS / "provenance.json").read_text())
    path = ASSETS / "reference.csv"
    if file_hash(path) != p["reference_csv_sha256"] or digest(p["config"]) != p["config_sha256"]:
        raise ValueError("Archived M4 reference differs from its provenance")
    ref = pd.read_csv(path)
    check_panel(ref, p["scenes"], p["method_labels"])
    return p, ref


def configurations(p, fixed=False):
    from .config import ExperimentConfig
    from .stages import tier_variants
    base = OCSDConfig(**p["config"])
    centre = tier_variants(ExperimentConfig(tier="heldout_final"))[0][FINAL]
    if digest(centre.replace(dense_canvas_strength=None).to_dict()) != digest(base.to_dict()):
        raise ValueError("The dense arm must inherit the exact M4 configuration on the slide")
    if fixed:
        return {REF: base, PRIMARY: centre.replace(m5_repair_donor="primary"),
                ALTERNATE: centre.replace(m5_repair_donor="alternate")}
    return {REF: base, CANDIDATES[0]: centre, CANDIDATES[1]: centre.replace(dense_canvas_strength=0.1)}


def pilot_scenes(version):
    # H3 selects the strength. H2 checks the frozen candidate on different drawings.
    folder = ROOT / f"assets/heldout_v{version}"
    manifest = json.loads((folder / "manifest.json").read_text())
    files = {path: sha for path, sha in manifest.items() if f"/h{version}_qd_8p_" in path}
    scenes = sorted({(folder / path).parent for path in files})
    if len(scenes) != 6 or any(file_hash(folder / path) != sha for path, sha in files.items()):
        raise ValueError(f"The six H{version} pilot scenes differ from their manifest")
    return scenes


def paper_scenes(drive, p):
    from .xl_study import import_scenes
    if file_hash(ROOT / p["expected_scene_manifest"]) != p["expected_scene_manifest_sha256"]:
        raise ValueError("The paper scene list differs from the archived benchmark")
    spec = json.loads((ROOT / "assets/xl_paper_v1/protocol.json").read_text())
    identity = import_scenes(spec, drive)
    if identity["dataset_id"] != p["paper_dataset_id"]:
        raise ValueError("The benchmark differs from the one used for the archived comparisons")
    return [ROOT / spec["scene_assets"] / "quickdraw" / sid for sid in p["scenes"]]


def scene_means(frame):
    return frame.groupby(["method", "sid"])[METRICS].mean().groupby("method").mean()


def select(frame, scenes):
    check_panel(frame, scenes, [REF, *CANDIDATES])
    means = scene_means(frame)
    # Ties at the precision of arithmetic are settled by mIoU, then by the first strength.
    return max(CANDIDATES, key=lambda a: (round(means.loc[a, "opr"], 12), round(means.loc[a, "miou"], 12)))


def above_opr(opr, threshold):
    return opr - threshold > TIE_TOLERANCE


def paired_slot_effect(frame, reference, candidate):
    """Scene-balanced change in matched OWLv2 slots with the evaluator held fixed."""
    pair = frame[frame.method.isin([reference, candidate])].set_index(["sid", "seed", "method"])
    pairs = []
    for (sid, seed), group in pair.groupby(level=["sid", "seed"]):
        old, new = (group.loc[(sid, seed, name)] for name in (reference, candidate))
        n = int(old.n_obj)
        if n <= 0 or n != new.n_obj:
            raise ValueError("The matched arms must contain the same input slots")
        before, after = (set(json.loads(row.matched_slots)) for row in (old, new))
        if not (before | after) <= set(range(n)) or not np.allclose(
                [len(before) / n, len(after) / n], [old.opr, new.opr], atol=1e-12, rtol=0):
            raise ValueError("Per-slot detector matches and scored OPR disagree")
        pairs.append(dict(sid=sid, baseline=len(before) / n, gained=len(after - before) / n,
                          lost=len(before - after) / n))
    scenes = pd.DataFrame(pairs).groupby("sid").mean()
    baseline, gained, lost = (float(scenes[k].mean()) for k in ("baseline", "gained", "lost"))
    delta, lo, hi = m4_study.boot(scenes.gained - scenes.lost)
    return dict(reference=reference, candidate=candidate, baseline_opr=baseline,
                gained_opr_mass=gained, lost_opr_mass=lost, delta=delta, scene_bootstrap_ci95=[lo, hi],
                recovered_fraction_of_missed=gained / (1 - baseline) if baseline < 1 else None,
                lost_fraction_of_matched=lost / baseline if baseline > 0 else None)


def development_gate(means, chosen, scenes):
    """Apply the two strict thresholds to the complete paired development panel."""
    opr = float(means[chosen]["opr"])
    baseline = float(means[REF]["opr"])
    reasons = []
    if not above_opr(opr, TARGET_OPR):
        reasons.append("OPR phát triển chưa vượt 80%")
    if not above_opr(opr, baseline):
        reasons.append("OPR phát triển chưa vượt OCSD đối chứng trên cùng cảnh và seed")
    return dict(passed=not reasons, reasons=reasons, target_opr=TARGET_OPR, candidate_opr=opr,
                reference_opr=baseline, scenes=len(scenes), seeds=list(SEEDS),
                images_per_arm=len(scenes) * len(SEEDS))


def compare(frame, refs, p):
    check_panel(frame, p["scenes"], [FINAL])
    expected_counts = refs[refs.method == REF].set_index(["sid", "seed"]).n_obj
    actual_counts = frame.set_index(["sid", "seed"]).n_obj
    if not actual_counts.sort_index().equals(expected_counts.sort_index()):
        raise ValueError("Input object counts differ from the archived comparison")
    all_rows = pd.concat([frame, refs], ignore_index=True)
    per_scene = all_rows.groupby(["sid", "method"]).opr.mean().unstack()
    comparisons = {}
    for arm in p["method_labels"]:
        differences = (per_scene[FINAL] - per_scene[arm]).to_numpy(copy=True)
        # Numerically equal rational OPRs can differ at machine precision after CSV round-trip.
        differences[np.isclose(differences, 0, atol=1e-12, rtol=0)] = 0
        diff, lo, hi = m4_study.boot(differences)
        wins, losses, ties, prob = m4_study.sign_test(differences)
        comparisons[arm] = dict(delta=diff, ci95=[lo, hi], wins=wins, losses=losses, ties=ties, p_sign=prob)
    adjusted = m4_study.holm([r["p_sign"] for r in comparisons.values()])
    for r, adj in zip(comparisons.values(), adjusted):
        r["p_holm"] = float(adj)
    means = scene_means(all_rows).to_dict("index")
    first = all(r["delta"] > TIE_TOLERANCE for r in comparisons.values())
    exceeds = above_opr(means[FINAL]["opr"], TARGET_OPR)
    _, lo, hi = m4_study.boot(per_scene[FINAL].to_numpy())
    return dict(scenes=len(per_scene), seeds=list(SEEDS), means=means, comparisons=comparisons,
                candidate_opr_scene_bootstrap_ci95=[lo, hi],
                first_by_mean=first, target_opr=TARGET_OPR, exceeds_target=exceeds, achieved=first and exceeds)


def generate_and_score(folder, paths, configs):
    import torch
    from .data import load_scene
    from .engine import Engine
    from .metrics import evaluate_images
    from .runner import Runner
    from .vision import Vision

    if not torch.cuda.is_available():
        raise RuntimeError("The pretrained study uses a CUDA runtime, as in the original SD 1.5 experiment")
    cache = os.environ.get("HF_HOME")
    vis = Vision("cuda", cache_dir=cache)
    eng = Engine.from_pretrained("sd15", "cuda", True, load_adapter=False, cache_dir=cache)
    outputs = str(folder / "outputs")
    runner = Runner(eng, vis, outputs, variants=configs, baselines={})
    paths = list(map(str, paths))
    arms = list(configs)
    runner.run(paths, arms, SEEDS, "quickdraw")
    # A partial generation can return normally in Runner. Stale PNGs cannot count as finished.
    for path in paths:
        scene = load_scene(path)
        if not all(runner.valid_image("quickdraw", arm, scene, seed) for arm in arms for seed in SEEDS):
            raise RuntimeError(f"Generation incomplete for {scene.sid}. Resume the same run")
    del runner, eng
    vis.unload()
    gc.collect()
    torch.cuda.empty_cache()
    frame = evaluate_images(outputs, "", "quickdraw", arms, SEEDS, vis, str(folder / "scores"),
                            detector="owlv2", det_thr=0.3, iou_thr=0.1, include_real=False, scene_dirs=paths)
    vis.unload()
    check_panel(frame, [Path(path).name for path in paths], arms)
    return frame


def run(drive, stage, *, fixed=False):
    p, ref = references()
    configs = configurations(p, fixed=fixed)
    dev, confirm = pilot_scenes(3), pilot_scenes(2)
    scene_ids = [s.name for s in dev + confirm] + p["scenes"]
    if len(set(scene_ids)) != len(scene_ids):
        raise ValueError("Selection, confirmation and paper scenes must be disjoint")
    if stage == "check":
        means = scene_means(ref)
        print(means.to_string(), flush=True)
        print(f"Đã kiểm tra {len(dev)} cảnh phát triển, {len(confirm)} cảnh xác nhận và {len(ref)} dòng đối chứng gốc. "
              f"OCSD trên biểu đồ đạt {means.loc[REF, 'opr']:.2%}. "
              f"Mốc 80% cao hơn {100 * (TARGET_OPR - means.loc[REF, 'opr']):.2f} điểm phần trăm. "
              "Bước kiểm tra này chỉ đọc số liệu đã có. OPR của ứng viên cần được đo bằng trọng số thật.")
        return
    from .provenance import runtime_versions
    revisions = json.loads((ROOT / "docs/paper3_20261105/run_manifest.json").read_text())["model_revisions"]
    MODEL_REVISIONS.update(revisions)
    contract = digest(dict(code=source_identity(), configs={a: c.to_dict() for a, c in configs.items()},
                           models=revisions, libraries=runtime_versions(), reference=p, seeds=SEEDS,
                           development=file_hash(ROOT / "assets/heldout_v3/manifest.json"),
                           confirmation=file_hash(ROOT / "assets/heldout_v2/manifest.json")))
    folder = Path(drive) / ("instance_sd15_v1" if fixed else "dense_sd15_v1") / contract[:16]
    if fixed:
        plan = dict(contract=contract, candidate=ALTERNATE, arms={a: c.to_dict() for a, c in configs.items()},
                    development=[s.name for s in dev], confirmation=[s.name for s in confirm], paper=p["scenes"],
                    seeds=list(SEEDS), target_opr=TARGET_OPR, evaluator="owlv2", det_thr=.3, iou_thr=.1,
                    proceed_if="development OPR > 0.80 and > OCSD reference, confirmation OPR > 0.80",
                    donor_hypothesis="alternate minus primary, paired by scene; report even on failure")
        plan_path = folder / "protocol.json"
        if plan_path.exists():
            if digest(json.loads(plan_path.read_text())) != digest(plan):
                raise ValueError("Stored protocol differs from the predefined experiment")
        else:
            atomic_json(plan_path, plan)
    lock_path = folder / "selection.json"
    print(f"Run directory: {folder}", flush=True)
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        if lock["contract"] != contract or lock["chosen"] not in ((ALTERNATE,) if fixed else CANDIDATES):
            raise ValueError("Selection does not match this experiment")
    elif stage == "paper":
        raise FileNotFoundError("Run the dev stage before paper evaluation")
    else:
        frame = generate_and_score(folder / "dev", dev, configs)
        dev_ids = [s.name for s in dev]
        check_panel(frame, dev_ids, configs)
        chosen = ALTERNATE if fixed else select(frame, dev_ids)
        means = scene_means(frame).to_dict("index")
        lock = dict(contract=contract, chosen=chosen, config=configs[chosen].to_dict(),
                    development=means, gate=development_gate(means, chosen, dev))
        if fixed:
            lock["paired_slot_effects"] = {a: paired_slot_effect(frame, a, chosen) for a in (REF, PRIMARY)}
        atomic_json(lock_path, lock)
    if digest(lock["config"]) != digest(configs[lock["chosen"]].to_dict()):
        raise ValueError("Frozen settings differ from the selected candidate")
    gate = development_gate(lock["development"], lock["chosen"], dev)
    if lock.get("gate") != gate:
        raise ValueError("Stored development gate differs from the frozen development scores")
    print(f"Trên {gate['scenes']} cảnh phát triển × {len(SEEDS)} seed, "
          f"OPR của ứng viên là {gate['candidate_opr']:.4%}, OCSD đối chứng {gate['reference_opr']:.4%}. "
          f"Cường độ đã khóa {lock['config']['dense_canvas_strength']}.", flush=True)
    print(pd.DataFrame(lock["development"]).T.to_string())
    if fixed:
        effect = lock["paired_slot_effects"][PRIMARY]
        print(f"Hiệu ứng đổi mẫu M2 trong M5, ghép cặp theo cảnh: {effect['delta']:+.2%}. "
              f"Khoảng bootstrap 95%: {effect['scene_bootstrap_ci95']}.")
    if not gate["passed"]:
        print(f"Dừng trước lượt đánh giá 18 cảnh. {'. '.join(gate['reasons'])}. "
              f"Kết quả đã lưu tại {lock_path}", flush=True)
        return lock_path
    # Reuse the winner for confirmation and paper. No selection takes place on either set.
    winner = {FINAL: configs[lock["chosen"]]}
    confirm_path = folder / "confirmation.json"
    selection_hash = file_hash(lock_path)
    record = json.loads(confirm_path.read_text()) if confirm_path.exists() else None
    if record is not None:
        if record["selection_sha256"] != selection_hash:
            raise ValueError("The independent confirmation belongs to another selection")
        scores = pd.DataFrame(record["scores"])
    else:
        scores = generate_and_score(folder / "confirm", confirm, winner)
    check_panel(scores, [s.name for s in confirm], [FINAL])
    opr = float(scene_means(scores).loc[FINAL, "opr"])
    passed = above_opr(opr, TARGET_OPR)
    if record is not None:
        if (record["opr"], record["passed"]) != (opr, passed):
            raise ValueError("Confirmation decision differs from its per-image scores")
    else:
        cols = ["method", "sid", "seed", *METRICS]
        atomic_json(confirm_path, dict(selection_sha256=selection_hash, chosen=lock["chosen"], opr=opr,
                                      passed=passed, target_opr=TARGET_OPR, scores=scores[cols].to_dict("records")))
    print(f"Xác nhận độc lập trên {len(confirm)} cảnh × {len(SEEDS)} seed: OPR = {opr:.4%}.", flush=True)
    if not passed:
        print(f"Dừng trước benchmark. OPR xác nhận chưa vượt 80%. {confirm_path}")
        return confirm_path
    if stage == "dev":
        print(f"Pilot đạt mục tiêu. Chọn paper để đo OPR trên 18 cảnh của biểu đồ. {confirm_path}")
        return confirm_path
    paths = paper_scenes(drive, p)
    tested = generate_and_score(folder / "paper", paths, winner)
    result = compare(tested, ref, p)
    result.update(chosen=lock["chosen"], contract=contract, reference_sha256=p["reference_csv_sha256"],
                  confirmation_sha256=file_hash(confirm_path))
    atomic_json(folder / "report.json", result)
    print(pd.DataFrame(result["means"]).T.to_string(), flush=True)
    print(pd.DataFrame(result["comparisons"]).T.to_string())
    verdict = "Đạt" if result["achieved"] else "Chưa đạt"
    print(f"OPR trên 18 cảnh của biểu đồ là {result['means'][FINAL]['opr']:.4%}. "
          f"{verdict} mục tiêu vượt 80% và đứng đầu các phương pháp trên biểu đồ.\n{folder / 'report.json'}")
    return folder / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/KLTN_OCSD"))
    parser.add_argument("--stage", choices=("check", "dev", "paper", "all"), default="dev")
    parser.add_argument("--fixed", action="store_true", help="verify the predefined M5 donor experiment")
    args = parser.parse_args()
    run(args.drive_root, args.stage, fixed=args.fixed)
