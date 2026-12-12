"""Run the frozen OCSD v18 pipeline on all 72 paper-benchmark scenes (seeds 0/1) and score it next to every arm of
m4_study_v1 with the same evaluator: OWLv2 OPR / mIoU / RA / count (ocsd.metrics), SAM sketch chamfer, CLIP and
PickScore (ocsd.xl_study.evaluate). The earlier arms are not regenerated: their images are copied from
KLTN_OCSD/m4_study_v1/paper/outputs and their scores are reused only when the image file is byte-identical.

Protocol (written before the run): docs/V18_FULL72_PROTOCOL.md. Every stage resumes from Drive.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocsd import m4_study, xl_study  # noqa: E402
from ocsd.provenance import atomic_json, digest, file_hash  # noqa: E402

STUDY = "v18_full72"
ARM = "ocsd_v18"                 # the pipeline's output: the better of its two internal proposals (seed, seed + 2)
SINGLE = "ocsd_v18_single"       # the first proposal only (one background), for an equal-compute view
THESIS = "ocsd_final"            # the OCSD reported in the thesis (harmonised M4, m4_study_v1)
SPLIT = "quickdraw"
PRIMARY = [("P1", "opr", 1), ("P2", "miou", 1), ("P3", "ra", 1), ("P4", "pickscore", 1)]
SECONDARY_VS = ["gligen", "collage", "controlnet", "t2i_adapter", "zhang2025", "ocsd_v2", "ocsd", SINGLE]
SECONDARY_METRICS = [("opr", 1), ("miou", 1), ("ra", 1), ("count_acc", 1), ("sketch_chamfer", -1),
                     ("pickscore", 1), ("clip", 1)]


def spec(name: str = STUDY) -> dict:
    """The study as an xl_study spec: the two v18 arms + every arm of the m4 paper benchmark, imported."""
    p = m4_study.load_protocol()
    base = m4_study.paper_spec(p, extras=True)
    src = f"{base['drive_root']}/outputs/{SPLIT}"
    imported = {a: f"{src}/{a}" for a in xl_study.all_arms(base)}
    return dict(name=name, title="OCSD v18 (dense-scene pipeline) on the full 72-scene paper benchmark",
                drive_root=name, scene_assets=base["scene_assets"], scene_import=base["scene_import"],
                scenes=list(base["scenes"]), seeds=list(base["seeds"]), arms=[ARM, SINGLE], sd15_arms=[],
                imported_arms=imported, reuse_scores_from=f"{base['drive_root']}/results",
                review_salt="ocsd-v18-full72", review=base["review"], m4_paper_root=base["drive_root"])


# ---------------------------------------------------------------------------------------------- generation
def place_images(dirs, sp, render_folder: Path, policy_lock: str) -> int:
    """Copy the sealed v18 PNGs into the arm folders the evaluator reads. Returns how many are missing."""
    from tools import v18_holdout as vh
    missing = 0
    for sid in sp["scenes"]:
        for seed in sp["seeds"]:
            for arm, kind in ((ARM, vh.CANDIDATE), (SINGLE, vh.REFERENCE)):
                src = vh.image_path(render_folder, sid, seed, kind)
                dst = dirs.png(arm, sid, seed)
                if not src.exists():
                    missing += 1
                    continue
                h = file_hash(src)
                if not dst.exists() or file_hash(dst) != h:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                atomic_json(dst.with_suffix(".json"), dict(sha256=h, policy_lock=policy_lock, source=str(src)))
    return missing


def render(drive_root: Path, sp: dict, log=print) -> dict:
    """The v18 renderer of tools/v18_holdout.py, unchanged, on the 72 scenes (resumes from its Drive cache)."""
    from tools import grounded_natural as gn, v18_holdout as vh
    plan, cfg, *_ = vh.load_plan()          # checks the frozen H8 files and the passed development gate
    dirs = xl_study.Dirs(drive_root, sp)
    folder = dirs.root / "render"
    folder.mkdir(parents=True, exist_ok=True)
    paths = [Path(d) for d in xl_study.scene_dirs(sp)]
    t0 = time.time()
    receipts = vh.render_stage(folder, dirs.root / "shared_library_v18", paths, cfg)
    log(f"[v18-72] rendered {len(receipts)} scenes in {(time.time() - t0) / 60:.0f} min")
    left = place_images(dirs, sp, folder, gn.POLICY_LOCK)
    if left:
        raise RuntimeError(f"{left} v18 images missing after rendering; Run all again to resume")
    swaps = sum(len(r["rows"][str(s)]["internal"][r["rows"][str(s)]["selected"]].get("swaps") or [])
                for r in receipts for s in sp["seeds"])
    selected = [r["rows"][str(s)]["selected"] for r in receipts for s in sp["seeds"]]
    return dict(policy=plan["policy"], policy_lock=gn.POLICY_LOCK, runner_sha256=file_hash(Path(vh.__file__)),
                scenes=len(receipts), primary_selected=selected.count("primary"),
                auxiliary_selected=selected.count("auxiliary"), m5_swaps=swaps,
                decisions_sha256=file_hash(folder / "candidate_decisions.json"))


# ---------------------------------------------------------------------------------------------- report
def tests(df) -> list:
    out = []
    prim = [r for r in (m4_study.paired(df, ARM, THESIS, k, b) for _, k, b in PRIMARY) if r is not None]
    for (tid, _, _), r, q in zip(PRIMARY, prim, m4_study.holm([r["p_sign"] for r in prim]) if prim else []):
        r.update(id=tid, family="primary", p_holm=q)
        out.append(r)
    sec = []
    for b in SECONDARY_VS:
        if (df.method == b).any():
            for k, better in SECONDARY_METRICS:
                if k in df:
                    r = m4_study.paired(df, ARM, b, k, better)
                    if r is not None:
                        r.update(family="secondary")
                        sec.append(r)
    for r, q in zip(sec, m4_study.holm([r["p_sign"] for r in sec]) if sec else []):
        r["p_holm"] = q
    return out + sec


def sig(r, alpha=0.05):
    return r is not None and r["p_holm"] < alpha


def verdict(tt) -> list:
    prim = {t["id"]: t for t in tt if t["family"] == "primary"}
    if len(prim) < 4:
        return ["Primary tests incomplete (PickScore or an arm is missing): no verdict."]
    better = [k for k in ("P1", "P2", "P3") if sig(prim[k]) and prim[k]["favours"] == ARM]
    worse = [k for k in ("P1", "P2", "P3", "P4") if sig(prim[k]) and prim[k]["favours"] == THESIS]
    lines = [f"- Structure better than the thesis OCSD (significant after Holm): {', '.join(better) or 'none'}.",
             f"- Significantly worse than the thesis OCSD: {', '.join(worse) or 'none'}."]
    if "P1" in better and "P4" not in worse:
        lines.append("- Automatic rule R-replace: MET on the automatic metrics (OPR better, PickScore not worse). "
                     "The blind naturalness rating still decides (protocol section 4).")
    else:
        lines.append("- Automatic rule R-replace: NOT met. v18 can only be reported as a separate dense-scene "
                     "variant, not as the thesis OCSD.")
    for b in ("gligen", "collage"):
        rows = [t for t in tt if t["family"] == "secondary" and t["b"] == b and t["metric"] in ("opr", "miou", "ra")]
        won = [t["metric"] for t in rows if sig(t) and t["favours"] == ARM]
        lost = [t["metric"] for t in rows if sig(t) and t["favours"] == b]
        lines.append(f"- vs {b}: significantly better on {', '.join(won) or 'nothing'}; "
                     f"significantly worse on {', '.join(lost) or 'nothing'} (structure, Holm over the secondary family).")
    return lines


def report(drive_root: Path, sp: dict, run_info: dict, log=print) -> dict:
    import pandas as pd
    dirs = xl_study.Dirs(drive_root, sp)
    df = xl_study.load_table(dirs, sp)
    arms = [a for a in xl_study.all_arms(sp) if (df.method == a).any()]
    expected = len(sp["scenes"]) * len(sp["seeds"])
    metrics = [m for m in ("opr", "miou", "ra", "count_acc", "sketch_chamfer", "clip", "pickscore") if m in df]
    rows = []
    for a in arms:
        d = df[df.method == a]
        r = dict(method=a, images=len(d))
        for k in metrics:
            r[k], r[k + "_lo"], r[k + "_hi"] = m4_study.boot(d.groupby("sid")[k].mean().to_numpy(dtype=float))
        rows.append(r)
    tt = tests(df)
    by_bin = df.groupby(["method", "count_bin"])[[k for k in ("opr", "miou", "ra", "count_acc", "pickscore")
                                                   if k in df]].mean().reset_index()
    tables = dirs.results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tables / "summary.csv", index=False)
    by_bin.to_csv(tables / "by_count_bin.csv", index=False)
    pd.DataFrame(tt).to_csv(tables / "tests.csv", index=False)
    df.to_csv(tables / "per_image.csv", index=False)
    key = xl_study.make_review(dirs, sp)
    lines = [f"# {sp['title']}", "",
             "Protocol: docs/V18_FULL72_PROTOCOL.md. 72 scenes x seeds 0/1; per-scene values averaged over seeds; "
             "means with 95% bootstrap CIs over scenes. Same OWLv2 evaluator as m4_study_v1 (thr 0.30, IoU 0.10). "
             "sketch_chamfer: lower is better.", "",
             f"v18 policy lock {run_info.get('policy_lock', '?')[:12]}; proposals kept: "
             f"{run_info.get('primary_selected')} primary / {run_info.get('auxiliary_selected')} auxiliary.", "",
             "| arm | images | " + " | ".join(metrics) + " |", "|---|---|" + "---|" * len(metrics)]
    for r in rows:
        lines.append(f"| {r['method']} | {r['images']}/{expected} | " + " | ".join(
            f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]" for k in metrics) + " |")
    lines += ["", "## By object count", "", by_bin.round(3).to_markdown(index=False), "", "## Paired tests", "",
              "| family | id | a | b | metric | mean a | mean b | diff [95% CI] | W/L/T | p sign | p Holm |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in tt:
        lines.append(f"| {r['family']} | {r.get('id', '')} | {r['a']} | {r['b']} | {r['metric']} | {r['mean_a']:.3f} | "
                     f"{r['mean_b']:.3f} | {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                     f"{r['wins']}/{r['losses']}/{r['ties']} | {r['p_sign']:.4f} | {r['p_holm']:.4f} |")
    lines += ["", "## Verdict (automatic metrics only)", ""] + verdict(tt)
    (dirs.results / "summary.md").write_text("\n".join(lines) + "\n")
    atomic_json(dirs.results / "summary.json", m4_study._jsonable(dict(
        study=STUDY, run=run_info, summary=rows, tests=tt, by_count_bin=by_bin.to_dict("records"))))
    bundle = dirs.results / f"ocsd_{STUDY}_results.zip"
    with ZipFile(bundle.with_suffix(".partial"), "w", ZIP_DEFLATED) as z:
        for path in sorted(dirs.results.rglob("*")):
            if path.is_file() and path.suffix in (".csv", ".json", ".md", ".txt", ".log") and "review" not in path.parts \
                    and path.name != "review_key.json":
                z.write(path, path.relative_to(dirs.results).as_posix())
        for path in sorted((dirs.results / "review").glob("*.jpg")):
            z.write(path, "review/" + path.name, compress_type=ZIP_STORED)
        z.write(dirs.results / "review_key.json", "review_key.json.DO_NOT_OPEN_BEFORE_RATING")
        for arm in (ARM, SINGLE):
            for path in sorted((dirs.outputs / SPLIT / arm).glob("*.png")):
                z.write(path, f"images/{arm}/{path.name}", compress_type=ZIP_STORED)
        dec = dirs.root / "render" / "candidate_decisions.json"
        if dec.exists():
            z.write(dec, "render/candidate_decisions.json")
    bundle.with_suffix(".partial").replace(bundle)
    log(f"[v18-72] {dirs.results / 'summary.md'}\n[v18-72] results ZIP {bundle}")
    return dict(summary=str(dirs.results / "summary.md"), archive=str(bundle), sheets=len(key))


# ---------------------------------------------------------------------------------------------- main
def main(drive_root, log=print) -> dict:
    from ocsd.runlog import _Tee
    drive_root = Path(drive_root)
    sp = spec()
    dirs = xl_study.Dirs(drive_root, sp)
    (dirs.root / "logs").mkdir(parents=True, exist_ok=True)
    log_file = (dirs.root / "logs" / "run.log").open("a")
    old = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(old[0], log_file), _Tee(old[1], log_file)
    try:
        print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {STUDY} =====", flush=True)
        try:
            head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            head = None
        frozen = dict(study=STUDY, code=head, spec_sha256=digest(sp),
                      protocol_sha256=file_hash(ROOT / "docs" / "V18_FULL72_PROTOCOL.md"))
        lock = dirs.root / "protocol.json"
        if lock.exists():
            first = json.loads(lock.read_text())
            if first["spec_sha256"] != frozen["spec_sha256"] or first["protocol_sha256"] != frozen["protocol_sha256"]:
                raise ValueError("The study spec or protocol changed since the first run of this study")
        else:
            atomic_json(lock, frozen)
        ident = m4_study.import_paper_scenes(drive_root, sp, log=print)
        missing = xl_study.import_legacy(drive_root, sp, log=print)
        if missing:
            print(f"[v18-72] WARNING: {len(missing)} earlier images not on Drive: {missing[:5]}", flush=True)
        m4_study.reuse_scores(drive_root, sp, sp["reuse_scores_from"], log=print)
        info = render(drive_root, sp, log=print)
        info.update(scene_identity=ident, earlier_images_missing=len(missing), code=head)
        atomic_json(dirs.results / "run.json", info)
        import torch
        from ocsd.vision import Vision
        vis = Vision("cuda" if torch.cuda.is_available() else "cpu", cache_dir=os.environ.get("HF_HOME"))
        models = m4_study.Models(vis=vis)
        models.eng = object()            # no SD engine is needed for scoring
        picker = m4_study._picker(models)
        xl_study.evaluate(drive_root, sp, vis=vis, picker=picker)
        vis.unload()
        del picker
        gc.collect()
        return report(drive_root, sp, info, log=print)
    except Exception:
        (dirs.root / "logs" / "LATEST_ERROR.txt").write_text(traceback.format_exc())
        raise
    finally:
        sys.stdout, sys.stderr = old
        log_file.close()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--drive-root", required=True, type=Path)
    print(json.dumps(main(a.parse_args().drive_root), indent=1))
