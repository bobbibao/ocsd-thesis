"""OCSD-G study (one Colab Run all): the thesis OCSD's own scene generation (harmonised M4 from noise, M5(a)(b)(c), M3)
driven by the stronger object branch of v18 (verified, silhouette-fitted M2 cut-outs), with an M5(d) fallback.
Protocol (written before the run): docs/OCSD_G_PROTOCOL.md.

Why: in ocsd_h_v1 (v18 composite + short diffusion pass) PickScore stayed ~0.35 below the thesis OCSD in every scene
with 3+ objects, even where the thesis OCSD itself had all objects, so the pasted background/objects (not missing
objects) cost the PickScore. OCSD-G therefore generates the whole scene again with the thesis OCSD's M4 (the
background comes from noise with the scene prompt), and only the M2 objects and their places come from v18.

Per scene and seed (inputs cached by ocsd_h_v1: the v18 composite, the visible object masks and the placed cut-outs):
  M3      identity tokens + LoRA learned on the placed cut-outs (as ocsd_h).
  M4+M5   ocsd.method.build_scene with the frozen ocsd_final configuration (alpha a), fg = the v18 objects on white.
  M5(d)   Grounding DINO two-view evidence (the pipeline's own detector): if the generated image has fewer robust
          objects than the v18 composite minus a tolerance t, the image falls back to the ocsd_h image (same scene).
Arms: raw ocsd_g_a{02,01} and cascades ocsd_gc_a{02,01}_t{0,1}. Nothing is picked by PickScore or by OWLv2.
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
from tools import h_study  # noqa: E402

STUDY = "ocsd_g_v1"
SPLIT = "quickdraw"
H_STUDY = h_study.STUDY                  # "ocsd_h_v1": cached v18 layers + the fallback images
THESIS = h_study.THESIS                  # "ocsd_final"
V18, HARM = h_study.V18, "ocsd_h"
FINAL, RAW = "ocsd_g", "ocsd_g_raw"
PROTOCOL_DOC = ROOT / "docs" / "OCSD_G_PROTOCOL.md"
ALPHAS = {"a02": 0.2, "a01": 0.1}        # a02 = the thesis value; a01 = objects anchored for 90% of the steps
TOLS = {"t0": 0, "t1": 1}
RAW_ARMS = {f"ocsd_g_{k}": a for k, a in ALPHAS.items()}
CASCADES = {f"ocsd_gc_{k}_{tk}": (f"ocsd_g_{k}", t) for k, a in ALPHAS.items() for tk, t in TOLS.items()}
CANDIDATES = [*CASCADES, *RAW_ARMS]
DEV_FALLBACK = "ocsd_h30"                # the ocsd_h arm frozen in ocsd_h_v1 (strength 0.30)
RULE = dict(opr_gain=0.08, min_complete=0.95,
            text="Per arm: means over the 12 development scenes (seeds averaged). Eligible: at least 95% of the "
                 "images exist, OPR >= OPR(thesis OCSD) + 0.08 and mIoU >= mIoU(thesis OCSD). Chosen: the eligible "
                 "candidate with the highest PickScore (ties: the earlier candidate; cascades are listed first). If "
                 "none is eligible: the complete candidate with the highest PickScore among those with OPR >= "
                 "OPR(thesis OCSD), else the highest OPR, and this is reported.")
PRIMARY = h_study.PRIMARY
SECONDARY_VS = [HARM, V18, "gligen", "collage", "controlnet", "t2i_adapter", "zhang2025", "ocsd_v2", "ocsd", RAW]
SECONDARY_METRICS = h_study.SECONDARY_METRICS


# ---------------------------------------------------------------------------------------------- specs
def dev_spec() -> dict:
    m4 = m4_study.load_protocol()
    hdev = f"{H_STUDY}/dev/outputs/{SPLIT}"
    return dict(name=STUDY + "_dev", title="OCSD-G development (never reported as results)",
                drive_root=f"{STUDY}/dev", scene_assets=f"assets/{m4['name']}/dev", scenes=list(h_study.DEV_SCENES),
                seeds=list(h_study.DEV_SEEDS), arms=[*RAW_ARMS, *CASCADES], sd15_arms=[],
                imported_arms={m4_study.COMBO: f"{m4['drive_root']}/dev/outputs/{SPLIT}/{m4_study.COMBO}",
                               V18: f"{hdev}/{V18}", DEV_FALLBACK: f"{hdev}/{DEV_FALLBACK}"},
                reuse_scores_from=[f"{H_STUDY}/dev/results", f"{m4['drive_root']}/dev/results"],
                review_salt="ocsd-g-v1-dev", review=dict(scenes=[], seeds=[0]),
                layers=f"{H_STUDY}/dev/layers", fallback=f"{hdev}/{DEV_FALLBACK}")


def paper_spec() -> dict:
    base = h_study.paper_spec()
    imported = dict(base["imported_arms"])
    imported[HARM] = f"{H_STUDY}/paper/outputs/{SPLIT}/{HARM}"
    return dict(name=STUDY, title="OCSD-G (thesis OCSD scene generation driven by v18 objects, M5(d) fallback) on the "
                                  "72-scene paper benchmark",
                drive_root=f"{STUDY}/paper", scene_assets=base["scene_assets"], scene_import=base["scene_import"],
                scenes=list(base["scenes"]), seeds=list(base["seeds"]), arms=[FINAL, RAW], sd15_arms=[],
                imported_arms=imported,
                reuse_scores_from=[*base["reuse_scores_from"], f"{H_STUDY}/paper/results"],
                review_salt="ocsd-g-v1", review=base["review"],
                layers=f"{H_STUDY}/paper/layers", fallback=f"{H_STUDY}/paper/outputs/{SPLIT}/{HARM}")


# ---------------------------------------------------------------------------------------------- generation
def object_canvas(composite, placed):
    """The v18 objects on a white page (pixels of the composite inside the visible object masks)."""
    union = np.any(placed, 0)
    canvas = np.full_like(composite, 255)
    canvas[union] = composite[union]
    return canvas, union


def generate_scene(eng, scene, composite, placed, cfg, seed, tokens, log=None):
    """build_scene at cfg.height (512 in the paper setting: no resizing); returns an image the size of composite."""
    import cv2
    from ocsd import method
    from tools import ocsd_harmonize as oh
    H = cfg.height
    comp = oh._resize_img(composite, H)
    placed_h = [oh._resize_mask(np.asarray(m, bool), H) for m in placed]
    canvas, union = object_canvas(comp, placed_h)
    img = method.build_scene(eng, oh.scene_at(scene, H), None, cfg, seed, tokens, fg=(canvas, placed_h, union), log=log)
    if img.shape[:2] != composite.shape[:2]:
        img = cv2.resize(img, (composite.shape[1], composite.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    return img


def _done(dirs, arm, sid, seed):
    return h_study._done(dirs, arm, sid, seed)


def run_arms(drive_root, sp, raw_arms: dict, cascades: dict, cfg, log=print) -> dict:
    """raw_arms: arm -> alpha (generated); cascades: arm -> (raw arm, tolerance) (raw image or the fallback)."""
    import torch
    from PIL import Image
    from ocsd.data import load_scene
    from ocsd.engine import Engine
    from ocsd.vision import Vision
    from tools import ocsd_harmonize as oh
    dirs = xl_study.Dirs(drive_root, sp)
    layer_dir = Path(drive_root) / sp["layers"]
    fb_dir = Path(drive_root) / sp["fallback"]
    all_arms = [*raw_arms, *cascades]
    pairs = [(sid, s) for sid in sp["scenes"] for s in sp["seeds"] if any(not _done(dirs, a, sid, s) for a in all_arms)]
    info = dict(todo=len(pairs))
    if not pairs:
        return info
    missing = [p for p in pairs if not (layer_dir / f"{p[0]}_s{p[1]}.npz").exists()
               or not (fb_dir / f"{p[0]}_s{p[1]}.png").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} inputs of {H_STUDY} are not on Drive, e.g. {missing[:3]}")
    hf = os.environ.get("HF_HOME")
    vis = Vision("cuda" if torch.cuda.is_available() else "cpu", cache_dir=hf)
    eng = Engine.from_pretrained("sd15", "cuda", True, load_adapter=False, cache_dir=hf)
    decisions, t0 = {a: dict(generated=0, fallback=0) for a in cascades}, time.time()
    try:
        scenes = {Path(d).name: d for d in xl_study.scene_dirs(sp)}
        for k, (sid, seed) in enumerate(pairs):
            sc = load_scene(scenes[sid])
            lp = layer_dir / f"{sid}_s{seed}.npz"
            composite, placed, cut, _ = h_study.load_layers(lp)
            fb_png = fb_dir / f"{sid}_s{seed}.png"
            fallback = np.array(Image.open(fb_png).convert("RGB"))
            rob_c, _ = oh.robust_slots(vis.gdino, sc, composite)
            m3, tokens = {}, None
            raws = {}
            for a, alpha in raw_arms.items():
                png = dirs.png(a, sid, seed)
                if _done(dirs, a, sid, seed):
                    raws[a] = (np.array(Image.open(png).convert("RGB")), json.loads(png.with_suffix(".json").read_text()))
                    continue
                if tokens is None:
                    tokens = oh.learn_identity_on_cutouts(eng, sc, cut, cfg, seed, m3)
                glog = {}
                img = generate_scene(eng, sc, composite, placed, cfg.replace(alpha=alpha), seed, tokens, glog)
                rob_g, _ = oh.robust_slots(vis.gdino, sc, img)
                png.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(png)
                meta = m4_study._jsonable(dict(
                    sha256=file_hash(png), alpha=alpha, config_sha256=digest(cfg.replace(alpha=alpha).to_dict()),
                    layers_sha256=file_hash(lp), robust_composite=int(rob_c.sum()), robust=int(rob_g.sum()),
                    robust_slots=[int(i) for i in np.nonzero(rob_g)[0]], m3_loss=m3.get("loss"),
                    m4=glog.get("m4"), prompt=glog.get("global_prompt")))
                atomic_json(png.with_suffix(".json"), meta)
                raws[a] = (img, meta)
            for a, (src, tol) in cascades.items():
                if _done(dirs, a, sid, seed):
                    continue
                img, meta = raws[src]
                ok = meta["robust"] >= meta["robust_composite"] - tol
                out = img if ok else fallback
                png = dirs.png(a, sid, seed)
                png.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(out).save(png)
                decisions[a]["generated" if ok else "fallback"] += 1
                atomic_json(png.with_suffix(".json"), dict(
                    sha256=file_hash(png), source=src if ok else str(fb_png), tolerance=tol, used_generated=bool(ok),
                    robust_generated=meta["robust"], robust_composite=meta["robust_composite"]))
            eta = (time.time() - t0) / (k + 1) * (len(pairs) - k - 1) / 60
            print(f"[ocsd-g] {sid} s{seed} done ({k + 1}/{len(pairs)}, ~{eta:.0f} min left)", flush=True)
    finally:
        eng.reset_identity()
        del eng
        vis.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    info["cascade_decisions_this_session"] = decisions
    return info


def cascade_counts(dirs, sp, cascades) -> dict:
    """How often each cascade kept the generated image (from the sidecars, over the whole run)."""
    out = {}
    for a in cascades:
        n = g = 0
        for sid in sp["scenes"]:
            for s in sp["seeds"]:
                p = dirs.png(a, sid, s).with_suffix(".json")
                if p.exists():
                    n += 1
                    g += int(json.loads(p.read_text()).get("used_generated", False))
        out[a] = dict(images=n, generated=g, fallback=n - g)
    return out


# ---------------------------------------------------------------------------------------------- selection
def select(drive_root, log=print) -> dict:
    lock = Path(drive_root) / STUDY / "locked.json"
    if lock.exists():
        L = json.loads(lock.read_text())
        log(f"[ocsd-g] frozen selection: {L['chosen']} ({L['time']})")
        return L
    sp = dev_spec()
    dirs = xl_study.Dirs(drive_root, sp)
    df = xl_study.load_table(dirs, sp)
    expected = len(sp["scenes"]) * len(sp["seeds"])
    rows = h_study.arm_table(df, [m4_study.COMBO, V18, DEV_FALLBACK, *CANDIDATES], expected)
    ref = rows[m4_study.COMBO]
    for a in CANDIDATES:
        r = rows[a]
        r["eligible"] = bool(r["complete"] and r["opr"] >= ref["opr"] + RULE["opr_gain"] and r["miou"] >= ref["miou"])
    pick = lambda a: np.nan_to_num(rows[a]["pickscore"], nan=-1e9)
    eligible = [a for a in CANDIDATES if rows[a]["eligible"]]
    fallback = not eligible
    if eligible:
        chosen = max(eligible, key=lambda a: (pick(a), -CANDIDATES.index(a)))
    else:
        complete = [a for a in CANDIDATES if rows[a]["complete"]]
        if not complete:
            raise RuntimeError("No development arm has enough images to be selected")
        ok = [a for a in complete if rows[a]["opr"] >= ref["opr"]]
        chosen = max(ok, key=lambda a: (pick(a), -CANDIDATES.index(a))) if ok else \
            max(complete, key=lambda a: (rows[a]["opr"], -CANDIDATES.index(a)))
    if chosen in CASCADES:
        src, tol = CASCADES[chosen]
        frozen = dict(alpha=RAW_ARMS[src], tolerance=tol, cascade=True)
    else:
        frozen = dict(alpha=RAW_ARMS[chosen], tolerance=None, cascade=False)
    L = dict(chosen=chosen, frozen=frozen, fallback_rule_used=fallback, arms=rows, rule=RULE,
             cascades=cascade_counts(dirs, sp, CASCADES), protocol_sha256=file_hash(PROTOCOL_DOC),
             dev_images=int(len(df)), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_json(lock, m4_study._jsonable(L))
    lines = ["# OCSD-G: development selection", "", f"Chosen: **{chosen}** {frozen} (frozen {L['time']})", "",
             RULE["text"], "", "| arm | images | OPR | mIoU | RA | count | PickScore | eligible |",
             "|---|---|---|---|---|---|---|---|"]
    for a, r in rows.items():
        lines.append(f"| {a} | {r['images']} | {r['opr']:.3f} | {r['miou']:.3f} | {r['ra']:.3f} | {r['count_acc']:.3f} | "
                     f"{r['pickscore']:.2f} | {r.get('eligible', 'reference')} |")
    lines += ["", "Cascade decisions (generated / fallback): " + json.dumps(L["cascades"])]
    (Path(drive_root) / STUDY / "SELECTION.md").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))
    return L


# ---------------------------------------------------------------------------------------------- report
def tests(df) -> list:
    out = []
    prim = [r for r in (m4_study.paired(df, FINAL, THESIS, k, b) for _, k, b in PRIMARY) if r is not None]
    for (tid, _, _), r, q in zip(PRIMARY, prim, m4_study.holm([r["p_sign"] for r in prim]) if prim else []):
        r.update(id=tid, family="primary", p_holm=q)
        out.append(r)
    sec = []
    for b in SECONDARY_VS:
        if (df.method == b).any() and b != FINAL:
            for k, better in SECONDARY_METRICS:
                if k in df:
                    r = m4_study.paired(df, FINAL, b, k, better)
                    if r is not None:
                        r.update(family="secondary")
                        sec.append(r)
    for r, q in zip(sec, m4_study.holm([r["p_sign"] for r in sec]) if sec else []):
        r["p_holm"] = q
    return out + sec


def verdict(tt) -> list:
    prim = {t["id"]: t for t in tt if t["family"] == "primary"}
    if len(prim) < 4:
        return ["Primary tests incomplete (PickScore or an arm is missing): no verdict."]
    ok = h_study._sig_ok
    better = [k for k in ("P1", "P2", "P3", "P4") if ok(prim[k]) and prim[k]["favours"] == FINAL]
    worse = [k for k in ("P1", "P2", "P3", "P4") if ok(prim[k]) and prim[k]["favours"] == THESIS]
    lines = [f"- Significantly better than the thesis OCSD (Holm): {', '.join(better) or 'none'}.",
             f"- Significantly worse than the thesis OCSD (Holm): {', '.join(worse) or 'none'}."]
    if "P1" in better and not worse:
        lines.append("- Rule R-adopt: MET on the automatic metrics (OPR better, nothing worse incl. PickScore). "
                     "The blind naturalness rating still decides (protocol section 5).")
    else:
        lines.append("- Rule R-adopt: NOT met. OCSD-G is reported as a variant, not as the thesis OCSD.")
    for b in (HARM, V18, "gligen", "collage"):
        rows = [t for t in tt if t["family"] == "secondary" and t["b"] == b]
        won = [t["metric"] for t in rows if ok(t) and t["favours"] == FINAL]
        lost = [t["metric"] for t in rows if ok(t) and t["favours"] == b]
        lines.append(f"- vs {b}: significantly better on {', '.join(won) or 'nothing'}; "
                     f"significantly worse on {', '.join(lost) or 'nothing'} (Holm over the secondary family).")
    return lines


def report(drive_root, sp, run_info, log=print) -> dict:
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
    sel = run_info.get("selection", {})
    lines = [f"# {sp['title']}", "",
             "Protocol: docs/OCSD_G_PROTOCOL.md. 72 scenes x seeds 0/1; per-scene values averaged over seeds; means "
             "with 95% bootstrap CIs over scenes. Same OWLv2 evaluator as m4_study_v1 (thr 0.30, IoU 0.10). "
             "sketch_chamfer: lower is better.", "",
             f"Frozen from development: {sel.get('chosen')} {sel.get('frozen')}; fallback rule used: "
             f"{sel.get('fallback_rule_used')}. {FINAL} = the frozen arm; {RAW} = its generated image before the "
             f"M5(d) fallback.",
             f"M5(d) fallback on the paper run (generated / fell back to {HARM}): "
             f"{json.dumps(run_info.get('cascade', {}))}.", "",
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
    bundle = dirs.results / f"{STUDY}_results.zip"
    root = Path(drive_root) / STUDY
    with ZipFile(bundle.with_suffix(".partial"), "w", ZIP_DEFLATED) as z:
        for path in sorted(dirs.results.rglob("*")):
            if path.is_file() and path.suffix in (".csv", ".json", ".md", ".txt", ".log") and "review" not in path.parts \
                    and path.name != "review_key.json":
                z.write(path, path.relative_to(dirs.results).as_posix())
        for path in sorted((dirs.results / "review").glob("*.jpg")):
            z.write(path, "review/" + path.name, compress_type=ZIP_STORED)
        z.write(dirs.results / "review_key.json", "review_key.json.DO_NOT_OPEN_BEFORE_RATING")
        for arm in (FINAL, RAW):
            for path in sorted((dirs.outputs / SPLIT / arm).glob("*.png")):
                z.write(path, f"images/{arm}/{path.name}", compress_type=ZIP_STORED)
        for name in ("locked.json", "SELECTION.md", "protocol.json"):
            if (root / name).exists():
                z.write(root / name, name)
        dev_sum = root / "dev" / "results" / "tables" / "dev_images.csv"
        if dev_sum.exists():
            z.write(dev_sum, "dev/dev_images.csv")
    bundle.with_suffix(".partial").replace(bundle)
    log(f"[ocsd-g] {dirs.results / 'summary.md'}\n[ocsd-g] results ZIP {bundle}")
    return dict(summary=str(dirs.results / "summary.md"), archive=str(bundle), sheets=len(key))


# ---------------------------------------------------------------------------------------------- main
def run_dev(drive_root, cfg, log=print) -> dict:
    if (Path(drive_root) / STUDY / "locked.json").exists():
        return select(drive_root, log)
    m4_study.import_dev_scenes(drive_root, m4_study.load_protocol(), log=log)
    sp = dev_spec()
    dirs = xl_study.Dirs(drive_root, sp)
    h_study.prepare_imports(drive_root, sp, log)
    info = run_arms(drive_root, sp, RAW_ARMS, CASCADES, cfg, log)
    atomic_json(dirs.results / "generation.json", m4_study._jsonable(info))
    h_study.score(drive_root, sp)
    df = xl_study.load_table(dirs, sp)
    (dirs.results / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(dirs.results / "tables" / "dev_images.csv", index=False)
    return select(drive_root, log)


def frozen_arms(L):
    f = L["frozen"]
    raw = {RAW: f["alpha"]}
    cas = {FINAL: (RAW, f["tolerance"] if f["cascade"] else None)}
    return raw, cas


def run_paper(drive_root, cfg, L, log=print) -> dict:
    sp = paper_spec()
    dirs = xl_study.Dirs(drive_root, sp)
    ident = m4_study.import_paper_scenes(drive_root, sp, log=log)
    missing = h_study.prepare_imports(drive_root, sp, log)
    if missing:
        log(f"[ocsd-g] WARNING: {len(missing)} earlier images not on Drive: {missing[:5]}")
    raw, cas = frozen_arms(L)
    if cas[FINAL][1] is None:                    # no cascade frozen: the final arm is the generated image itself
        cas = {FINAL: (RAW, 10 ** 6)}
    gen = run_arms(drive_root, sp, raw, cas, cfg, log)
    info = dict(selection=L, generation=gen, cascade=cascade_counts(dirs, sp, [FINAL]), scene_identity=ident,
                earlier_images_missing=len(missing))
    atomic_json(dirs.results / "run.json", m4_study._jsonable(info))
    h_study.score(drive_root, sp)
    return report(drive_root, sp, info, log)


def main(drive_root, log=print) -> dict:
    from ocsd.runlog import _Tee
    drive_root = Path(drive_root)
    root = drive_root / STUDY
    (root / "logs").mkdir(parents=True, exist_ok=True)
    log_file = (root / "logs" / "run.log").open("a")
    old = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(old[0], log_file), _Tee(old[1], log_file)
    try:
        print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {STUDY} =====", flush=True)
        try:
            head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            head = None
        cfg = h_study.base_config(drive_root)
        frozen = dict(study=STUDY, code=head, protocol_sha256=file_hash(PROTOCOL_DOC),
                      dev=digest(dict(spec=dev_spec(), raw=RAW_ARMS, cascades=CASCADES, rule=RULE)),
                      paper=digest(paper_spec()), config_sha256=digest(cfg.to_dict()))
        lock = root / "protocol.json"
        if lock.exists():
            first = json.loads(lock.read_text())
            if any(first[k] != frozen[k] for k in ("protocol_sha256", "dev", "paper", "config_sha256")):
                raise ValueError("The study spec, protocol or OCSD configuration changed since the first run")
        else:
            atomic_json(lock, frozen)
        L = run_dev(drive_root, cfg, print)
        return run_paper(drive_root, cfg, L, print)
    except Exception:
        (root / "logs" / "LATEST_ERROR.txt").write_text(traceback.format_exc())
        raise
    finally:
        sys.stdout, sys.stderr = old
        log_file.close()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--drive-root", required=True, type=Path)
    print(json.dumps(main(a.parse_args().drive_root), indent=1))
