"""OCSD-G2 study (one Colab Run all): OCSD-G with an OPR-first M5(d). Protocol: docs/OCSD_G2_PROTOCOL.md.

ocsd_g_v1 showed that its fallback rule ("fewer than robust(composite) - 1 objects") was loose for small scenes (3-5
objects: a redraw that lost one object was kept) and that whole-image fallback replaced the natural redraw by the
pasted image in 29/36 8+ scenes. OCSD-G2 keeps the same M1-M4 (the OCSD-G redraw of ocsd_g_v1 is reused as is) and
replaces M5(d) by a stricter, local cascade, judged only by Grounding DINO (the pipeline's own detector):

  0. redraw  = the OCSD-G image (thesis M4/M5 from noise, v18 objects, M3), from ocsd_g_v1.
  1. retry   if the redraw lost any object that the v18 composite has (robust count lower): a second redraw with a new
             seed; keep the one with more robust objects (ties: higher grounding quality, then the first).
  2. repair  if objects are still lost: paste the lost objects back from the composite (dilated, feathered) into the
             redraw and run the short OCSD-H pass over it (strength 0.3, all objects anchored then released).
  3. fallback if objects are still lost: the OCSD-H image (as before).
Arms (development): g2_t0 (0+3), g2_retry (0+1+3), g2_rep (0+2+3), g2_full (0+1+2+3). PickScore and OWLv2 never decide.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocsd import m4_study, xl_study  # noqa: E402
from ocsd.provenance import atomic_json, digest, file_hash  # noqa: E402
from tools import g_study, h_study  # noqa: E402
from tools.ocsd_harmonize import HarmonizeParams as HP  # noqa: E402

STUDY = "ocsd_g2_v1"
SPLIT = "quickdraw"
G_STUDY, H_STUDY = g_study.STUDY, h_study.STUDY
THESIS, V18, HARM = h_study.THESIS, h_study.V18, "ocsd_h"
OLD_G = "ocsd_g"                                  # the OCSD-G of ocsd_g_v1 (main OCSD in deck v57)
FINAL = "ocsd_g2"
PROTOCOL_DOC = ROOT / "docs" / "OCSD_G2_PROTOCOL.md"
ALPHA = 0.2                                       # the redraw of ocsd_g_v1 (frozen there: alpha 0.2)
RETRY_OFFSET = 1000                               # second redraw: seed + 1000
REPAIR = HP(strength=0.30)                        # the OCSD-H pass frozen in ocsd_h_v1
REPAIR_SEED_OFFSET = 77
ARMS = {"g2_full": dict(retry=True, repair=True), "g2_rep": dict(retry=False, repair=True),
        "g2_retry": dict(retry=True, repair=False), "g2_t0": dict(retry=False, repair=False)}
CANDIDATES = list(ARMS)
DEV_OLD_G = "ocsd_gc_a02_t1"
RULE = dict(pick_margin=0.15, min_complete=0.95,
            text="Per arm: means over the 12 development scenes (seeds averaged). Eligible: at least 95% of the images "
                 "exist and PickScore >= PickScore(thesis OCSD) - 0.15. Chosen: the eligible candidate with the highest "
                 "OPR; ties (within 0.005) go to the higher PickScore, then the earlier candidate (g2_full, g2_rep, "
                 "g2_retry, g2_t0). If none is eligible: the complete candidate with the highest OPR, reported.")
PRIMARY = h_study.PRIMARY
SECONDARY_VS = [OLD_G, HARM, V18, "gligen", "collage", "controlnet", "t2i_adapter", "zhang2025", "ocsd_v2", "ocsd"]
SECONDARY_METRICS = h_study.SECONDARY_METRICS


# ---------------------------------------------------------------------------------------------- specs
def dev_spec() -> dict:
    m4 = m4_study.load_protocol()
    hdev, gdev = f"{H_STUDY}/dev/outputs/{SPLIT}", f"{G_STUDY}/dev/outputs/{SPLIT}"
    return dict(name=STUDY + "_dev", title="OCSD-G2 development (never reported as results)",
                drive_root=f"{STUDY}/dev", scene_assets=f"assets/{m4['name']}/dev", scenes=list(h_study.DEV_SCENES),
                seeds=list(h_study.DEV_SEEDS), arms=list(ARMS), sd15_arms=[],
                imported_arms={m4_study.COMBO: f"{m4['drive_root']}/dev/outputs/{SPLIT}/{m4_study.COMBO}",
                               V18: f"{hdev}/{V18}", "ocsd_h30": f"{hdev}/ocsd_h30", DEV_OLD_G: f"{gdev}/{DEV_OLD_G}"},
                reuse_scores_from=[f"{G_STUDY}/dev/results", f"{H_STUDY}/dev/results", f"{m4['drive_root']}/dev/results"],
                review_salt="ocsd-g2-v1-dev", review=dict(scenes=[], seeds=[0]),
                layers=f"{H_STUDY}/dev/layers", redraw=f"{gdev}/ocsd_g_a02", fallback=f"{hdev}/ocsd_h30")


def paper_spec() -> dict:
    base = g_study.paper_spec()
    imported = dict(base["imported_arms"])
    imported[OLD_G] = f"{G_STUDY}/paper/outputs/{SPLIT}/{OLD_G}"
    return dict(name=STUDY, title="OCSD-G2 (OCSD-G with retry + local repair before fallback) on the 72-scene paper "
                                  "benchmark",
                drive_root=f"{STUDY}/paper", scene_assets=base["scene_assets"], scene_import=base["scene_import"],
                scenes=list(base["scenes"]), seeds=list(base["seeds"]), arms=[FINAL], sd15_arms=[],
                imported_arms=imported, reuse_scores_from=[*base["reuse_scores_from"], f"{G_STUDY}/paper/results"],
                review_salt="ocsd-g2-v1", review=base["review"], layers=f"{H_STUDY}/paper/layers",
                redraw=f"{G_STUDY}/paper/outputs/{SPLIT}/ocsd_g_raw",
                fallback=f"{H_STUDY}/paper/outputs/{SPLIT}/{HARM}")


# ---------------------------------------------------------------------------------------------- cascade
def _key(rob, ev):
    return int(np.sum(rob)), float(ev.get("quality", 0.0))


def paste_lost(img, composite, placed, lost, px=6, feather=3.0):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    m = np.zeros(img.shape[:2], np.float32)
    for i in lost:
        m = np.maximum(m, cv2.dilate(np.asarray(placed[i], np.uint8), k).astype(np.float32))
    a = np.clip(cv2.GaussianBlur(m, (0, 0), feather), 0, 1)[..., None]
    return np.clip(np.rint(img * (1 - a) + composite * a), 0, 255).astype(np.uint8)


def run_arms(drive_root, sp, arms: dict, cfg, log=print) -> dict:
    import torch
    from PIL import Image
    from ocsd.data import load_scene
    from ocsd.engine import Engine
    from ocsd.vision import Vision
    from tools import ocsd_harmonize as oh
    dirs = xl_study.Dirs(drive_root, sp)
    layer_dir, red_dir, fb_dir = (Path(drive_root) / sp[k] for k in ("layers", "redraw", "fallback"))
    pairs = [(sid, s) for sid in sp["scenes"] for s in sp["seeds"] if any(not h_study._done(dirs, a, sid, s) for a in arms)]
    info = dict(todo=len(pairs))
    if not pairs:
        return info
    miss = [p for p in pairs for d, ext in ((layer_dir, "npz"), (red_dir, "png"), (fb_dir, "png"))
            if not (d / f"{p[0]}_s{p[1]}.{ext}").exists()]
    if miss:
        raise FileNotFoundError(f"{len(miss)} inputs of the earlier OCSD-H / OCSD-G runs are not on Drive, e.g. {miss[:3]}")
    hf = os.environ.get("HF_HOME")
    vis = Vision("cuda" if torch.cuda.is_available() else "cpu", cache_dir=hf)
    eng, t0 = None, time.time()
    cache = Path(dirs.root) / "cascade"
    cache.mkdir(parents=True, exist_ok=True)
    try:
        scenes = {Path(d).name: d for d in xl_study.scene_dirs(sp)}
        for k, (sid, seed) in enumerate(pairs):
            sc = load_scene(scenes[sid])
            composite, placed, cut, _ = h_study.load_layers(layer_dir / f"{sid}_s{seed}.npz")
            redraw = np.array(Image.open(red_dir / f"{sid}_s{seed}.png").convert("RGB"))
            fallback = np.array(Image.open(fb_dir / f"{sid}_s{seed}.png").convert("RGB"))
            rob_c, _ = oh.robust_slots(vis.gdino, sc, composite)
            need = int(rob_c.sum())
            st = {}
            tokens = [None]

            def ensure_tokens():
                nonlocal eng
                if eng is None:
                    eng = Engine.from_pretrained("sd15", "cuda", True, load_adapter=False, cache_dir=hf)
                if tokens[0] is None:
                    tokens[0] = oh.learn_identity_on_cutouts(eng, sc, cut, cfg, seed, {})
                return tokens[0]

            def stage(name, fn):
                """Cached stage image + robust slots (resume without recomputing)."""
                if name in st:
                    return st[name]
                png = cache / f"{sid}_s{seed}_{name}.png"
                if png.exists():
                    img = np.array(Image.open(png).convert("RGB"))
                else:
                    img = fn()
                    Image.fromarray(img).save(png)
                rob, ev = oh.robust_slots(vis.gdino, sc, img)
                st[name] = (img, rob, ev)
                return st[name]

            stage("redraw", lambda: redraw)
            for a, spec in arms.items():
                if h_study._done(dirs, a, sid, seed):
                    continue
                path = ["redraw"]
                img, rob, ev = st["redraw"]
                if spec["retry"] and rob.sum() < need:
                    def do_retry():
                        tk = ensure_tokens()
                        return g_study.generate_scene(eng, sc, composite, placed, cfg.replace(alpha=ALPHA),
                                                      seed + RETRY_OFFSET, tk)
                    alt = stage("retry", do_retry)
                    if _key(alt[1], alt[2]) > _key(rob, ev):
                        img, rob, ev = alt
                        path.append("retry")
                    else:
                        path.append("retry_rejected")
                if spec["repair"] and rob.sum() < need:
                    lost = [int(i) for i in np.nonzero(rob_c & ~rob)[0]] or [int(i) for i in np.nonzero(~rob)[0]]
                    tag = "repair_" + path[-1]
                    base = img

                    def do_repair():
                        tk = ensure_tokens()
                        return oh.diffusion_pass(eng, sc, paste_lost(base, composite, placed, lost), placed, cfg,
                                                 REPAIR, seed + REPAIR_SEED_OFFSET, tk)
                    rep = stage(tag, do_repair)
                    if _key(rep[1], rep[2]) > _key(rob, ev):
                        img, rob, ev = rep
                        path.append("repair")
                    else:
                        path.append("repair_rejected")
                if rob.sum() < need:
                    img = fallback
                    path.append("fallback")
                png = dirs.png(a, sid, seed)
                png.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(png)
                atomic_json(png.with_suffix(".json"), dict(
                    sha256=file_hash(png), path=path, final=path[-1], robust_composite=need,
                    robust_final=int(rob.sum()) if path[-1] != "fallback" else None, spec=spec))
            if eng is not None:
                eng.reset_identity()
            eta = (time.time() - t0) / (k + 1) * (len(pairs) - k - 1) / 60
            print(f"[ocsd-g2] {sid} s{seed} done ({k + 1}/{len(pairs)}, ~{eta:.0f} min left)", flush=True)
    finally:
        if eng is not None:
            eng.reset_identity()
            del eng
        vis.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return info


def path_counts(dirs, sp, arms) -> dict:
    out = {}
    for a in arms:
        c = {}
        for sid in sp["scenes"]:
            for s in sp["seeds"]:
                p = dirs.png(a, sid, s).with_suffix(".json")
                if p.exists():
                    f = json.loads(p.read_text())["final"]
                    c[f] = c.get(f, 0) + 1
        out[a] = c
    return out


# ---------------------------------------------------------------------------------------------- selection
def select(drive_root, log=print) -> dict:
    lock = Path(drive_root) / STUDY / "locked.json"
    if lock.exists():
        L = json.loads(lock.read_text())
        log(f"[ocsd-g2] frozen selection: {L['chosen']} ({L['time']})")
        return L
    sp = dev_spec()
    dirs = xl_study.Dirs(drive_root, sp)
    df = xl_study.load_table(dirs, sp)
    expected = len(sp["scenes"]) * len(sp["seeds"])
    refs = [a for a in sp["imported_arms"] if (df.method == a).any()]
    rows = h_study.arm_table(df, [*refs, *CANDIDATES], expected)
    ref = rows[m4_study.COMBO]
    for a in CANDIDATES:
        r = rows[a]
        r["eligible"] = bool(r["complete"] and np.nan_to_num(r["pickscore"], nan=-1e9) >= ref["pickscore"] - RULE["pick_margin"])
    eligible = [a for a in CANDIDATES if rows[a]["eligible"]]
    pool = eligible or [a for a in CANDIDATES if rows[a]["complete"]]
    if not pool:
        raise RuntimeError("No development arm has enough images to be selected")
    top = max(rows[a]["opr"] for a in pool)
    near = [a for a in pool if rows[a]["opr"] >= top - 0.005]
    chosen = max(near, key=lambda a: (np.nan_to_num(rows[a]["pickscore"], nan=-1e9), -CANDIDATES.index(a)))
    L = dict(chosen=chosen, spec=ARMS[chosen], fallback_rule_used=not eligible, arms=rows, rule=RULE,
             paths=path_counts(dirs, sp, CANDIDATES), protocol_sha256=file_hash(PROTOCOL_DOC),
             dev_images=int(len(df)), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_json(lock, m4_study._jsonable(L))
    lines = ["# OCSD-G2: development selection", "", f"Chosen: **{chosen}** {ARMS[chosen]} (frozen {L['time']})", "",
             RULE["text"], "", "| arm | images | OPR | mIoU | RA | count | PickScore | eligible |",
             "|---|---|---|---|---|---|---|---|"]
    for a, r in rows.items():
        lines.append(f"| {a} | {r['images']} | {r['opr']:.3f} | {r['miou']:.3f} | {r['ra']:.3f} | {r['count_acc']:.3f} | "
                     f"{r['pickscore']:.2f} | {r.get('eligible', 'reference')} |")
    lines += ["", "Final step per arm: " + json.dumps(L["paths"])]
    (Path(drive_root) / STUDY / "SELECTION.md").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))
    return L


# ---------------------------------------------------------------------------------------------- report (reuses g_study)
def _with_names(fn, *a, **k):
    """Run a g_study report helper with this study's names."""
    saved = {n: getattr(g_study, n) for n in ("STUDY", "FINAL", "RAW", "SECONDARY_VS", "PROTOCOL_DOC", "HARM")}
    try:
        g_study.STUDY, g_study.FINAL, g_study.RAW = STUDY, FINAL, "__none__"
        g_study.SECONDARY_VS, g_study.PROTOCOL_DOC = SECONDARY_VS, PROTOCOL_DOC
        return fn(*a, **k)
    finally:
        for n, v in saved.items():
            setattr(g_study, n, v)


def report(drive_root, sp, info, log=print):
    out = _with_names(g_study.report, drive_root, sp, info, log)
    summ = Path(out["summary"])
    text = summ.read_text()
    text = text.replace("docs/OCSD_G_PROTOCOL.md", "docs/OCSD_G2_PROTOCOL.md").replace("OCSD-G is reported", "OCSD-G2 is reported")
    extra = (f"\nOCSD-G2 final step per image on the paper run: {json.dumps(info.get('paths', {}))}.\n"
             f"vs {OLD_G}: see the secondary family ({OLD_G} = main OCSD of deck v57).\n")
    summ.write_text(text.replace("## By object count", extra + "\n## By object count", 1))
    return out


# ---------------------------------------------------------------------------------------------- main
def run_dev(drive_root, cfg, log=print):
    if (Path(drive_root) / STUDY / "locked.json").exists():
        return select(drive_root, log)
    m4_study.import_dev_scenes(drive_root, m4_study.load_protocol(), log=log)
    sp = dev_spec()
    dirs = xl_study.Dirs(drive_root, sp)
    h_study.prepare_imports(drive_root, sp, log)
    info = run_arms(drive_root, sp, ARMS, cfg, log)
    atomic_json(dirs.results / "generation.json", m4_study._jsonable(info))
    h_study.score(drive_root, sp)
    df = xl_study.load_table(dirs, sp)
    (dirs.results / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(dirs.results / "tables" / "dev_images.csv", index=False)
    return select(drive_root, log)


def run_paper(drive_root, cfg, L, log=print):
    sp = paper_spec()
    dirs = xl_study.Dirs(drive_root, sp)
    ident = m4_study.import_paper_scenes(drive_root, sp, log=log)
    missing = h_study.prepare_imports(drive_root, sp, log)
    if missing:
        log(f"[ocsd-g2] WARNING: {len(missing)} earlier images not on Drive: {missing[:5]}")
    gen = run_arms(drive_root, sp, {FINAL: L["spec"]}, cfg, log)
    info = dict(selection=dict(chosen=L["chosen"], frozen=L["spec"], fallback_rule_used=L["fallback_rule_used"]),
                generation=gen, paths=path_counts(dirs, sp, [FINAL]), scene_identity=ident,
                earlier_images_missing=len(missing))
    info["cascade"] = info["paths"]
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
                      dev=digest(dict(spec=dev_spec(), arms=ARMS, rule=RULE, repair=REPAIR.to_dict())),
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
