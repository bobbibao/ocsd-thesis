"""OCSD-H study (one Colab Run all): put a diffusion step back into M4 of the v18 pipeline, with M3 on, to raise
PickScore while keeping OPR / mIoU / RA high. Protocol (written before the run): docs/OCSD_H_PROTOCOL.md.

Stages (every stage resumes from Drive):
  dev    12 tuning-split scenes (qd_{1,3,5,8p}_{complex,medium,simple}_000) x seeds 0/1, never reported as results.
         v18 is rendered fresh on them; arms ocsd_h30 / _h45 / _h60 / _h75 (strength 0.30 / 0.45 / 0.60 / 0.75, M3 on) and
         ocsd_h45_nom3 (M3 off, ablation only). A fixed rule picks the strength and writes locked.json once.
  paper  the 72 paper scenes x seeds 0/1: the frozen arm (ocsd_h) and its M3-off twin (ocsd_h_nom3), on the v18
         composites of v18_full72 (same caches); every earlier arm (m4_study_v1 + ocsd_v18) imported, scores reused
         only for byte-identical images; same evaluator (OWLv2 OPR/mIoU/RA/count, SAM chamfer, CLIP, PickScore).
  report P1-P4 ocsd_h vs the thesis OCSD (ocsd_final), secondary family vs v18, GLIGEN, Collage, ..., blind sheets.
"""
from __future__ import annotations

import argparse
import dataclasses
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
from tools.ocsd_harmonize import HarmonizeParams as HP  # noqa: E402

STUDY = "ocsd_h_v1"
SPLIT = "quickdraw"
FINAL = "ocsd_h"
NOM3 = "ocsd_h_nom3"
V18 = "ocsd_v18"
THESIS = m4_study.FINAL                 # "ocsd_final": the OCSD reported in the thesis
V18_STUDY = "v18_full72"
PROTOCOL_DOC = ROOT / "docs" / "OCSD_H_PROTOCOL.md"

DEV_SCENES = [f"qd_{b}_{c}_000" for b in ("1", "3", "5", "8p") for c in ("complex", "medium", "simple")]
DEV_SEEDS = [0, 1]
DEV_ARMS = {
    "ocsd_h30": HP(strength=0.30),
    "ocsd_h45": HP(strength=0.45),
    "ocsd_h60": HP(strength=0.60),
    "ocsd_h75": HP(strength=0.75),
    "ocsd_h45_nom3": HP(strength=0.45, use_identity=False),
}
CANDIDATES = ["ocsd_h30", "ocsd_h45", "ocsd_h60", "ocsd_h75"]       # M3 on; the M3-off arm is an ablation, never chosen
RULE = dict(opr_margin=0.03, miou_margin=0.03, min_complete=0.95,
            text="Per arm: means over the 12 development scenes (seeds averaged). Eligible: at least 95% of the images "
                 "exist, OPR >= OPR(v18) - 0.03 and mIoU >= mIoU(v18) - 0.03. Chosen: the eligible candidate with the "
                 "highest PickScore (ties: the earlier candidate). If none is eligible: the complete candidate with "
                 "the highest OPR, and this is reported.")
PRIMARY = [("P1", "opr", 1), ("P2", "miou", 1), ("P3", "ra", 1), ("P4", "pickscore", 1)]
SECONDARY_VS = [V18, "gligen", "collage", "controlnet", "t2i_adapter", "zhang2025", "ocsd_v2", "ocsd", NOM3]
SECONDARY_METRICS = [("opr", 1), ("miou", 1), ("ra", 1), ("count_acc", 1), ("sketch_chamfer", -1),
                     ("pickscore", 1), ("clip", 1)]


# ---------------------------------------------------------------------------------------------- specs and config
def dev_spec() -> dict:
    m4 = m4_study.load_protocol()
    return dict(name=STUDY + "_dev", title="OCSD-H development (never reported as results)",
                drive_root=f"{STUDY}/dev", scene_assets=f"assets/{m4['name']}/dev", scenes=list(DEV_SCENES),
                seeds=list(DEV_SEEDS), arms=[V18, *DEV_ARMS], sd15_arms=[],
                imported_arms={m4_study.COMBO: f"{m4['drive_root']}/dev/outputs/{SPLIT}/{m4_study.COMBO}"},
                reuse_scores_from=[f"{m4['drive_root']}/dev/results"], review_salt="ocsd-h-v1-dev",
                review=dict(scenes=[], seeds=[0]))


def paper_spec() -> dict:
    from tools import v18_full72
    base = v18_full72.spec()
    imported = dict(base["imported_arms"])
    imported[V18] = f"{V18_STUDY}/outputs/{SPLIT}/{V18}"
    return dict(name=STUDY, title="OCSD-H (v18 + M4 diffusion pass + M3) on the 72-scene paper benchmark",
                drive_root=f"{STUDY}/paper", scene_assets=base["scene_assets"], scene_import=base["scene_import"],
                scenes=list(base["scenes"]), seeds=list(base["seeds"]), arms=[FINAL, NOM3], sd15_arms=[],
                imported_arms=imported, reuse_scores_from=[base["reuse_scores_from"], f"{V18_STUDY}/results"],
                review_salt="ocsd-h-v1", review=base["review"])


def base_config(drive_root):
    """The exact configuration of the thesis OCSD (ocsd_final), rebuilt from m4_study_v1/locked.json on Drive."""
    m4 = m4_study.load_protocol()
    L = json.loads((Path(drive_root) / m4["drive_root"] / "locked.json").read_text())
    m4_study.register_final(L)
    cfg = m4_study.configs(m4["sd15_tier"])[1][THESIS]
    if digest(cfg.to_dict()) != L["config_sha256"]:
        raise ValueError("Rebuilt ocsd_final configuration differs from m4_study_v1/locked.json")
    return cfg


def _sig(arm, hp: HP, cfg, sid, seed, composite_sha):
    return digest(dict(study=STUDY, arm=arm, hp=hp.to_dict(), cfg=cfg.to_dict(), sid=sid, seed=seed,
                       composite=composite_sha))


def _done(dirs, arm, sid, seed) -> bool:
    png = dirs.png(arm, sid, seed)
    try:
        meta = json.loads(png.with_suffix(".json").read_text())
        return meta["sha256"] == file_hash(png)
    except (OSError, ValueError, KeyError):
        return False


# ---------------------------------------------------------------------------------------------- v18 inputs
def load_slot_cutouts(render_folder: Path, shared_lib: Path, sc):
    """The candidate cut-outs of every slot, exactly as tools/v18_holdout.render_stage builds them."""
    from PIL import Image
    from tools import grounded_natural as gn
    sk_dir = render_folder / "cache" / "sketch_m2"
    phrase_counts = {}
    for o in sc.objects:
        key = (o.cls, gn.normalize_subject_phrase(o.cls, o.phrase))
        phrase_counts[key] = phrase_counts.get(key, 0) + 1
    slot_cutouts = []
    for slot, obj in enumerate(sc.objects):
        cands = []
        for variant in (0, 1):
            meta_p = sk_dir / f"{sc.sid}_v{variant}_slot{slot}.json"
            rgba_p = sk_dir / f"{sc.sid}_v{variant}_slot{slot}.rgba.png"
            if meta_p.exists() and rgba_p.exists():
                meta = json.loads(meta_p.read_text())
                if meta.get("rgba_sha256"):
                    if file_hash(rgba_p) != meta["rgba_sha256"]:
                        raise ValueError(f"Tampered sketch cutout: {rgba_p}")
                    cands.append(("sketch", variant, np.array(Image.open(rgba_p).convert("RGBA")), meta))
        key = (obj.cls, gn.normalize_subject_phrase(obj.cls, obj.phrase))
        for rgba, c_meta in gn.load_exemplar_cutouts(shared_lib, obj.cls, obj.phrase, phrase_counts[key]):
            cands.append(("canonical", int(c_meta["index"]), rgba, c_meta))
        slot_cutouts.append(cands)
    return slot_cutouts


def render_v18(render_folder: Path, shared_lib: Path, sp: dict, log=print):
    """The frozen v18 renderer (resumes from its cache; on cached scenes it only verifies the sealed files)."""
    from tools import v18_holdout as vh
    _, cfg_v18, *_ = vh.load_plan()
    render_folder.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    receipts = vh.render_stage(render_folder, shared_lib, [Path(d) for d in xl_study.scene_dirs(sp)], cfg_v18)
    log(f"[ocsd-h] v18 inputs ready for {len(receipts)} scenes ({(time.time() - t0) / 60:.0f} min)")
    return {r["sid"]: r for r in receipts}


def place_v18(dirs, sp, render_folder: Path):
    from tools import v18_holdout as vh
    for sid in sp["scenes"]:
        for seed in sp["seeds"]:
            src, dst = vh.image_path(render_folder, sid, seed, vh.CANDIDATE), dirs.png(V18, sid, seed)
            if not dst.exists() or file_hash(dst) != file_hash(src):
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            atomic_json(dst.with_suffix(".json"), dict(sha256=file_hash(dst), source=str(src)))


def build_layers(vis, sp, render_folder, shared_lib, receipts, layer_dir: Path, pairs, log=print):
    """For every (scene, seed) to do: recompose the v18 proposal that v18 kept, recording its object placements, and
    cache composite + visible object masks + placed cut-outs (npz)."""
    from PIL import Image
    from ocsd.data import load_scene
    from tools import ocsd_harmonize as oh, v18_holdout as vh
    layer_dir.mkdir(parents=True, exist_ok=True)
    stats = dict(recomposed=0, identical_to_sealed=0)
    by_sid = {}
    for sid, seed in pairs:
        by_sid.setdefault(sid, []).append(seed)
    for sdir in xl_study.scene_dirs(sp):
        sc = load_scene(sdir)
        seeds = [s for s in by_sid.get(sc.sid, []) if not (layer_dir / f"{sc.sid}_s{s}.npz").exists()]
        if not seeds:
            continue
        cutouts = load_slot_cutouts(render_folder, shared_lib, sc)
        for seed in seeds:
            row = receipts[sc.sid]["rows"][str(seed)]
            p_seed = seed if row["selected"] == "primary" else seed + 2
            backdrop = np.array(Image.open(render_folder / "cache" / "backdrops" / f"{sc.sid}_s{p_seed}.png").convert("RGB"))
            img, trace, lay = oh.compose_with_layers(vis.gdino, vis.clip, sc, backdrop, cutouts)
            sealed = np.array(Image.open(vh.image_path(render_folder, sc.sid, seed, vh.CANDIDATE)).convert("RGB"))
            same = bool(sealed.shape == img.shape and np.array_equal(sealed, img))
            placed = oh.visible_masks(lay["placements"], lay["order"], sc.n, img.shape[:2])
            chosen = oh.chosen_cutouts(trace, cutouts, lay["placements"])
            arrays = dict(composite=img, placed=np.stack(placed), identical=np.array(same),
                          has_cut=np.array([c is not None for c in chosen]))
            for i, c in enumerate(chosen):
                if c is not None:
                    arrays[f"rgb_{i}"], arrays[f"mask_{i}"] = c
            tmp = layer_dir / f"{sc.sid}_s{seed}.partial.npz"
            np.savez_compressed(tmp, **arrays)
            tmp.replace(layer_dir / f"{sc.sid}_s{seed}.npz")
            stats["recomposed"] += 1
            stats["identical_to_sealed"] += int(same)
        log(f"[ocsd-h] layers {sc.sid}")
    return stats


def load_layers(path: Path):
    z = np.load(path)
    n = len(z["has_cut"])
    cut = [(z[f"rgb_{i}"], z[f"mask_{i}"]) if z["has_cut"][i] else None for i in range(n)]
    return z["composite"], list(z["placed"]), cut, bool(z["identical"])


# ---------------------------------------------------------------------------------------------- generation
def run_arms(drive_root, sp, arms: dict, cfg, render_folder: Path, shared_lib: Path, receipts, log=print) -> dict:
    """M3 once per (scene, seed) on the placed cut-outs, then every arm's M4 pass + M5(d) check."""
    import torch
    from PIL import Image
    from ocsd.data import load_scene
    from ocsd.engine import Engine
    from ocsd.vision import Vision
    from tools import ocsd_harmonize as oh
    dirs = xl_study.Dirs(drive_root, sp)
    pairs = [(sid, s) for sid in sp["scenes"] for s in sp["seeds"]
             if any(not _done(dirs, a, sid, s) for a in arms)]
    info = dict(todo=len(pairs))
    if not pairs:
        return info
    hf = os.environ.get("HF_HOME")
    vis = Vision("cuda" if torch.cuda.is_available() else "cpu", cache_dir=hf)
    layer_dir = dirs.root / "layers"
    info.update(build_layers(vis, sp, render_folder, shared_lib, receipts, layer_dir, pairs, log))
    vis.unload("sam")
    eng = Engine.from_pretrained("sd15", "cuda", True, load_adapter=False, cache_dir=hf)
    actions, t0 = {}, time.time()
    try:
        scenes = {Path(d).name: d for d in xl_study.scene_dirs(sp)}
        for k, (sid, seed) in enumerate(pairs):
            sc = load_scene(scenes[sid])
            composite, placed, cut, _ = load_layers(layer_dir / f"{sid}_s{seed}.npz")
            comp_sha = file_hash(layer_dir / f"{sid}_s{seed}.npz")
            todo = [a for a in arms if not _done(dirs, a, sid, seed)]
            tokens, m3 = None, {}
            if any(arms[a].use_identity for a in todo):
                tokens = oh.learn_identity_on_cutouts(eng, sc, cut, cfg, seed, m3)
            for a in todo:
                hp = arms[a]
                img, tr = oh.harmonize(eng, vis.gdino, sc, composite, placed, cfg, hp, seed,
                                       tokens if hp.use_identity else None)
                png = dirs.png(a, sid, seed)
                png.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(png)
                tr.pop("weights", None)
                act = tr.get("repair", {}).get("action", "none")
                actions.setdefault(a, {}).setdefault(act, 0)
                actions[a][act] += 1
                atomic_json(png.with_suffix(".json"), m4_study._jsonable(dict(
                    sha256=file_hash(png), signature=_sig(a, hp, cfg, sid, seed, comp_sha), hp=hp.to_dict(),
                    trace=tr, m3=dict(identity=hp.use_identity, loss=m3.get("loss")))))
            eta = (time.time() - t0) / (k + 1) * (len(pairs) - k - 1) / 60
            print(f"[ocsd-h] {sid} s{seed} done ({k + 1}/{len(pairs)}, ~{eta:.0f} min left)", flush=True)
    finally:
        eng.reset_identity()
        del eng
        vis.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    info["repair_actions"] = actions
    return info


def score(drive_root, sp):
    import torch
    from ocsd.vision import Vision
    vis = Vision("cuda" if torch.cuda.is_available() else "cpu", cache_dir=os.environ.get("HF_HOME"))
    models = m4_study.Models(vis=vis)
    models.eng = object()
    xl_study.evaluate(drive_root, sp, vis=vis, picker=m4_study._picker(models))
    vis.unload()
    gc.collect()


def prepare_imports(drive_root, sp, log=print):
    missing = xl_study.import_legacy(drive_root, sp, log=log)
    for src in sp["reuse_scores_from"]:
        m4_study.reuse_scores(drive_root, sp, src, log=log)
    return missing


# ---------------------------------------------------------------------------------------------- dev selection
def arm_table(df, arms, expected):
    rows = {}
    for a in arms:
        d = df[df.method == a]
        r = dict(images=int(len(d)), complete=len(d) >= RULE["min_complete"] * expected)
        for k in ("opr", "miou", "ra", "count_acc", "pickscore"):
            r[k] = float(d.groupby("sid")[k].mean().mean()) if k in d and len(d) else float("nan")
        rows[a] = r
    return rows


def select(drive_root, log=print) -> dict:
    lock = Path(drive_root) / STUDY / "locked.json"
    if lock.exists():
        L = json.loads(lock.read_text())
        log(f"[ocsd-h] frozen selection: {L['chosen']} (strength {L['hp']['strength']}, {L['time']})")
        return L
    sp = dev_spec()
    df = xl_study.load_table(xl_study.Dirs(drive_root, sp), sp)
    expected = len(sp["scenes"]) * len(sp["seeds"])
    rows = arm_table(df, [V18, m4_study.COMBO, *DEV_ARMS], expected)
    ref = rows[V18]
    for a in CANDIDATES:
        r = rows[a]
        r["eligible"] = bool(r["complete"] and r["opr"] >= ref["opr"] - RULE["opr_margin"]
                             and r["miou"] >= ref["miou"] - RULE["miou_margin"])
    eligible = [a for a in CANDIDATES if rows[a]["eligible"]]
    fallback = not eligible
    if eligible:
        chosen = max(eligible, key=lambda a: (np.nan_to_num(rows[a]["pickscore"], nan=-1e9), -CANDIDATES.index(a)))
    else:
        complete = [a for a in CANDIDATES if rows[a]["complete"]]
        if not complete:
            raise RuntimeError("No development arm has enough images to be selected")
        chosen = max(complete, key=lambda a: (rows[a]["opr"], -CANDIDATES.index(a)))
    L = dict(chosen=chosen, hp=DEV_ARMS[chosen].to_dict(), fallback_rule_used=fallback, arms=rows, rule=RULE,
             protocol_sha256=file_hash(PROTOCOL_DOC), dev_images=int(len(df)), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_json(lock, m4_study._jsonable(L))
    lines = ["# OCSD-H: development selection", "", f"Chosen: **{chosen}** (frozen {L['time']})", "", RULE["text"], "",
             "| arm | images | OPR | mIoU | RA | count | PickScore | eligible |", "|---|---|---|---|---|---|---|---|"]
    for a, r in rows.items():
        lines.append(f"| {a} | {r['images']} | {r['opr']:.3f} | {r['miou']:.3f} | {r['ra']:.3f} | {r['count_acc']:.3f} | "
                     f"{r['pickscore']:.2f} | {r.get('eligible', 'ablation' if a in DEV_ARMS else 'reference')} |")
    (Path(drive_root) / STUDY / "SELECTION.md").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))
    return L


def frozen_arms(L) -> dict:
    hp = HP(**L["hp"])
    return {FINAL: hp, NOM3: dataclasses.replace(hp, use_identity=False)}


# ---------------------------------------------------------------------------------------------- report
def tests(df) -> list:
    out = []
    prim = [r for r in (m4_study.paired(df, FINAL, THESIS, k, b) for _, k, b in PRIMARY) if r is not None]
    for (tid, _, _), r, q in zip(PRIMARY, prim, m4_study.holm([r["p_sign"] for r in prim]) if prim else []):
        r.update(id=tid, family="primary", p_holm=q)
        out.append(r)
    sec = []
    for b in SECONDARY_VS:
        if (df.method == b).any():
            for k, better in SECONDARY_METRICS:
                if k in df:
                    r = m4_study.paired(df, FINAL, b, k, better)
                    if r is not None:
                        r.update(family="secondary")
                        sec.append(r)
    for r, q in zip(sec, m4_study.holm([r["p_sign"] for r in sec]) if sec else []):
        r["p_holm"] = q
    return out + sec


def _sig_ok(r, alpha=0.05):
    return r is not None and r["p_holm"] < alpha


def verdict(tt) -> list:
    prim = {t["id"]: t for t in tt if t["family"] == "primary"}
    if len(prim) < 4:
        return ["Primary tests incomplete (PickScore or an arm is missing): no verdict."]
    better = [k for k in ("P1", "P2", "P3", "P4") if _sig_ok(prim[k]) and prim[k]["favours"] == FINAL]
    worse = [k for k in ("P1", "P2", "P3", "P4") if _sig_ok(prim[k]) and prim[k]["favours"] == THESIS]
    lines = [f"- Significantly better than the thesis OCSD (Holm): {', '.join(better) or 'none'}.",
             f"- Significantly worse than the thesis OCSD (Holm): {', '.join(worse) or 'none'}."]
    if "P1" in better and not worse:
        lines.append("- Rule R-adopt: MET on the automatic metrics (OPR better, nothing worse incl. PickScore). "
                     "The blind naturalness rating still decides (protocol section 5).")
    else:
        lines.append("- Rule R-adopt: NOT met. OCSD-H is reported as a variant, not as the thesis OCSD.")
    for b in (V18, "gligen", "collage"):
        rows = [t for t in tt if t["family"] == "secondary" and t["b"] == b]
        won = [t["metric"] for t in rows if _sig_ok(t) and t["favours"] == FINAL]
        lost = [t["metric"] for t in rows if _sig_ok(t) and t["favours"] == b]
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
             "Protocol: docs/OCSD_H_PROTOCOL.md. 72 scenes x seeds 0/1; per-scene values averaged over seeds; means "
             "with 95% bootstrap CIs over scenes. Same OWLv2 evaluator as m4_study_v1 (thr 0.30, IoU 0.10). "
             "sketch_chamfer: lower is better.", "",
             f"Frozen arm from development: {sel.get('chosen')} (strength {sel.get('hp', {}).get('strength')}); "
             f"fallback rule used: {sel.get('fallback_rule_used')}.",
             f"M5(d) safety check on the paper run: {json.dumps(run_info.get('generation', {}).get('repair_actions', {}))}.",
             f"Recomposed v18 composites identical to the sealed v18 images: "
             f"{run_info.get('generation', {}).get('identical_to_sealed', '?')} of "
             f"{run_info.get('generation', {}).get('recomposed', '?')} (this run).", "",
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
        for arm in (FINAL, NOM3):
            for path in sorted((dirs.outputs / SPLIT / arm).glob("*.png")):
                z.write(path, f"images/{arm}/{path.name}", compress_type=ZIP_STORED)
        for name in ("locked.json", "SELECTION.md", "protocol.json"):
            if (root / name).exists():
                z.write(root / name, name)
        dev_sum = root / "dev" / "results" / "tables" / "dev_images.csv"
        if dev_sum.exists():
            z.write(dev_sum, "dev/dev_images.csv")
    bundle.with_suffix(".partial").replace(bundle)
    log(f"[ocsd-h] {dirs.results / 'summary.md'}\n[ocsd-h] results ZIP {bundle}")
    return dict(summary=str(dirs.results / "summary.md"), archive=str(bundle), sheets=len(key))


# ---------------------------------------------------------------------------------------------- main
def run_dev(drive_root, cfg, log=print) -> dict:
    root = Path(drive_root) / STUDY
    if (root / "locked.json").exists():
        return select(drive_root, log)
    m4_study.import_dev_scenes(drive_root, m4_study.load_protocol(), log=log)
    sp = dev_spec()
    dirs = xl_study.Dirs(drive_root, sp)
    folder, lib = dirs.root / "render", dirs.root / "shared_library_v18"
    receipts = render_v18(folder, lib, sp, log)
    place_v18(dirs, sp, folder)
    prepare_imports(drive_root, sp, log)
    info = run_arms(drive_root, sp, DEV_ARMS, cfg, folder, lib, receipts, log)
    atomic_json(dirs.results / "generation.json", m4_study._jsonable(info))
    score(drive_root, sp)
    df = xl_study.load_table(dirs, sp)
    (dirs.results / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(dirs.results / "tables" / "dev_images.csv", index=False)
    return select(drive_root, log)


def run_paper(drive_root, cfg, L, log=print) -> dict:
    sp = paper_spec()
    dirs = xl_study.Dirs(drive_root, sp)
    ident = m4_study.import_paper_scenes(drive_root, sp, log=log)
    missing = prepare_imports(drive_root, sp, log)
    if missing:
        log(f"[ocsd-h] WARNING: {len(missing)} earlier images not on Drive: {missing[:5]}")
    v18_root = Path(drive_root) / V18_STUDY
    folder, lib = v18_root / "render", v18_root / "shared_library_v18"
    receipts = render_v18(folder, lib, sp, log)
    gen = run_arms(drive_root, sp, frozen_arms(L), cfg, folder, lib, receipts, log)
    old = dirs.results / "run.json"
    if old.exists() and not gen.get("todo"):
        gen = json.loads(old.read_text()).get("generation", gen)
    info = dict(selection=L, generation=gen, scene_identity=ident, earlier_images_missing=len(missing))
    atomic_json(old, m4_study._jsonable(info))
    score(drive_root, sp)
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
        cfg = base_config(drive_root)
        frozen = dict(study=STUDY, code=head, protocol_sha256=file_hash(PROTOCOL_DOC),
                      dev=digest(dict(spec=dev_spec(), arms={a: h.to_dict() for a, h in DEV_ARMS.items()}, rule=RULE)),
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
