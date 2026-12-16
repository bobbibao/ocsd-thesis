"""Web demo of the final OCSD (OCSD-G2) for the defense: draw a sketch, name the objects, get the scene image.

Two tabs (Gradio):
  1. "Tạo ảnh" (live): the full OCSD-G2 pipeline on a new sketch, with every stage shown as it finishes:
       M1  sketch -> objects (one colour per object, or separated black drawings), relations from the boxes
       M2  object images: sketch-guided object drafts + exemplar drafts, cut out (Grounding DINO + SAM)
       M4  objects fitted to their sketch boxes and composed on a generated background (v18 composition, best of 2)
       M3  identity tokens <o_i> learned on the placed objects
       M4/M5 redraw of the whole scene from noise with the thesis scene conditioning (alpha 0.2)
       M5(d) OPR-first check by Grounding DINO: retry with a new seed, local repair, then the OCSD-H fallback
     The steps call the same functions, configurations and constants as the 72-scene study (tools/g2_study.py,
     tools/g_study.py, tools/h_study.py, tools/v18_holdout.py); nothing is tuned for the demo.
  2. "Kết quả benchmark" (gallery): any of the 72 benchmark scenes x 2 seeds from the earlier runs on Drive, with the
     intermediate stages, the baselines and the per-image metrics. Needs no GPU work, so it is the safe fallback.

Every live result is cached on Drive (KLTN_OCSD/demo_g2/runs/<key>): the same sketch + text + seed returns at once.
"""
from __future__ import annotations

import gc
import glob
import hashlib
import json
import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SPLIT = "quickdraw"
ALPHA = 0.2                    # g2_study.ALPHA (the OCSD-G redraw, frozen in ocsd_g_v1)
RETRY_OFFSET = 1000            # g2_study.RETRY_OFFSET
REPAIR_SEED_OFFSET = 77        # g2_study.REPAIR_SEED_OFFSET
H_STRENGTH = 0.30              # OCSD-H pass frozen in ocsd_h_v1 (ocsd_h30), also the M5(d) repair pass
MAX_OBJECTS = 12
PALETTE = [(230, 25, 75), (0, 130, 200), (60, 180, 75), (245, 130, 48), (145, 30, 180), (70, 240, 240),
           (240, 50, 230), (128, 128, 0), (0, 128, 128), (170, 110, 40), (128, 0, 0), (0, 0, 128)]
# Stroke colours of the drawing canvas: each sits in its own hue bin of ocsd.sketch.decompose_by_color (12 bins of
# 15 OpenCV hue units), so every colour becomes one object. Black strokes form one more object.
BRUSH_COLORS = ["#d83600", "#0036d8", "#36d800", "#cc9900", "#a200d8", "#00a2d8", "#d800a2", "#00d8a2",
                "#99cc00", "#3600d8", "#d80036", "#000000"]
BASELINES = [("collage", "Collage"), ("gligen", "GLIGEN"), ("controlnet", "ControlNet"),
             ("t2i_adapter", "T2I-Adapter"), ("zhang2025", "Zhang 2025")]


# ---------------------------------------------------------------------------------------------- M1: sketch -> scene
def to_rgb_white(img) -> np.ndarray:
    """Gradio Sketchpad / ImageEditor value (dict or array, RGB or RGBA with a transparent canvas) -> RGB on white."""
    if isinstance(img, dict):
        comp = img.get("composite")
        if comp is None:
            layers = [l for l in (img.get("layers") or []) if l is not None]
            comp = img.get("background")
            for l in layers:
                comp = l if comp is None else _over(np.asarray(comp), np.asarray(l))
        img = comp
    if img is None:
        raise ValueError("Chưa có phác thảo. Hãy vẽ hoặc tải ảnh phác thảo lên.")
    a = np.asarray(img)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    if a.shape[2] == 4:
        al = a[..., 3:4].astype(np.float32) / 255.0
        a = a[..., :3].astype(np.float32) * al + 255.0 * (1 - al)
    return np.clip(a[..., :3], 0, 255).astype(np.uint8)


def _over(bottom, top):
    b = to_rgb_white(bottom).astype(np.float32)
    if top.ndim == 3 and top.shape[2] == 4:
        al = top[..., 3:4].astype(np.float32) / 255.0
        return np.clip(top[..., :3] * al + b * (1 - al), 0, 255).astype(np.uint8)
    return top


def parse_sketch(sketch) -> list:
    """Per-object sketches (black on white, 512 x 512), sorted left to right."""
    from ocsd.sketch import auto_decompose, bbox_of, decompose_by_color, normalize_sketch, square_resize, to_binary
    rgb = square_resize(to_rgb_white(sketch), 512)
    if not to_binary(rgb).any():
        raise ValueError("Phác thảo đang trống.")
    groups = decompose_by_color(rgb)
    if groups:
        parts = [normalize_sketch(g, 512) for g in groups]
    else:
        parts = auto_decompose(normalize_sketch(rgb, 512))
    parts = [p for p in parts if to_binary(p).sum() > 0]
    return sorted(parts, key=lambda p: bbox_of(to_binary(p))[0])


def sketch_key(rgb: np.ndarray) -> str:
    """Cache key of a drawing: its strokes and their colours at 128 px, so the same drawing redrawn by the canvas
    (anti-aliasing, PNG round trip) gets the same key."""
    import cv2
    from ocsd.sketch import square_resize
    small = cv2.resize(square_resize(rgb, 512), (128, 128), interpolation=cv2.INTER_AREA)
    q = (small // 64).astype(np.uint8)                   # 4 levels per channel: colour identity, not shading
    return hashlib.sha256(q.tobytes()).hexdigest()


def split_phrases(text: str) -> list:
    return [p.strip() for p in text.replace(";", ",").replace("\n", ",").split(",") if p.strip()]


def build_scene(sketch, phrases_text: str, bg: str, sid: str):
    from ocsd.sketch import (Scene, SceneObject, bbox_of, infer_relations, make_caption, mask_from_strokes,
                             to_binary)
    parts = parse_sketch(sketch)
    phrases = [p.lower() for p in split_phrases(phrases_text)]
    if len(parts) > MAX_OBJECTS:
        raise ValueError(f"Tìm thấy {len(parts)} vật thể; bản demo nhận tối đa {MAX_OBJECTS}.")
    if len(phrases) != len(parts):
        raise ValueError(f"Phác thảo có {len(parts)} vật thể (đánh số 1..{len(parts)} từ trái sang phải trong ảnh "
                         f"'M1'), nhưng có {len(phrases)} cụm từ. Hãy nhập đúng {len(parts)} cụm từ tiếng Anh, "
                         f"cách nhau bằng dấu phẩy, theo thứ tự từ trái sang phải.")
    objs = [SceneObject(cls=ph.split()[-1], phrase=ph, box=bbox_of(to_binary(p)), mask=mask_from_strokes(p), sketch=p)
            for p, ph in zip(parts, phrases)]
    sk = np.min(np.stack(parts), 0)
    bg = (bg or "").strip()
    return Scene(sid, sk, objs, bg, make_caption(phrases, bg), infer_relations([o.box for o in objs]),
                 dict(count_bin=str(len(objs)), complexity="user", source="demo"))


def overlay_objects(scene_or_parts) -> np.ndarray:
    """M1 view: the region m_i of every object in its colour, the sketch strokes on top, the object number."""
    import cv2
    from ocsd.sketch import bbox_of, mask_from_strokes, to_binary
    parts = [o.sketch for o in scene_or_parts.objects] if hasattr(scene_or_parts, "objects") else scene_or_parts
    out = np.full((512, 512, 3), 255, np.uint8)
    for i, p in enumerate(parts):
        m = mask_from_strokes(p)
        col = np.array(PALETTE[i % len(PALETTE)], np.float32)
        out[m] = (0.35 * col + 0.65 * out[m]).astype(np.uint8)
    for i, p in enumerate(parts):
        out[to_binary(p)] = PALETTE[i % len(PALETTE)]
    for i, p in enumerate(parts):
        x0, y0, x1, y1 = [int(v) for v in bbox_of(to_binary(p))]
        cv2.rectangle(out, (x0, y0), (x1, y1), PALETTE[i % len(PALETTE)], 2)
        cv2.putText(out, str(i + 1), (x0 + 3, max(y0 + 22, 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(out, str(i + 1), (x0 + 3, max(y0 + 22, 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out


def object_sheet(cutouts, size=512) -> np.ndarray:
    """M2 view: the object image chosen for every slot, on a light checker grid."""
    import cv2
    n = max(1, len(cutouts))
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    cell = size // cols
    sheet = np.full((rows * cell, cols * cell, 3), 245, np.uint8)
    for i, c in enumerate(cutouts):
        r, q = divmod(i, cols)
        tile = np.full((cell, cell, 3), 255, np.uint8)
        if c is not None:
            rgb, m = c
            ys, xs = np.nonzero(m)
            if len(xs):
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                crop, mc = rgb[y0:y1, x0:x1], m[y0:y1, x0:x1]
                s = (cell - 12) / max(crop.shape[:2])
                w, h = max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))
                crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
                mc = cv2.resize(mc.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                oy, ox = (cell - h) // 2, (cell - w) // 2
                reg = tile[oy:oy + h, ox:ox + w]
                reg[mc] = crop[mc]
        cv2.rectangle(tile, (0, 0), (cell - 1, cell - 1), PALETTE[i % len(PALETTE)], 3)
        cv2.putText(tile, str(i + 1), (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, PALETTE[i % len(PALETTE)], 2)
        sheet[r * cell:(r + 1) * cell, q * cell:(q + 1) * cell] = tile
    return cv2.resize(sheet, (size, int(size * rows / cols)), interpolation=cv2.INTER_AREA)


def draw_detections(img, scene, dets) -> np.ndarray:
    """Grounding DINO boxes that matched a requested object (green) and the sketch boxes of missing ones (red)."""
    import cv2
    from ocsd.matching import match_objects
    out = np.ascontiguousarray(img.copy())
    m = match_objects([(o.cls, o.box) for o in scene.objects], dets, 0.1)
    for i, (j, _) in enumerate(m):
        if j >= 0:
            x0, y0, x1, y1 = [int(v) for v in dets[j]["box"]]
            cv2.rectangle(out, (x0, y0), (x1, y1), (40, 220, 60), 2)
            cv2.putText(out, f"{i + 1} {scene.objects[i].cls}", (x0 + 3, max(y0 + 18, 18)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (40, 220, 60), 2)
        else:
            x0, y0, x1, y1 = [int(v) for v in scene.objects[i].box]
            cv2.rectangle(out, (x0, y0), (x1, y1), (230, 30, 30), 2)
            cv2.putText(out, f"{i + 1} {scene.objects[i].cls}?", (x0 + 3, max(y0 + 18, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 30, 30), 2)
    return out


# ---------------------------------------------------------------------------------------------- live pipeline
class G2Demo:
    """Models loaded once (SD 1.5 + ControlNet scribble, Grounding DINO, SAM, CLIP); one scene per call."""

    def __init__(self, drive_root: str, log=print):
        from tools import h_study, v18_holdout as vh
        self.drive = Path(drive_root)
        self.log = log
        self.cfg = h_study.base_config(drive_root)          # the thesis OCSD configuration (m4_study_v1/locked.json)
        _, self.cfg_v18, *_ = vh.load_plan()                 # the frozen v18 configuration (checks its files)
        self.home = self.drive / "demo_g2"
        self.lib = self.home / "library"                      # exemplar object drafts (own copy, never the study's)
        self.runs = self.home / "runs"
        self.study_libs = [Path(p) for p in sorted(glob.glob(str(self.drive / "*" / "shared_library_v18")))
                           + sorted(glob.glob(str(self.drive / "*" / "*" / "shared_library_v18")))]
        for d in (self.lib, self.runs):
            d.mkdir(parents=True, exist_ok=True)
        self.eng = self.vis = None
        self._check()

    def _check(self):
        from tools import g2_study
        assert g2_study.ALPHA == ALPHA and g2_study.RETRY_OFFSET == RETRY_OFFSET
        assert g2_study.REPAIR_SEED_OFFSET == REPAIR_SEED_OFFSET and abs(g2_study.REPAIR.strength - H_STRENGTH) < 1e-9
        lock = self.drive / g2_study.STUDY / "locked.json"
        if lock.exists():
            spec = json.loads(lock.read_text()).get("spec")
            if spec and spec != dict(retry=True, repair=True):
                raise ValueError(f"ocsd_g2_v1 froze {spec}; this demo runs retry + repair (g2_full)")

    def models(self):
        import torch
        from ocsd.engine import Engine
        from ocsd.vision import Vision
        hf = os.environ.get("HF_HOME")
        if self.eng is None:
            self.eng = Engine.from_pretrained("sd15", "cuda", True, load_adapter=False, cache_dir=hf)
        if self.vis is None:
            self.vis = Vision("cuda" if torch.cuda.is_available() else "cpu", cache_dir=hf)
        return self.eng, self.vis

    def warmup(self):
        eng, vis = self.models()
        _ = vis.gdino, vis.sam, vis.clip
        return eng, vis

    # -- library: reuse the exemplar drafts that the 72-scene run already made for the same (class, phrase)
    def _seed_library(self, requests):
        from tools import grounded_natural as gn
        for r in requests:
            base, _ = gn.exemplar_key_path(self.lib, r["cls"], r["norm_phrase"], r["index"])
            if base.with_suffix(".seg.json").exists():
                continue
            for lib in self.study_libs:
                src, _ = gn.exemplar_key_path(lib, r["cls"], r["norm_phrase"], r["index"])
                sfx = (".draw.json", ".rgb.png", ".seg.json", ".rgba.png")
                if all(src.with_suffix(x).exists() for x in sfx[:3]):
                    base.parent.mkdir(parents=True, exist_ok=True)
                    for x in sfx:
                        if src.with_suffix(x).exists():
                            shutil.copyfile(src.with_suffix(x), base.with_suffix(x))
                    break

    def run(self, sketch, phrases_text, bg, seed=0):
        """Generator of (stage name, payload dict). The last item is ("done", result dict)."""
        import torch
        from PIL import Image
        from ocsd.matching import consistency
        from ocsd.provenance import digest
        from tools import g2_study, g_study, grounded_natural as gn, ocsd_harmonize as oh
        from tools.ocsd_harmonize import HarmonizeParams as HP

        seed = int(seed)
        rgb = to_rgb_white(sketch)
        key = digest(dict(sketch=sketch_key(rgb),
                          phrases=split_phrases(phrases_text), bg=(bg or "").strip(), seed=seed, v="g2-demo-1"))[:16]
        sid = f"demo_{key}"
        rd = self.runs / sid
        timings, t_all = {}, time.time()
        sc = build_scene(rgb, phrases_text, bg, sid)
        yield "m1", dict(img=overlay_objects(sc), scene=sc)

        cached = rd / "result.json"
        if cached.exists():
            res = json.loads(cached.read_text())
            imgs = {k: np.array(Image.open(rd / f"{k}.png").convert("RGB")) for k in res["images"]}
            res["cached"] = True
            for k in ("m2", "m4", "redraw"):
                if k in imgs:
                    yield k, dict(img=imgs[k])
            yield "done", dict(res, images=imgs, scene=sc)
            return
        rd.mkdir(parents=True, exist_ok=True)
        eng, vis = self.models()
        eng.reset_identity()                                 # a clean SD 1.5 even if an earlier run stopped in M3
        cfg_v, cfg = self.cfg_v18, self.cfg

        # ---- M2: object drafts (sketch-guided + exemplars), backdrops, cut-outs  (tools/v18_holdout.render_stage)
        t = time.time()
        requests = gn.phrase_requests_for_scenes([sc])
        self._seed_library(requests)
        gn.generate_exemplars(self.lib, requests, eng, cfg_v)
        p_seeds = (seed, seed + 2)
        backdrops = {p: gn.draw_backdrop(eng, cfg_v, sc, p) for p in p_seeds}
        drafts = {0: gn.draw_sketch_candidates(eng, cfg_v, sc, variant=0, batch_size=4)}
        gn.segment_exemplars(self.lib, requests, vis.gdino, vis.sam)
        cut_meta = {}
        for slot, obj in enumerate(sc.objects):
            rgba, info = gn.extract_foreground(vis.gdino, vis.sam, drafts[0][slot], obj.cls)
            cut_meta[(0, slot)] = (rgba, info)
        retry = [s for s in range(sc.n) if cut_meta[(0, s)][1].get("truncated", True)
                 or float(cut_meta[(0, s)][1].get("score") or 0.0) < 0.42]
        if retry:
            drafts[1] = gn.draw_sketch_candidates(eng, cfg_v, sc, variant=1, slots=retry, batch_size=4)
            for slot in retry:
                cut_meta[(1, slot)] = gn.extract_foreground(vis.gdino, vis.sam, drafts[1][slot], sc.objects[slot].cls)
        phrase_counts = {}
        for o in sc.objects:
            k = (o.cls, gn.normalize_subject_phrase(o.cls, o.phrase))
            phrase_counts[k] = phrase_counts.get(k, 0) + 1
        slot_cutouts = []
        for slot, obj in enumerate(sc.objects):
            cands = []
            for variant in (0, 1):
                if (variant, slot) in cut_meta and cut_meta[(variant, slot)][0] is not None:
                    rgba, info = cut_meta[(variant, slot)]
                    cands.append(("sketch", variant, rgba, dict(sid=sid, variant=variant, slot=slot,
                                                                 rgba_sha256="demo", **info)))
            k = (obj.cls, gn.normalize_subject_phrase(obj.cls, obj.phrase))
            for rgba, c_meta in gn.load_exemplar_cutouts(self.lib, obj.cls, obj.phrase, phrase_counts[k]):
                cands.append(("canonical", int(c_meta["index"]), rgba, c_meta))
            slot_cutouts.append(cands)
        if any(not c for c in slot_cutouts):
            bad = [sc.objects[i].phrase for i, c in enumerate(slot_cutouts) if not c]
            raise RuntimeError("Không tách được vật thể: " + ", ".join(bad) + ". Thử seed khác hoặc cụm từ khác.")
        timings["m2_s"] = time.time() - t

        # ---- M4 composition + M5 verification, two backdrops, the better kept (v18), with the layers (h_study)
        t = time.time()
        proposals, layers = {}, {}
        for p in p_seeds:
            img, trace, lay = oh.compose_with_layers(vis.gdino, vis.clip, sc, backdrops[p], slot_cutouts)
            proposals[p], layers[p] = (img, trace), lay
        win = gn.choose_proposal(proposals, seed)
        composite, trace = proposals[win]
        lay = layers[win]
        placed = oh.visible_masks(lay["placements"], lay["order"], sc.n, composite.shape[:2])
        chosen = oh.chosen_cutouts(trace, slot_cutouts, lay["placements"])
        m2_img = object_sheet(chosen)
        yield "m2", dict(img=m2_img)
        yield "m4", dict(img=composite)
        timings["m4_compose_s"] = time.time() - t
        if torch.cuda.get_device_properties(0).total_memory < 30e9:
            vis.unload("sam")                                  # room for M3 on 24 GB cards (reloaded next time)

        # ---- M3 identity tokens on the placed objects
        t = time.time()
        m3 = {}
        tokens = oh.learn_identity_on_cutouts(eng, sc, chosen, cfg, seed, m3)
        timings["m3_s"] = time.time() - t

        # ---- M4/M5 redraw from noise (OCSD-G), then the OPR-first M5(d) cascade (OCSD-G2, g2_full)
        t = time.time()
        rob_c, _ = oh.robust_slots(vis.gdino, sc, composite)
        need = int(rob_c.sum())
        red = g_study.generate_scene(eng, sc, composite, placed, cfg.replace(alpha=ALPHA), seed, tokens)
        yield "redraw", dict(img=red)
        img = red
        rob, ev = oh.robust_slots(vis.gdino, sc, img)
        path, stages = ["redraw"], dict(m1=overlay_objects(sc), m2=m2_img, m4=composite, redraw=red)
        if rob.sum() < need:
            alt = g_study.generate_scene(eng, sc, composite, placed, cfg.replace(alpha=ALPHA), seed + RETRY_OFFSET,
                                         tokens)
            stages["retry"] = alt
            a_rob, a_ev = oh.robust_slots(vis.gdino, sc, alt)
            if g2_study._key(a_rob, a_ev) > g2_study._key(rob, ev):
                img, rob, ev = alt, a_rob, a_ev
                path.append("retry")
            else:
                path.append("retry_rejected")
        if rob.sum() < need:
            lost = [int(i) for i in np.nonzero(rob_c & ~rob)[0]] or [int(i) for i in np.nonzero(~rob)[0]]
            rep = oh.diffusion_pass(eng, sc, g2_study.paste_lost(img, composite, placed, lost), placed, cfg,
                                    HP(strength=H_STRENGTH), seed + REPAIR_SEED_OFFSET, tokens)
            stages["repair"] = rep
            r_rob, r_ev = oh.robust_slots(vis.gdino, sc, rep)
            if g2_study._key(r_rob, r_ev) > g2_study._key(rob, ev):
                img, rob, ev = rep, r_rob, r_ev
                path.append("repair")
            else:
                path.append("repair_rejected")
        if rob.sum() < need:
            img, _ = oh.harmonize(eng, vis.gdino, sc, composite, placed, cfg, HP(strength=H_STRENGTH), seed, tokens)
            stages["fallback"] = img
            path.append("fallback")
        eng.reset_identity()
        timings["m5_s"] = time.time() - t
        timings["total_s"] = time.time() - t_all

        dets = vis.gdino(img, sorted({o.cls for o in sc.objects}))
        c = consistency(sc, dets)
        stages["final"] = img
        stages["check"] = draw_detections(img, sc, dets)
        res = dict(sid=sid, seed=seed, caption=sc.caption, phrases=[o.phrase for o in sc.objects], path=path,
                   robust_composite=need, opr=float(c["opr"]), miou=float(c["miou"]),
                   ra=None if np.isnan(c["ra"]) else float(c["ra"]), n_in=int(c["n_in"]),
                   n_found=int(c["n_preserved"]), missing=list(c["missing"]), timings=timings,
                   m3_loss=m3.get("loss"), images=list(stages))
        for k, v in stages.items():
            Image.fromarray(v).save(rd / f"{k}.png")
        (rd / "result.json").write_text(json.dumps(_jsonable(res), indent=1))
        gc.collect()
        torch.cuda.empty_cache()
        yield "done", dict(res, images=stages, scene=sc, cached=False)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


PATH_VI = {"redraw": "vẽ lại toàn cảnh (M4/M5) giữ đủ vật thể",
           "retry": "vẽ lại lần 2 với seed mới",
           "retry_rejected": "vẽ lại lần 2 không tốt hơn",
           "repair": "sửa cục bộ vật thể bị mất",
           "repair_rejected": "sửa cục bộ không tốt hơn",
           "fallback": "dùng ảnh ghép cảnh đã hài hòa (dự phòng cuối)"}


def report_md(res) -> str:
    ra = "–" if res.get("ra") is None else f"{100 * res['ra']:.0f}%"
    lines = [f"**Câu mô tả:** {res['caption']}",
             f"**Vật thể tìm thấy (Grounding DINO):** {res['n_found']}/{res['n_in']} | **OPR** {100 * res['opr']:.0f}% "
             f"| **mIoU** {res['miou']:.2f} | **Đúng tương quan (RA)** {ra}"]
    if res.get("missing"):
        lines.append("**Thiếu:** " + ", ".join(res["missing"]))
    lines.append("**Đường đi M5(d):** " + " → ".join(PATH_VI.get(p, p) for p in res["path"]))
    tm = res.get("timings") or {}
    if res.get("cached"):
        lines.append("_Kết quả đã lưu từ lần chạy trước với cùng phác thảo, câu mô tả và seed._")
    elif tm:
        lines.append("**Thời gian:** " + ", ".join(f"{k.replace('_s', '')} {v:.0f}s" for k, v in tm.items()))
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------------------------- benchmark gallery
class Gallery:
    """The 72 paper scenes x 2 seeds from the Drive folders of the earlier runs (no generation)."""

    def __init__(self, drive_root: str):
        from tools import g2_study
        self.drive = Path(drive_root)
        sp = g2_study.paper_spec()
        self.scene_root = ROOT / sp["scene_assets"] / SPLIT
        if not self.scene_root.exists() or not any(self.scene_root.iterdir()):
            from ocsd import xl_study
            xl_study.import_scenes(sp, drive_root)
        self.scenes = list(sp["scenes"])
        self.out = {
            "ocsd_g2": self.drive / "ocsd_g2_v1/paper/outputs" / SPLIT / "ocsd_g2",
            "ocsd_g_raw": self.drive / "ocsd_g_v1/paper/outputs" / SPLIT / "ocsd_g_raw",
            "ocsd_h": self.drive / "ocsd_h_v1/paper/outputs" / SPLIT / "ocsd_h",
            "layers": self.drive / "ocsd_h_v1/paper/layers",
        }
        m4 = self.drive / "m4_study_v1/paper/outputs" / SPLIT
        for arm, _ in BASELINES:
            self.out[arm] = m4 / arm
        self.metrics = self._metrics()

    def _metrics(self):
        import pandas as pd
        for p in [self.drive / "ocsd_g2_v1/paper/results/tables/per_image.csv",
                  *glob.glob(str(self.drive / "ocsd_g2_v1/paper/results/**/per_image.csv"), recursive=True)]:
            if Path(p).exists():
                try:
                    return pd.read_csv(p)
                except Exception:
                    pass
        return None

    def choices(self):
        out = []
        for sid in self.scenes:
            try:
                meta = json.loads((self.scene_root / sid / "scene.json").read_text())
                n = len(meta["objects"])
                out.append((f"{sid}  ({n} vật thể) – {meta['caption'][:70]}", sid))
            except OSError:
                out.append((sid, sid))
        return out

    def _png(self, arm, sid, seed):
        p = self.out[arm] / f"{sid}_s{seed}.png"
        from PIL import Image
        return np.array(Image.open(p).convert("RGB")) if p.exists() else None

    def show(self, sid, seed):
        from ocsd.data import load_scene
        sc = load_scene(str(self.scene_root / sid))
        seed = int(seed)
        m2 = m4 = None
        lp = self.out["layers"] / f"{sid}_s{seed}.npz"
        if lp.exists():
            from tools import h_study
            composite, placed, cut, _ = h_study.load_layers(lp)
            m4, m2 = composite, object_sheet(cut)
        final = self._png("ocsd_g2", sid, seed)
        meta_p = self.out["ocsd_g2"] / f"{sid}_s{seed}.json"
        path = json.loads(meta_p.read_text()).get("path", []) if meta_p.exists() else []
        md = [f"**Câu mô tả:** {sc.caption}", "**Vật thể:** " + ", ".join(f"{i + 1}. {o.phrase}"
                                                                         for i, o in enumerate(sc.objects))]
        if self.metrics is not None:
            df = self.metrics
            r = df[(df["sid"] == sid) & (df["seed"] == seed)]

            def row(method, label):
                q = r[r["method"] == method]
                if q.empty:
                    return None
                q = q.iloc[0]
                ra = "–" if str(q.get("ra")) == "nan" else f"{100 * float(q['ra']):.0f}%"
                return f"| {label} | {100 * float(q['opr']):.0f}% | {float(q['miou']):.2f} | {ra} | " \
                       f"{float(q['pickscore']):.2f} |"
            rows = [x for x in [row("ocsd_g2", "**OCSD**")] + [row(a, l) for a, l in BASELINES] if x]
            if rows:
                md.append("Chấm bằng OWLv2 (bộ đánh giá độc lập):\n\n| Phương pháp | OPR | mIoU | RA | PickScore |\n"
                          "|---|---|---|---|---|\n" + "\n".join(rows))
        if path:
            md.append("**Đường đi M5(d):** " + " → ".join(PATH_VI.get(p, p) for p in path))
        base = [(self._png(a, sid, seed), l) for a, l in BASELINES]
        base = [(im, l) for im, l in base if im is not None]
        return (overlay_objects(sc), m2, m4, self._png("ocsd_g_raw", sid, seed), final, base, "\n\n".join(md))


# ---------------------------------------------------------------------------------------------- UI
def decode_data_url(url: str) -> np.ndarray:
    import base64
    import io
    from PIL import Image
    if not url or "," not in url:
        raise ValueError("Chưa có phác thảo. Hãy vẽ trên bảng vẽ hoặc tải ảnh phác thảo lên.")
    raw = base64.b64decode(url.split(",", 1)[1])
    return np.array(Image.open(io.BytesIO(raw)).convert("RGBA"))


def encode_data_url(rgb: np.ndarray) -> str:
    import base64
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def colour_sketch(scene) -> np.ndarray:
    """A benchmark scene drawn like a user would on the canvas: every object in its own canvas colour."""
    from ocsd.sketch import to_binary
    out = np.full(scene.sketch.shape[:2] + (3,), 255, np.uint8)
    for i, o in enumerate(scene.objects):
        h = BRUSH_COLORS[i % (len(BRUSH_COLORS) - 1)].lstrip("#")
        out[to_binary(o.sketch)] = tuple(int(h[k:k + 2], 16) for k in (0, 2, 4))
    return out


def example_inputs(sc):
    """(coloured sketch, phrases in the order M1 will number the objects, background) of a benchmark scene."""
    import cv2
    from ocsd.sketch import to_binary
    img = colour_sketch(sc)
    parts = parse_sketch(img)                             # one part per colour, left to right
    col = [np.array([int(BRUSH_COLORS[i % (len(BRUSH_COLORS) - 1)][k:k + 2], 16) for k in (1, 3, 5)])
           for i in range(sc.n)]
    order = []
    for p in parts:                                       # which object's colour fills this part
        big = cv2.resize(to_binary(p).astype(np.uint8), img.shape[1::-1]) > 0
        px = img[big].astype(int)
        order.append(int(np.argmax([np.sum(np.abs(px - c).sum(1) < 60) for c in col])))
    if sorted(order) == list(range(sc.n)):
        phrases = [sc.objects[i].phrase for i in order]
    else:
        phrases = [o.phrase for o in sorted(sc.objects, key=lambda o: o.box[0])]
    return img, ", ".join(phrases), sc.bg


def prepare(drive_root: str, sids, seeds=(0,), demo: "G2Demo | None" = None, log=print):
    """Run the live pipeline in advance on benchmark sketches (cached on Drive, so the demo shows them at once)."""
    from ocsd.data import load_scene
    gal = Gallery(drive_root)
    demo = demo or G2Demo(drive_root)
    for sid in sids:
        img, phrases, bg = example_inputs(load_scene(str(gal.scene_root / sid)))
        for seed in seeds:
            t = time.time()
            for name, pay in demo.run(img, phrases, bg, seed):
                if name == "done":
                    log(f"{sid} seed {seed}: OPR {pay['opr']:.2f}, path {pay['path']}, "
                        f"{'cached' if pay.get('cached') else f'{time.time() - t:.0f}s'}")
    return demo


CSS = """
#title {text-align:center}
#title h1 {margin-bottom: 4px}
footer {display:none !important}
#ocsd-pad {display:flex; flex-direction:column; align-items:center; gap:8px}
#ocsd-canvas {width:100%; max-width:512px; aspect-ratio:1/1; border:2px solid #9db3d6; border-radius:8px;
              background:#fff; touch-action:none; cursor:crosshair}
.ocsd-bar {display:flex; flex-wrap:wrap; gap:6px; align-items:center; justify-content:center}
.ocsd-sw {width:28px; height:28px; border-radius:50%; border:3px solid #fff; box-shadow:0 0 0 1px #888; cursor:pointer}
.ocsd-sw.on {box-shadow:0 0 0 3px #222}
.ocsd-btn {padding:4px 10px; border:1px solid #9db3d6; border-radius:6px; background:#f3f7ff; cursor:pointer;
           font-size:14px}
"""

PAD_HTML = """
<div id="ocsd-pad">
  <div class="ocsd-bar" id="ocsd-colors"></div>
  <canvas id="ocsd-canvas" width="512" height="512"></canvas>
  <div class="ocsd-bar">
    <span>Nét:</span>
    <input type="range" id="ocsd-size" min="2" max="14" value="5" style="width:110px">
    <button class="ocsd-btn" id="ocsd-undo" type="button">↶ Hoàn tác</button>
    <button class="ocsd-btn" id="ocsd-clear" type="button">✕ Xóa hết</button>
    <label class="ocsd-btn">⬆ Tải ảnh phác thảo<input type="file" id="ocsd-file" accept="image/*" hidden></label>
  </div>
</div>
"""

PAD_JS = """
(() => {
  const COLORS = %s;
  function init() {
    const cv = document.getElementById('ocsd-canvas');
    if (!cv || cv.dataset.ready) return !!cv;
    cv.dataset.ready = '1';
    const ctx = cv.getContext('2d');
    const white = () => { ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, cv.width, cv.height); };
    white();
    let colour = COLORS[0], drawing = false, last = null, history = [];
    const bar = document.getElementById('ocsd-colors');
    COLORS.forEach((c, i) => {
      const b = document.createElement('div');
      b.className = 'ocsd-sw' + (i === 0 ? ' on' : '');
      b.style.background = c; b.title = c === '#000000' ? 'đen' : 'màu ' + (i + 1);
      b.onclick = () => { colour = c; bar.querySelectorAll('.ocsd-sw').forEach(x => x.classList.remove('on'));
                          b.classList.add('on'); };
      bar.appendChild(b);
    });
    const pos = e => { const r = cv.getBoundingClientRect();
      return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]; };
    const save = () => { history.push(ctx.getImageData(0, 0, cv.width, cv.height)); if (history.length > 40) history.shift(); };
    cv.addEventListener('pointerdown', e => { save(); drawing = true; last = pos(e); cv.setPointerCapture(e.pointerId);
      ctx.beginPath(); ctx.fillStyle = colour;
      ctx.arc(last[0], last[1], document.getElementById('ocsd-size').value / 2, 0, 2 * Math.PI); ctx.fill(); });
    cv.addEventListener('pointermove', e => { if (!drawing) return; const p = pos(e);
      ctx.strokeStyle = colour; ctx.lineWidth = document.getElementById('ocsd-size').value; ctx.lineCap = 'round';
      ctx.lineJoin = 'round'; ctx.beginPath(); ctx.moveTo(last[0], last[1]); ctx.lineTo(p[0], p[1]); ctx.stroke();
      last = p; });
    const stop = () => { drawing = false; };
    cv.addEventListener('pointerup', stop); cv.addEventListener('pointerleave', stop);
    document.getElementById('ocsd-undo').onclick = () => { if (history.length) ctx.putImageData(history.pop(), 0, 0); };
    document.getElementById('ocsd-clear').onclick = () => { save(); white(); };
    const put = src => { const im = new Image(); im.onload = () => { save(); white();
        const s = Math.min(cv.width / im.width, cv.height / im.height), w = im.width * s, h = im.height * s;
        ctx.drawImage(im, (cv.width - w) / 2, (cv.height - h) / 2, w, h); }; im.src = src; };
    document.getElementById('ocsd-file').onchange = ev => { const f = ev.target.files[0]; if (!f) return;
      const rd = new FileReader(); rd.onload = () => put(rd.result); rd.readAsDataURL(f); ev.target.value = ''; };
    window.ocsdGet = () => cv.toDataURL('image/png');
    window.ocsdPut = put;
    return true;
  }
  if (!init()) { const t = setInterval(() => { if (init()) clearInterval(t); }, 300); }
})();
""" % json.dumps(BRUSH_COLORS)

INTRO = """
<div id="title">
<h1>OCSD – Tạo ảnh từ bản phác thảo và câu mô tả</h1>
<p>Khóa luận tốt nghiệp ngành Khoa học Máy tính – Lê Hoàng Bảo (21090331), Thái Bá Cường (21050681)
– GVHD: TS. Nguyễn Thanh Chuyên</p>
</div>
"""

HOWTO = """
**Cách dùng:** (1) vẽ **mỗi vật thể một màu** (hoặc nạp một phác thảo mẫu) → (2) bấm **Phân tích phác thảo** để xem
các vật thể được đánh số từ trái sang phải → (3) nhập **một cụm từ tiếng Anh cho mỗi vật thể** theo đúng thứ tự, cách nhau
bằng dấu phẩy, và bối cảnh → (4) **Tạo ảnh**. Một ảnh mất khoảng 2–6 phút trên GPU; các bước hiện dần khi xong.
"""


def build_ui(drive_root: str, demo: "G2Demo | None" = None, gallery: "Gallery | None" = None):
    """Returns (app, launch kwargs). The drawing canvas is plain HTML/JS (head script), read with canvas.toDataURL."""
    import gradio as gr
    BTN = ["fullscreen", "download"]

    def analyse(url):
        try:
            parts = parse_sketch(decode_data_url(url))
            return overlay_objects(parts), (f"✅ Tìm thấy **{len(parts)} vật thể** (đánh số 1–{len(parts)} từ trái sang "
                                            f"phải). Hãy nhập đúng {len(parts)} cụm từ theo thứ tự đó.")
        except Exception as exc:
            return None, f"⚠️ {exc}"

    def generate(url, phrases, bg, seed):
        cur = dict(m1=None, m2=None, m4=None, redraw=None, final=None, check=None)
        order = ("m1", "m2", "m4", "redraw", "final", "check")
        if demo is None:
            yield (*[None] * 6, "⚠️ Chưa nạp mô hình: chạy notebook với LIVE = True.")
            return
        msgs = {"m1": "M1 xong. Đang tạo ảnh từng vật thể (M2)…",
                "m2": "M2 xong. Đang ghép cảnh theo phác thảo (M4)…",
                "m4": "Đã ghép cảnh. Đang học định danh (M3) và vẽ lại toàn cảnh (M4/M5)…",
                "redraw": "Đã vẽ lại. Đang kiểm tra đủ vật thể (M5(d))…"}
        try:
            sketch = decode_data_url(url)
            for name, pay in demo.run(sketch, phrases, bg, seed):
                if name == "done":
                    cur.update(final=pay["images"].get("final"), check=pay["images"].get("check"))
                    yield (*[cur[k] for k in order], report_md(pay))
                else:
                    cur[name] = pay["img"]
                    yield (*[cur[k] for k in order], f"⏳ {msgs.get(name, name)}")
        except Exception as exc:
            traceback.print_exc()
            yield (*[cur[k] for k in order], f"⚠️ Lỗi: {exc}")

    examples = []
    if gallery is not None:
        examples = gallery.choices()

    def load_example(sid):
        from ocsd.data import load_scene
        img, phrases, bg = example_inputs(load_scene(str(gallery.scene_root / sid)))
        return encode_data_url(img), phrases, bg

    theme = gr.themes.Soft(primary_hue="blue")
    with gr.Blocks(title="OCSD demo") as ui:
        gr.HTML(INTRO)
        with gr.Tab("Tạo ảnh (trực tiếp)"):
            gr.Markdown(HOWTO)
            with gr.Row():
                with gr.Column(scale=5):
                    gr.HTML(PAD_HTML)
                    url = gr.Textbox(visible=False)
                    if examples:
                        with gr.Row():
                            ex = gr.Dropdown(examples, value=examples[0][1], label="Phác thảo mẫu (benchmark)", scale=4)
                            b_ex = gr.Button("Nạp mẫu", scale=1)
                    b_an = gr.Button("1. Phân tích phác thảo (M1)")
                    ph = gr.Textbox(label="Vật thể: một cụm từ tiếng Anh cho mỗi vật thể, từ trái sang phải",
                                    value="brown horse, white sheep")
                    bg = gr.Textbox(label="Bối cảnh (tiếng Anh)", value="on a green farm at sunset")
                    seed = gr.Number(value=0, label="Seed", precision=0)
                    b_go = gr.Button("2. Tạo ảnh (OCSD)", variant="primary", size="lg")
                with gr.Column(scale=7):
                    with gr.Row():
                        o_fi = gr.Image(label="KẾT QUẢ OCSD", height=430, scale=3, buttons=BTN)
                        with gr.Column(scale=2):
                            o_ck = gr.Image(label="M5(d) Kiểm tra vật thể", height=200, buttons=BTN)
                            o_m1 = gr.Image(label="M1 Tiền xử lý", height=200, buttons=BTN)
                    with gr.Row():
                        o_m2 = gr.Image(label="M2 Ảnh từng vật thể", height=210, buttons=BTN)
                        o_m4 = gr.Image(label="M4 Ghép cảnh", height=210, buttons=BTN)
                        o_rd = gr.Image(label="M3 + M4/M5 Vẽ lại", height=210, buttons=BTN)
                    rep = gr.Markdown()
            get_js = "(u, ...rest) => [window.ocsdGet ? window.ocsdGet() : '', ...rest]"
            b_an.click(analyse, [url], [o_m1, rep], js=get_js)
            b_go.click(generate, [url, ph, bg, seed], [o_m1, o_m2, o_m4, o_rd, o_fi, o_ck, rep], js=get_js)
            if examples:
                b_ex.click(load_example, [ex], [url, ph, bg]).then(
                    None, [url], None, js="(u) => { if (window.ocsdPut && u) window.ocsdPut(u); }")
        with gr.Tab("Kết quả trên benchmark (72 cảnh)"):
            if gallery is None:
                gr.Markdown("Không đọc được kết quả benchmark trên Drive.")
            else:
                with gr.Row():
                    g_sid = gr.Dropdown(examples, value=("qd_8p_complex_007" if any(v == "qd_8p_complex_007"
                                                                                for _, v in examples)
                                                         else examples[0][1]), label="Cảnh", scale=4)
                    g_seed = gr.Radio([0, 1], value=1, label="Seed", scale=1)
                with gr.Row():
                    g_m1 = gr.Image(label="M1 Phác thảo", height=240, buttons=BTN)
                    g_m2 = gr.Image(label="M2 Vật thể", height=240, buttons=BTN)
                    g_m4 = gr.Image(label="M4 Ghép cảnh", height=240, buttons=BTN)
                    g_rd = gr.Image(label="M4/M5 Vẽ lại", height=240, buttons=BTN)
                    g_fi = gr.Image(label="KẾT QUẢ OCSD", height=240, buttons=BTN)
                g_md = gr.Markdown()
                g_base = gr.Gallery(label="Phương pháp so sánh (cùng phác thảo, cùng seed)", columns=5, height=280)

                def show(sid, s):
                    try:
                        a, b, c, d, e, base, md = gallery.show(sid, s)
                        return a, b, c, d, e, md, base
                    except Exception as exc:
                        traceback.print_exc()
                        return None, None, None, None, None, f"⚠️ {exc}", []
                outs = [g_m1, g_m2, g_m4, g_rd, g_fi, g_md, g_base]
                g_sid.change(show, [g_sid, g_seed], outs)
                g_seed.change(show, [g_sid, g_seed], outs)
                ui.load(show, [g_sid, g_seed], outs)
        with gr.Tab("Giới thiệu phương pháp"):
            gr.Markdown(ABOUT)
    ui.queue(default_concurrency_limit=1)
    return ui, dict(theme=theme, css=CSS, head=f"<script>{PAD_JS}</script>")


ABOUT = """
### OCSD gồm năm mô-đun

| Mô-đun | Việc làm |
|---|---|
| **M1 – Tiền xử lý** | Tách bản phác thảo thành từng vật thể, lấy hộp bao, vùng (mặt nạ) và tương quan trái/phải/trên/dưới. |
| **M2 – Tạo ảnh cấp vật thể** | Tạo ảnh riêng cho từng vật thể theo nét phác thảo (ControlNet) và theo câu mô tả, tách nền bằng Grounding DINO + SAM. |
| **M3 – Học định danh** | Học token định danh ⟨o_i⟩ cho mỗi vật thể để giữ đúng hình dáng, màu sắc khi vẽ lại. |
| **M4 – Tổng hợp cảnh** | Đặt các vật thể vào đúng vị trí, kích thước của phác thảo trên nền, rồi vẽ lại toàn cảnh bằng khuếch tán. |
| **M5 – Điều kiện hóa và kiểm tra** | Chú ý theo vùng, năng lượng giữ vật thể, và bước kiểm tra cuối M5(d): đếm vật thể bằng Grounding DINO; thiếu thì vẽ lại với seed mới, sửa cục bộ, cuối cùng mới dùng ảnh ghép đã hài hòa. |

Nhánh xử lý vật thể: M2, M3. Nhánh xử lý cảnh: M4, M5. Mô hình nền: Stable Diffusion 1.5.

**Kết quả trên 72 cảnh (2 seed, chấm bằng OWLv2):** OPR 0.915, mIoU 0.617, RA 0.796, PickScore 21.81.
"""


def launch(drive_root: str, live: bool = True, share: bool = True, warmup: bool = True, demo=None, debug=True):
    """Build the app and serve it (public link printed). debug=True keeps the cell running and shows errors."""
    gallery = None
    try:
        gallery = Gallery(drive_root)
    except Exception:
        traceback.print_exc()
        print("Benchmark tab disabled (see the error above).")
    if live and demo is None:
        demo = G2Demo(drive_root)
    if live and warmup:
        t = time.time()
        demo.warmup()
        print(f"Models loaded in {time.time() - t:.0f}s")
    ui, kw = build_ui(drive_root, demo, gallery)
    ui.launch(share=share, debug=debug, **kw)
    return ui
