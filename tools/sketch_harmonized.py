"""OCSD v17: Sketch-faithful dual-pathway M2, clean optical-DoF M4 backdrop, and M5 layer verification."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from ocsd import method
from ocsd.config import OCSDConfig
from ocsd.provenance import atomic_json, digest, file_hash
from ocsd.sketch import Scene, bbox_of, mask_iou, sketch_to_control, square_crop
from tools import canonical_library as library
from tools import canonical_plate as plate
from tools import canonical_repair as repair
from tools import grounded_rank, peer_instance, routed_generation as core


POLICY = dict(
    version='ocsd-v17',
    obj_steps=20,
    bg_steps=25,
    width=512,
    height=512,
    obj_guidance=7.5,
    bg_guidance=7.0,
    sketch_margin=0.35,
    sketch_cn_scale=0.50,
    sketch_cn_end=0.45,
    canonical_policy=library.LOCK,
    detector_threshold=0.25,
    minimum_mask_pixels=50,
    max_area_fraction=0.52,
    max_edge_touch=0.20,
    max_box_fill=0.91,
    sketch_prompt=(
        'Product catalog photograph of {phrase}. One single complete {cls} centered in the frame, '
        'all parts fully visible, natural anatomy, plain light gray studio background, soft daylight.'
    ),
    sketch_negative=(
        'multiple subjects, cropped, cut off, disembodied head, floating head, wireframe, sketch lines, '
        'bars, cage, clutter, partial subject, occlusion, border, watermark, text, illustration, drawing, blurry, distorted'
    ),
    backdrop_prompt=(
        'Wide-angle realistic photograph of an open space in {bg}, unobstructed open foreground ground '
        'plane, distant natural background scenery and horizon depth, soft daylight, photorealistic.'
    ),
    backdrop_negative=(
        'people, animals, vehicles, foreground objects, foreground tree trunks, clutter, close-up, macro, '
        'solid flat color, blank wall, studio backdrop, collage, grid, frame, border, text, watermark, blurry'
    ),
)
POLICY_LOCK = digest(POLICY)


def seed_u32(tag: str, *parts) -> int:
    payload = json.dumps([tag, *parts], ensure_ascii=False, separators=(',', ':')).encode()
    return int.from_bytes(sha256(payload).digest()[:4], 'big')


def backdrop_seed(sid: str, proposal_seed: int) -> int:
    return seed_u32('ocsd-v17-sketch-harmonized-1', 'backdrop', sid, int(proposal_seed))


def sketch_seed(sid: str, slot: int, phrase: str, variant: int) -> int:
    if int(variant) == 0:
        return seed_u32('ocsd-v17', 'sketch_m2', sid, int(slot), phrase)
    return seed_u32('ocsd-v17', 'sketch_m2', sid, int(slot), phrase, int(variant))


def clean_bg_phrase(bg: str) -> str:
    s = (bg or '').strip()
    for prefix in ('in ', 'on ', 'at ', 'under ', 'near ', 'by '):
        if s.lower().startswith(prefix):
            s = s[len(prefix):].strip()
            break
    return s or 'an open natural outdoor landscape'


def apply_optical_dof(backdrop: np.ndarray) -> np.ndarray:
    """Natural f/2.8 camera depth-of-field: distant upper plane softly defocused, lower ground sharper."""
    h, _ = backdrop.shape[:2]
    far = cv2.GaussianBlur(backdrop.astype(np.float32), (0, 0), 3.2)
    near = cv2.GaussianBlur(backdrop.astype(np.float32), (0, 0), 1.0)
    grad = np.linspace(1.0, 0.22, h, dtype=np.float32)[:, None, None]
    return np.clip(np.rint(far * grad + near * (1.0 - grad)), 0, 255).astype(np.uint8)


def mask_is_truncated(mask: np.ndarray) -> bool:
    if not mask.any():
        return True
    total = mask.shape[0] * mask.shape[1]
    sides = (mask[:3, :].mean(), mask[-3:, :].mean(), mask[:, :3].mean(), mask[:, -3:].mean())
    if (mask.sum() > POLICY['max_area_fraction'] * total) or (max(sides) > POLICY['max_edge_touch']):
        return True
    x0, y0, x1, y1 = bbox_of(mask)
    box_area = max(1.0, (x1 - x0) * (y1 - y0))
    return bool((mask.sum() / box_area) > POLICY['max_box_fill'])


def erode_rim(mask: np.ndarray) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(mask.astype(np.uint8), k) > 0
    if eroded.sum() >= max(POLICY['minimum_mask_pixels'], int(0.65 * mask.sum())):
        return eroded
    return mask.astype(bool)


def extract_foreground(gdino, sam, rgb: np.ndarray, cls: str) -> Tuple[Optional[np.ndarray], dict]:
    dets = gdino(rgb, [cls], thr=POLICY['detector_threshold'])
    if not dets:
        return None, dict(box=None, score=0.0, mask_pixels=0, truncated=True)
    best = max(dets, key=lambda d: d['score'])
    box = [float(v) for v in best['box']]
    score = float(best['score'])
    raw_mask = peer_instance.segment(sam, rgb, box).astype(bool)
    area = int(raw_mask.sum())
    if area < POLICY['minimum_mask_pixels']:
        return None, dict(box=box, score=score, mask_pixels=area, truncated=True)
    trunc = mask_is_truncated(raw_mask)
    mask = erode_rim(raw_mask)
    area = int(mask.sum())
    rgba = np.dstack([rgb, np.uint8(mask) * 255])
    return rgba, dict(box=box, score=score, mask_pixels=area, truncated=trunc)


def draw_backdrop(eng, cfg: OCSDConfig, scene: Scene, proposal_seed: int) -> np.ndarray:
    bg_text = clean_bg_phrase(scene.bg)
    prompt = POLICY['backdrop_prompt'].format(bg=bg_text)
    classes = ', '.join(sorted({o.cls for o in scene.objects}))
    neg = f"{POLICY['backdrop_negative']}, {classes}"
    eng.lora(False)
    rgb = method.sample(
        eng, [prompt], [backdrop_seed(scene.sid, int(proposal_seed))],
        cfg.replace(guidance=POLICY['bg_guidance']),
        size=(POLICY['height'], POLICY['width']), steps=POLICY['bg_steps'], neg=neg,
    )[0]
    if str(eng.device).startswith('mps'):
        torch.mps.empty_cache()
    return rgb


def sketch_variant_for(proposal_seed: int) -> int:
    """Deterministic scene-level M2 bank (m2_per_seed=False), shared across backdrop proposals."""
    return 0


def draw_sketch_candidates(eng, cfg: OCSDConfig, scene: Scene, proposal_seed: int, batch_size: int = 4) -> List[np.ndarray]:
    """M2 sketch-guided object generation using early-stage ControlNet Scribble."""
    variant = sketch_variant_for(proposal_seed)
    is_mps = str(eng.device).startswith('mps')
    prompts, seeds, raw_controls = [], [], []
    for slot, obj in enumerate(scene.objects):
        sk_crop, _ = square_crop(obj.sketch, obj.box, POLICY['height'], margin=POLICY['sketch_margin'])
        prompts.append(POLICY['sketch_prompt'].format(phrase=obj.phrase, cls=obj.cls))
        seeds.append(sketch_seed(scene.sid, slot, obj.phrase, variant))
        raw_controls.append(sketch_to_control(sk_crop))
    step = 1 if is_mps else max(1, batch_size)
    eng.lora(False)
    outputs = []
    for i in range(0, len(prompts), step):
        ctrl = torch.cat([eng.control_tensor(c, 1) for c in raw_controls[i:i + step]], dim=0)
        imgs = method.sample(
            eng, prompts[i:i + step], seeds[i:i + step],
            cfg.replace(guidance=POLICY['obj_guidance']),
            control=ctrl, cn_scale=POLICY['sketch_cn_scale'],
            size=(POLICY['height'], POLICY['width']),
            steps=POLICY['obj_steps'], neg=POLICY['sketch_negative'],
            cn_end=POLICY['sketch_cn_end'],
        )
        del ctrl
        outputs.extend(list(imgs))
        if is_mps:
            torch.mps.empty_cache()
    return outputs


def load_canonical_cutouts(canon_cache: Path, cls: str, phrase: str) -> List[Tuple[np.ndarray, dict]]:
    """Read verified canonical cutouts from canonical_library cache and apply rim erosion + truncation check."""
    out = []
    for entry in library.read_entries(canon_cache, cls, phrase):
        path = Path(canon_cache) / entry['file']
        if file_hash(path) != entry['sha256']:
            raise ValueError(f'Changed canonical cutout: {path}')
        rgba = np.array(Image.open(path).convert('RGBA'))
        raw_m = rgba[:, :, 3] > 127
        trunc = mask_is_truncated(raw_m)
        er_m = erode_rim(raw_m)
        rgba = rgba.copy()
        rgba[:, :, 3] = np.uint8(er_m) * 255
        out.append((rgba, dict(index=int(entry['index']), score=float(entry['score'] or 0.0), truncated=trunc)))
    return out


def fit_visible_sketch(rgb: np.ndarray, mask: np.ndarray, target_box, sketch_mask: np.ndarray,
                       occluder_mask: np.ndarray, prefer_unflipped: bool = False) -> Optional[dict]:
    """Place foreground inside target_box maximizing sketch silhouette IoU and unoccluded visibility."""
    h, w = sketch_mask.shape
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = target_box
    left, top = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    right, bottom = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
    bw, bh = right - left, bottom - top
    if xs.size == 0 or bw <= 2 or bh <= 2:
        return None
    crop_s = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    base_rgb, base_m = rgb[crop_s], mask[crop_s].astype(np.uint8)
    best = None
    for flip in (False, True):
        c_rgb = base_rgb[:, ::-1] if flip else base_rgb
        c_m = base_m[:, ::-1] if flip else base_m
        s0 = min(bw / c_m.shape[1], bh / c_m.shape[0])
        for scale_mul in (1.0, 0.92):
            tw = max(1, min(bw, int(round(s0 * scale_mul * c_m.shape[1]))))
            th = max(1, min(bh, int(round(s0 * scale_mul * c_m.shape[0]))))
            resized_m = cv2.resize(c_m, (tw, th), interpolation=cv2.INTER_NEAREST) > 0
            area_m = max(1, int(resized_m.sum()))
            slack_x, slack_y = bw - tw, bh - th
            for ox in sorted({0, slack_x // 2, slack_x}):
                for oy in sorted({0, slack_y // 2, slack_y}):
                    full_m = np.zeros((h, w), bool)
                    full_m[top + oy:top + oy + th, left + ox:left + ox + tw] = resized_m
                    iou = mask_iou(full_m, sketch_mask)
                    vis_frac = float((full_m & ~occluder_mask).sum()) / area_m
                    score = 0.72 * iou + 0.28 * vis_frac - (0.03 if (prefer_unflipped and flip) else 0.0)
                    if best is None or score > best[0]:
                        best = (score, iou, vis_frac, flip, tw, th, left + ox, top + oy, c_rgb, c_m)
    _, iou, vis_frac, flip, tw, th, px, py, c_rgb, c_m = best
    a_f = c_m.astype(np.float32)
    rgba_src = np.dstack([c_rgb.astype(np.float32) * a_f[..., None], a_f])
    interp = cv2.INTER_AREA if tw < c_m.shape[1] else cv2.INTER_LINEAR
    resized = cv2.resize(rgba_src, (tw, th), interpolation=interp)
    resized = cv2.GaussianBlur(resized, (3, 3), 0.65, borderType=cv2.BORDER_CONSTANT)
    return dict(iou=float(iou), vis_frac=float(vis_frac), flip=bool(flip), x=px, y=py, w=tw, h=th, patch=resized)


def composite_layers(backdrop: np.ndarray, placements: Dict[int, Optional[dict]], order: Sequence[int]) -> np.ndarray:
    """Composite depth-ordered foregrounds with ambient ground contact shadows and subtle luma harmony."""
    canvas = backdrop.astype(np.float32).copy()
    h, w = canvas.shape[:2]
    occupied = np.zeros((h, w), bool)
    bg_luma = float(canvas.mean())

    for slot in order:
        p = placements.get(slot)
        if p is None:
            continue
        x, y, tw, th, patch = p['x'], p['y'], p['w'], p['h'], p['patch']
        alpha = patch[..., 3:4]
        fg_mask = patch[..., 3] > 0.15
        if not fg_mask.any():
            continue

        ys_fg, xs_fg = np.nonzero(fg_mask)
        foot_y = min(h - 1, y + int(ys_fg.max()))
        foot_x0, foot_x1 = x + int(xs_fg.min()), x + int(xs_fg.max())
        if foot_x1 > foot_x0 + 4 and foot_y < h - 2:
            sh_map = np.zeros((h, w), np.float32)
            cx = (foot_x0 + foot_x1) // 2
            rx = max(3, int(0.42 * (foot_x1 - foot_x0)))
            ry = max(2, min(6, int(0.06 * th) + 2))
            cv2.ellipse(sh_map, (cx, min(h - 1, foot_y + 1)), (rx, ry), 0, 0, 360, 1.0, -1)
            sh_map = cv2.GaussianBlur(sh_map, (0, 0), 3.0)
            sh_map[occupied] = 0.0
            canvas *= (1.0 - 0.13 * sh_map[..., None])

        unpremult = patch[..., :3] / np.maximum(alpha, 1e-4)
        obj_luma = float(unpremult[fg_mask].mean())
        if obj_luma > 10.0:
            ratio = np.clip(bg_luma / obj_luma, 0.93, 1.07)
            gain = 0.5 * (1.0 + ratio)
            premult_rgb = np.clip(patch[..., :3] * gain, 0.0, 255.0)
        else:
            premult_rgb = patch[..., :3]

        roi = canvas[y:y + th, x:x + tw]
        canvas[y:y + th, x:x + tw] = premult_rgb + roi * (1.0 - alpha)
        occupied[y:y + th, x:x + tw] |= fg_mask

    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def compose_and_verify(gdino, clip, scene: Scene, raw_backdrop: np.ndarray,
                       slot_cutouts: Sequence[Sequence[Tuple[str, int, np.ndarray, dict]]]) -> Tuple[np.ndarray, dict]:
    """M4 composition + M5 two-view GDINO & multi-class CLIP clean-layer swap verification."""
    backdrop = apply_optical_dof(raw_backdrop)
    margins = core._Margins(clip, scene)
    order = sorted(range(scene.n), key=lambda i: (scene.objects[i].box[3], i))
    occluders = {}
    for pos, slot in enumerate(order):
        occ = np.zeros(scene.sketch.shape[:2], bool)
        for closer in order[pos + 1:]:
            occ |= scene.objects[closer].mask.astype(bool)
        occluders[slot] = occ

    banks = []
    for slot, obj in enumerate(scene.objects):
        scored = []
        for kind, idx, rgba, meta in slot_cutouts[slot]:
            fit = fit_visible_sketch(
                rgba[:, :, :3], rgba[:, :, 3] > 127, obj.box, obj.mask,
                occluders[slot], prefer_unflipped=(kind == 'sketch'),
            )
            if fit is None:
                continue
            single = composite_layers(backdrop, {slot: fit}, [slot])
            cm = float(margins.score(single, obj))
            det_sc = float(meta.get('score') or 0.0)
            trunc = bool(meta.get('truncated', False))
            sk_bonus = 0.012 if (kind == 'sketch' and not trunc and cm > 0.008 and det_sc >= 0.55) else 0.0
            trunc_pen = 0.30 if trunc else 0.0
            rv = cm + 0.12 * fit['iou'] + 0.06 * det_sc + sk_bonus - trunc_pen
            scored.append(dict(
                kind=kind, index=int(idx), det_score=det_sc, truncated=trunc,
                clip_margin=cm, sketch_iou=fit['iou'], vis_frac=fit['vis_frac'],
                rank_val=rv, fit=fit,
            ))
        scored.sort(key=lambda r: r['rank_val'], reverse=True)
        banks.append(scored)

    choice = [0 for _ in range(scene.n)]
    placements = {i: (banks[i][0]['fit'] if banks[i] else None) for i in range(scene.n)}
    current = composite_layers(backdrop, placements, order)
    ev = grounded_rank.evidence(gdino, scene, current)
    rob, q = repair.strengths(ev)
    clips = [float(margins.score(current, o)) for o in scene.objects]
    best_obj = plate.objective(ev, clips)

    swaps = []
    priority = sorted(range(scene.n), key=lambda i: (bool(rob[i]), clips[i] + 0.25 * float(q[i]), i))
    for slot in priority:
        if len(banks[slot]) < 2 or (rob[slot] and clips[slot] > 0.025 and q[slot] > 0.58):
            continue
        best_alt = None
        for alt_k in range(1, min(3, len(banks[slot]))):
            tpl = dict(placements)
            tpl[slot] = banks[slot][alt_k]['fit']
            timg = composite_layers(backdrop, tpl, order)
            tev = grounded_rank.evidence(gdino, scene, timg)
            trob, tq = repair.strengths(tev)
            if not bool(trob[rob].all()):
                continue
            tclips = [float(margins.score(timg, o)) for o in scene.objects]
            tobj = plate.objective(tev, tclips)
            if tobj > best_obj:
                best_alt = (tobj, alt_k, tpl, timg, tev, trob, tq, tclips)
                best_obj = tobj
        if best_alt is not None:
            _, alt_k, placements, current, ev, rob, q, clips = best_alt
            choice[slot] = alt_k
            swaps.append(dict(slot=slot, kind=banks[slot][alt_k]['kind'], index=banks[slot][alt_k]['index']))

    chosen_meta = []
    for i in range(scene.n):
        if banks[i]:
            b = banks[i][choice[i]]
            chosen_meta.append({k: v for k, v in b.items() if k != 'fit'})
        else:
            chosen_meta.append(None)

    trace = dict(
        objective=list(best_obj),
        evidence=ev,
        clip_margins=clips,
        swaps=swaps,
        chosen=chosen_meta,
        sketch_guided_count=sum(1 for m in chosen_meta if m and m['kind'] == 'sketch'),
        mean_sketch_iou=float(np.mean([m['sketch_iou'] for m in chosen_meta if m])) if any(chosen_meta) else 0.0,
    )
    return current, trace


def choose_proposal(proposals: Dict[int, Tuple[np.ndarray, dict]], primary_seed: int) -> int:
    """Select the higher-ranked complete proposal using frozen two-view GDINO + CLIP objective; primary wins ties."""
    ordered = [primary_seed, *[k for k in proposals if k != primary_seed]]
    return max(ordered, key=lambda k: tuple(proposals[k][1]['objective']))
