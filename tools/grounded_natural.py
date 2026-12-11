"""OCSD v18: Horizon-grounded natural backdrop, full-body de-zoomed M2, spoke-hole keying, chromatic harmony, and zero-clone M5."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from ocsd import method
from ocsd.config import OCSDConfig
from ocsd.provenance import atomic_json, digest, file_hash
from ocsd.sketch import Scene, bbox_of, mask_iou, sketch_to_control, square_crop
from tools import canonical_plate as plate
from tools import canonical_repair as repair
from tools import grounded_rank, peer_instance, routed_generation as core


ANIMALS = {
    'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'bird', 'duck', 'rabbit', 'teddy bear',
}
FOLIAGE = {'tree', 'bush', 'plant'}
AERIAL_CLASSES = {'airplane', 'bird'}
WATER_CLASSES = {'sailboat', 'boat', 'duck'}
SPOKED_OR_BRANCHED = {'bicycle', 'motorcycle', 'chair'}
SCALE_PREFIXES = ('big ', 'small ', 'tall ', 'large ', 'tiny ', 'little ', 'huge ', 'giant ')

POLICY = dict(
    version='ocsd-v18',
    obj_steps=20,
    bg_steps=25,
    width=512,
    height=512,
    obj_guidance=7.5,
    bg_guidance=7.0,
    sketch_margin=0.36,
    sketch_cn_scale=0.50,
    sketch_cn_end=0.45,
    retry_margin=0.46,
    retry_cn_scale=0.42,
    retry_cn_end=0.40,
    max_exemplars_per_phrase=6,
    detector_threshold=0.25,
    minimum_mask_pixels=50,
    max_area_fraction=0.52,
    max_edge_touch=0.10,
    max_box_fill=0.89,
    max_flat_box_wall=0.68,
    foliage_prompt=(
        'Product catalog photograph of one freestanding {subj}. One single complete {cls} centered in the '
        'frame, full trunk and natural foliage crown completely visible, plain light gray studio background, soft daylight.'
    ),
    subject_prompt=(
        'Product catalog photograph of {subj}. One single complete {cls} centered in the frame, '
        'all parts fully visible, natural anatomy, plain light gray studio background, soft daylight.'
    ),
    subject_negative=(
        'multiple subjects, cropped, cut off, disembodied head, floating head, headshot, bust, wireframe, '
        'sketch lines, bars, cage, picture frame, border, clutter, partial subject, occlusion, watermark, '
        'text, illustration, drawing, blurry, distorted'
    ),
    backdrop_negative=(
        'people, animals, vehicles, foreground objects, large foreground tree trunks, clutter, close-up, macro, '
        'solid flat color, blank wall, studio backdrop, collage, grid, frame, border, text, watermark, blurry'
    ),
)
POLICY_LOCK = digest(POLICY)


def seed_u32(tag: str, *parts) -> int:
    payload = json.dumps([tag, *parts], ensure_ascii=False, separators=(',', ':')).encode()
    return int.from_bytes(sha256(payload).digest()[:4], 'big')


def backdrop_seed(sid: str, proposal_seed: int) -> int:
    return seed_u32('ocsd-v18-grounded-natural', 'backdrop', sid, int(proposal_seed))


def sketch_seed(sid: str, slot: int, norm_phrase: str, variant: int) -> int:
    return seed_u32('ocsd-v18-grounded-natural', 'sketch_m2', sid, int(slot), norm_phrase, int(variant))


def exemplar_seed(cls: str, norm_phrase: str, index: int) -> int:
    return seed_u32('ocsd-v18-exemplar', cls, norm_phrase, int(index))


def normalize_subject_phrase(cls: str, phrase: str) -> str:
    """Strip pure relative layout-scale adjectives so 512x512 M2 renders full subjects rather than zoomed busts."""
    s = ' '.join((phrase or cls).strip().split())
    changed = True
    while changed:
        changed = False
        low = s.lower()
        for pref in SCALE_PREFIXES:
            if low.startswith(pref) and len(s) > len(pref):
                s = s[len(pref):].strip()
                changed = True
                break
    return s or cls.strip()


def subject_prompt_for(cls: str, norm_phrase: str) -> str:
    c = cls.strip().lower()
    if c in FOLIAGE:
        return POLICY['foliage_prompt'].format(subj=norm_phrase, cls=cls)
    return POLICY['subject_prompt'].format(subj=norm_phrase, cls=cls)


def clean_bg_phrase(bg: str) -> str:
    s = (bg or '').strip()
    for prefix in ('in ', 'on ', 'at ', 'under ', 'near ', 'by '):
        if s.lower().startswith(prefix):
            s = s[len(prefix):].strip()
            break
    return s or 'an open natural outdoor landscape'


def scene_ground_profile(scene: Scene) -> dict:
    """Determine highest ground-supported object foot so M4 elevates camera horizon above ground objects."""
    ground_feet = [
        float(o.box[3]) for o in scene.objects
        if o.cls.lower() not in AERIAL_CLASSES
    ]
    has_water_obj = any(o.cls.lower() in WATER_CLASSES for o in scene.objects)
    min_foot_y = min(ground_feet) if ground_feet else 340.0
    bg_clean = clean_bg_phrase(scene.bg)
    low = bg_clean.lower()
    is_indoor = any(k in low for k in ('room', 'kitchen', 'office', 'bedroom', 'hall', 'interior'))
    is_water = any(k in low for k in ('beach', 'lake', 'sea', 'ocean', 'coast', 'harbor', 'river')) or has_water_obj
    return dict(
        bg_clean=bg_clean,
        min_foot_y=float(min_foot_y),
        is_indoor=bool(is_indoor),
        is_water=bool(is_water),
        elevated=bool(min_foot_y < 275.0),
    )


def backdrop_prompts_for(scene: Scene) -> Tuple[str, str]:
    prof = scene_ground_profile(scene)
    bg = prof['bg_clean']
    classes = ', '.join(sorted({o.cls for o in scene.objects}))
    neg = f"{POLICY['backdrop_negative']}, {classes}, aerial view, drone view, bird's-eye view, top-down map"
    if prof['is_indoor']:
        prompt = (
            f"Wide-angle realistic interior photograph of a spacious open {bg}, expansive unobstructed floor "
            f"and carpet stretching deep toward the far back wall in the upper third, low distant background "
            f"furniture, soft natural daylight, photorealistic."
        )
        neg += ', large ceiling filling top half, close-up wall, crowded furniture'
    elif prof['is_water']:
        prompt = (
            f"Wide-angle realistic coastal photograph of an expansive open {bg}, wide unobstructed sandy shore "
            f"ground stretching deep alongside calm water up to a high distant horizon in the upper quarter, "
            f"soft natural daylight, photorealistic."
        )
        neg += ', low horizon, huge sky filling upper half'
    else:
        if prof['elevated']:
            prompt = (
                f"Wide-angle eye-level realistic photograph of an expansive open {bg}, continuous unobstructed "
                f"ground plane stretching deep into the background up to a high distant horizon in the upper "
                f"quarter, soft natural background scenery, soft daylight, photorealistic."
            )
            neg += ', low horizon, huge empty sky filling upper half, river delta, peninsula'
        else:
            prompt = (
                f"Wide-angle realistic photograph of an open space in {bg}, unobstructed open foreground ground "
                f"plane, distant natural background scenery and horizon depth, soft daylight, photorealistic."
            )
    return prompt, neg


def apply_optical_dof(backdrop: np.ndarray, min_foot_y: float = 240.0) -> np.ndarray:
    """Optical f/2.8 depth-of-field aligned with scene horizon height."""
    h, _ = backdrop.shape[:2]
    far = cv2.GaussianBlur(backdrop.astype(np.float32), (0, 0), 2.6)
    near = cv2.GaussianBlur(backdrop.astype(np.float32), (0, 0), 0.75)
    horizon_norm = float(np.clip(min_foot_y / max(1.0, h), 0.18, 0.58))
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    grad = np.clip(1.0 - 0.82 * np.clip((ys - 0.5 * horizon_norm) / max(0.25, 1.0 - 0.5 * horizon_norm), 0.0, 1.0), 0.15, 1.0)
    grad = grad[:, None, None]
    return np.clip(np.rint(far * grad + near * (1.0 - grad)), 0, 255).astype(np.uint8)


def mask_is_truncated(mask: np.ndarray) -> bool:
    """Detect frame-border clipping, over-zoomed macro fills, and flat knife-cut crop walls."""
    if not mask.any():
        return True
    h, w = mask.shape
    total = h * w
    area = float(mask.sum())
    if area > POLICY['max_area_fraction'] * total:
        return True
    sides = (
        float(mask[:4, :].mean()),
        float(mask[-4:, :].mean()),
        float(mask[:, :4].mean()),
        float(mask[:, -4:].mean()),
    )
    if max(sides) > POLICY['max_edge_touch']:
        return True
    x0, y0, x1, y1 = [int(round(v)) for v in bbox_of(mask)]
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    if (area / (bw * bh)) > POLICY['max_box_fill']:
        return True
    # Catch internal rectangular poster crops whose mask hugs a straight bounding-box wall near frame edges
    sub = mask[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if sub.shape[0] >= 24 and sub.shape[1] >= 24:
        wall_touches = []
        if y0 <= 10:
            wall_touches.append(float(sub[:2, :].mean()))
        if y1 >= h - 10:
            wall_touches.append(float(sub[-2:, :].mean()))
        if x0 <= 10:
            wall_touches.append(float(sub[:, :2].mean()))
        if x1 >= w - 10:
            wall_touches.append(float(sub[:, -2:].mean()))
        if wall_touches and max(wall_touches) > POLICY['max_flat_box_wall']:
            return True
    return False


def erode_rim(mask: np.ndarray) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(mask.astype(np.uint8), k) > 0
    if eroded.sum() >= max(POLICY['minimum_mask_pixels'], int(0.65 * mask.sum())):
        return eroded
    return mask.astype(bool)


def clean_studio_holes(rgb: np.ndarray, mask: np.ndarray, cls: str) -> np.ndarray:
    """Remove trapped plain-gray studio background pockets inside bicycle wheels, chair frames, and tree branches."""
    alpha = mask.astype(np.float32) * 255.0
    if cls.strip().lower() not in SPOKED_OR_BRANCHED or not mask.any():
        return np.clip(np.rint(alpha), 0, 255).astype(np.uint8)

    k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dil = cv2.dilate(mask.astype(np.uint8), k_outer) > 0
    bg_region = ~dil
    if bg_region.sum() < 400:
        return np.clip(np.rint(alpha), 0, 255).astype(np.uint8)

    rgb_f = rgb.astype(np.float32)
    bg_pixels = rgb_f[bg_region]
    bg_med = np.median(bg_pixels, axis=0)
    bg_dists = np.linalg.norm(bg_pixels - bg_med[None, :], axis=1)
    bg_tol = float(np.clip(np.percentile(bg_dists, 88) * 1.35, 7.5, 16.0))

    # Protect outer 2px silhouette contour; only key flat featureless studio-matched interior pockets
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    interior = cv2.erode(mask.astype(np.uint8), k_in) > 0
    if not interior.any():
        return np.clip(np.rint(alpha), 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    dist_map = np.linalg.norm(rgb_f - bg_med[None, None, :], axis=2)
    hole_cand = interior & (dist_map < bg_tol) & (grad < 14.0)
    if not hole_cand.any():
        return np.clip(np.rint(alpha), 0, 255).astype(np.uint8)

    # Keep only coherent pockets >= 20 px so tiny specular dots on white frames are untouched
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(hole_cand.astype(np.uint8), connectivity=8)
    valid_holes = np.zeros_like(mask)
    for cid in range(1, n_cc):
        if stats[cid, cv2.CC_STAT_AREA] >= 20:
            valid_holes |= (labels == cid)
    if not valid_holes.any():
        return np.clip(np.rint(alpha), 0, 255).astype(np.uint8)

    soft_hole = cv2.GaussianBlur(valid_holes.astype(np.float32), (3, 3), 0.7)
    alpha = alpha * (1.0 - 0.94 * soft_hole)
    return np.clip(np.rint(alpha), 0, 255).astype(np.uint8)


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
    eroded = erode_rim(raw_mask)
    alpha_u8 = clean_studio_holes(rgb, eroded, cls)
    fg_pixels = int((alpha_u8 > 127).sum())
    if fg_pixels < POLICY['minimum_mask_pixels']:
        return None, dict(box=box, score=score, mask_pixels=fg_pixels, truncated=True)
    rgba = np.dstack([rgb, alpha_u8])
    return rgba, dict(box=box, score=score, mask_pixels=fg_pixels, truncated=trunc)


def _atomic_png(path: Path, arr: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix='.png', dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        Image.fromarray(arr).save(tmp_path)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return file_hash(path)


def phrase_requests_for_scenes(scenes: Sequence[Scene]) -> List[dict]:
    """Compute required exemplar count K = clamp(max_count_in_any_scene, 2, max_exemplars_per_phrase) per de-zoomed phrase."""
    max_counts: Dict[Tuple[str, str], int] = {}
    for sc in scenes:
        local: Dict[Tuple[str, str], int] = {}
        for o in sc.objects:
            key = (o.cls, normalize_subject_phrase(o.cls, o.phrase))
            local[key] = local.get(key, 0) + 1
        for key, cnt in local.items():
            max_counts[key] = max(max_counts.get(key, 0), cnt)
    out = []
    for (cls, norm_phrase), cnt in sorted(max_counts.items()):
        k = max(2, min(POLICY['max_exemplars_per_phrase'], cnt))
        for idx in range(k):
            out.append(dict(cls=cls, norm_phrase=norm_phrase, index=idx))
    return out


def exemplar_key_path(cache: Path, cls: str, norm_phrase: str, index: int) -> Tuple[Path, dict]:
    seed = exemplar_seed(cls, norm_phrase, index)
    key = digest([POLICY_LOCK, 'exemplar', cls, norm_phrase, int(index)])
    meta = dict(cls=cls, norm_phrase=norm_phrase, index=int(index), seed=seed, policy=POLICY_LOCK)
    return Path(cache) / 'items' / key, meta


def generate_exemplars(cache: Path, requests: Sequence[dict], eng, cfg: OCSDConfig) -> None:
    is_mps = str(eng.device).startswith('mps')
    eng.lora(False)
    for req in requests:
        base, meta = exemplar_key_path(cache, req['cls'], req['norm_phrase'], req['index'])
        draw_p = base.with_suffix('.draw.json')
        rgb_p = base.with_suffix('.rgb.png')
        if not draw_p.exists() or not rgb_p.exists():
            prompt = subject_prompt_for(meta['cls'], meta['norm_phrase'])
            rgb = method.sample(
                eng, [prompt], [meta['seed']],
                cfg.replace(guidance=POLICY['obj_guidance']),
                size=(POLICY['height'], POLICY['width']),
                steps=POLICY['obj_steps'],
                neg=POLICY['subject_negative'],
            )[0]
            if is_mps:
                torch.mps.empty_cache()
            sha = _atomic_png(rgb_p, rgb)
            atomic_json(draw_p, dict(**meta, rgb=rgb_p.name, rgb_sha256=sha))
            print('exemplar_draw', meta['cls'], repr(meta['norm_phrase']), meta['index'], flush=True)


def segment_exemplars(cache: Path, requests: Sequence[dict], gdino, sam) -> None:
    for req in requests:
        base, meta = exemplar_key_path(cache, req['cls'], req['norm_phrase'], req['index'])
        seg_p = base.with_suffix('.seg.json')
        if not seg_p.exists():
            draw_rec = json.loads(base.with_suffix('.draw.json').read_bytes())
            rgb_p = base.parent / draw_rec['rgb']
            if file_hash(rgb_p) != draw_rec['rgb_sha256']:
                raise ValueError(f'Tampered exemplar RGB: {rgb_p}')
            rgb = np.array(Image.open(rgb_p).convert('RGB'))
            rgba, info = extract_foreground(gdino, sam, rgb, meta['cls'])
            rgba_sha = None
            rgba_name = None
            if rgba is not None:
                rgba_p = base.with_suffix('.rgba.png')
                rgba_sha = _atomic_png(rgba_p, rgba)
                rgba_name = rgba_p.name
            atomic_json(seg_p, dict(**meta, rgba=rgba_name, rgba_sha256=rgba_sha, **info))


def load_exemplar_cutouts(cache: Path, cls: str, phrase: str, count_needed: int) -> List[Tuple[np.ndarray, dict]]:
    norm_phrase = normalize_subject_phrase(cls, phrase)
    k = max(2, min(POLICY['max_exemplars_per_phrase'], int(count_needed)))
    out = []
    for idx in range(k):
        base, _ = exemplar_key_path(cache, cls, norm_phrase, idx)
        seg_p = base.with_suffix('.seg.json')
        if not seg_p.exists():
            continue
        rec = json.loads(seg_p.read_bytes())
        if not rec.get('rgba') or not rec.get('rgba_sha256'):
            continue
        rgba_p = base.parent / rec['rgba']
        if file_hash(rgba_p) != rec['rgba_sha256']:
            raise ValueError(f'Tampered exemplar RGBA: {rgba_p}')
        rgba = np.array(Image.open(rgba_p).convert('RGBA'))
        out.append((rgba, dict(
            index=int(idx),
            norm_phrase=norm_phrase,
            score=float(rec.get('score') or 0.0),
            truncated=bool(rec.get('truncated', False)),
        )))
    return out


def draw_backdrop(eng, cfg: OCSDConfig, scene: Scene, proposal_seed: int) -> np.ndarray:
    prompt, neg = backdrop_prompts_for(scene)
    eng.lora(False)
    rgb = method.sample(
        eng, [prompt], [backdrop_seed(scene.sid, int(proposal_seed))],
        cfg.replace(guidance=POLICY['bg_guidance']),
        size=(POLICY['height'], POLICY['width']),
        steps=POLICY['bg_steps'],
        neg=neg,
    )[0]
    if str(eng.device).startswith('mps'):
        torch.mps.empty_cache()
    return rgb


def draw_sketch_candidates(eng, cfg: OCSDConfig, scene: Scene, variant: int = 0,
                           slots: Optional[Sequence[int]] = None, batch_size: int = 4) -> Dict[int, np.ndarray]:
    """M2 early-ControlNet sketch-guided generation; variant=1 uses wider distant margin for retry on truncated v0."""
    is_mps = str(eng.device).startswith('mps')
    margin = POLICY['sketch_margin'] if variant == 0 else POLICY['retry_margin']
    cn_scale = POLICY['sketch_cn_scale'] if variant == 0 else POLICY['retry_cn_scale']
    cn_end = POLICY['sketch_cn_end'] if variant == 0 else POLICY['retry_cn_end']
    target_slots = list(range(scene.n)) if slots is None else [int(s) for s in slots]
    if not target_slots:
        return {}

    prompts, seeds, raw_controls = [], [], []
    for slot in target_slots:
        obj = scene.objects[slot]
        norm_phrase = normalize_subject_phrase(obj.cls, obj.phrase)
        sk_crop, _ = square_crop(obj.sketch, obj.box, POLICY['height'], margin=margin)
        prompts.append(subject_prompt_for(obj.cls, norm_phrase))
        seeds.append(sketch_seed(scene.sid, slot, norm_phrase, variant))
        raw_controls.append(sketch_to_control(sk_crop))

    step = 1 if is_mps else max(1, batch_size)
    eng.lora(False)
    outputs: Dict[int, np.ndarray] = {}
    for i in range(0, len(target_slots), step):
        ctrl = torch.cat([eng.control_tensor(c, 1) for c in raw_controls[i:i + step]], dim=0)
        imgs = method.sample(
            eng, prompts[i:i + step], seeds[i:i + step],
            cfg.replace(guidance=POLICY['obj_guidance']),
            control=ctrl, cn_scale=cn_scale,
            size=(POLICY['height'], POLICY['width']),
            steps=POLICY['obj_steps'], neg=POLICY['subject_negative'],
            cn_end=cn_end,
        )
        del ctrl
        for sl, im in zip(target_slots[i:i + step], imgs):
            outputs[sl] = im
        if is_mps:
            torch.mps.empty_cache()
    return outputs


def fit_visible_sketch(rgb: np.ndarray, alpha_u8: np.ndarray, target_box, sketch_mask: np.ndarray,
                       occluder_mask: np.ndarray, prefer_unflipped: bool = False,
                       force_flip: Optional[bool] = None) -> Optional[dict]:
    """Place foreground inside target_box maximizing sketch silhouette IoU and unoccluded visibility."""
    h, w = sketch_mask.shape
    mask = alpha_u8 > 127
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = target_box
    left, top = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    right, bottom = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
    bw, bh = right - left, bottom - top
    if xs.size == 0 or bw <= 2 or bh <= 2:
        return None

    crop_s = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    base_rgb = rgb[crop_s]
    base_a = alpha_u8[crop_s].astype(np.float32) / 255.0
    base_m = (alpha_u8[crop_s] > 127).astype(np.uint8)

    flips = (bool(force_flip),) if force_flip is not None else (False, True)
    best = None
    for flip in flips:
        c_rgb = base_rgb[:, ::-1] if flip else base_rgb
        c_a = base_a[:, ::-1] if flip else base_a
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
                        best = (score, iou, vis_frac, flip, tw, th, left + ox, top + oy, c_rgb, c_a)

    _, iou, vis_frac, flip, tw, th, px, py, c_rgb, c_a = best
    rgba_src = np.dstack([c_rgb.astype(np.float32) * c_a[..., None], c_a])
    interp = cv2.INTER_AREA if tw < c_rgb.shape[1] else cv2.INTER_LINEAR
    resized = cv2.resize(rgba_src, (tw, th), interpolation=interp)
    resized = cv2.GaussianBlur(resized, (3, 3), 0.55, borderType=cv2.BORDER_CONSTANT)
    full_fg = np.zeros((h, w), bool)
    full_fg[py:py + th, px:px + tw] = resized[..., 3] > 0.20
    return dict(iou=float(iou), vis_frac=float(vis_frac), flip=bool(flip), x=px, y=py, w=tw, h=th, patch=resized, full_fg=full_fg)


def composite_layers(backdrop: np.ndarray, placements: Dict[int, Optional[dict]], order: Sequence[int],
                     scene: Optional[Scene] = None) -> np.ndarray:
    """Composite depth-ordered foregrounds with chromatic ambient illumination harmony and dual-layer contact shadows."""
    canvas = backdrop.astype(np.float32).copy()
    h, w = canvas.shape[:2]
    occupied = np.zeros((h, w), bool)
    global_rgb_mean = canvas.reshape(-1, 3).mean(axis=0)
    global_luma = float(global_rgb_mean.mean())

    for slot in order:
        p = placements.get(slot)
        if p is None:
            continue
        x, y, tw, th, patch = p['x'], p['y'], p['w'], p['h'], p['patch']
        alpha = np.clip(patch[..., 3:4], 0.0, 1.0)
        fg_mask = patch[..., 3] > 0.15
        if not fg_mask.any():
            continue

        cls = scene.objects[slot].cls.lower() if scene is not None else ''
        is_flying = (cls == 'airplane') or (cls == 'bird' and (y + th) < 0.52 * h)

        # 1. Dual-layer physical ground contact shadow (tight AO foot crease + soft directional penumbra)
        ys_fg, xs_fg = np.nonzero(fg_mask)
        foot_y = min(h - 1, y + int(ys_fg.max()))
        foot_x0, foot_x1 = x + int(xs_fg.min()), x + int(xs_fg.max())
        if not is_flying and foot_x1 > foot_x0 + 4 and foot_y < h - 2:
            cx = (foot_x0 + foot_x1) // 2
            span_x = foot_x1 - foot_x0
            # Layer A: Tight Ambient Occlusion (AO) under actual bottom contact contour
            ao_map = np.zeros((h, w), np.float32)
            rx_ao = max(2, int(0.34 * span_x))
            ry_ao = max(1, min(3, int(0.03 * th) + 1))
            cv2.ellipse(ao_map, (cx, min(h - 1, foot_y)), (rx_ao, ry_ao), 0, 0, 360, 1.0, -1)
            ao_map = cv2.GaussianBlur(ao_map, (0, 0), 1.35)
            # Layer B: Soft diffused ground cast penumbra
            cast_map = np.zeros((h, w), np.float32)
            rx_cast = max(4, int(0.46 * span_x))
            ry_cast = max(2, min(8, int(0.07 * th) + 2))
            cv2.ellipse(cast_map, (min(w - 1, cx + 2), min(h - 1, foot_y + 2)), (rx_cast, ry_cast), 0, 0, 360, 1.0, -1)
            cast_map = cv2.GaussianBlur(cast_map, (0, 0), 4.2)

            total_sh = np.clip(0.20 * ao_map + 0.11 * cast_map, 0.0, 0.28)
            total_sh[occupied] *= 0.25
            canvas *= (1.0 - total_sh[..., None])

        # 2. Local chromatic color-temperature + ambient luma harmony (safe clamped affine gain)
        pad = 14
        rx0, ry0 = max(0, x - pad), max(0, y - pad)
        rx1, ry1 = min(w, x + tw + pad), min(h, y + th + pad)
        local_patch = canvas[ry0:ry1, rx0:rx1]
        local_rgb = local_patch.reshape(-1, 3).mean(axis=0) if local_patch.size else global_rgb_mean
        local_luma = float(local_rgb.mean())

        unpremult = patch[..., :3] / np.maximum(alpha, 1e-4)
        obj_luma = float(unpremult[fg_mask].mean())
        if obj_luma > 12.0 and local_luma > 12.0:
            #Scalar exposure harmony (±5.5%)
            target_luma = 0.65 * local_luma + 0.35 * global_luma
            luma_gain = float(np.clip(0.5 * (1.0 + target_luma / obj_luma), 0.945, 1.055))
            # Ambient chromatic tint (warm sunset vs cool forest shade, ±4.5%)
            chroma = local_rgb / max(1e-4, local_luma)
            chroma_gain = np.clip(1.0 + 0.32 * (chroma - 1.0), 0.955, 1.045).astype(np.float32)
            total_gain = (luma_gain * chroma_gain)[None, None, :]
            # Subtle 3D ground-bounce shading near bottom 18% of non-flying objects
            if not is_flying and th >= 16:
                v_ramp = np.linspace(1.015, 0.965, th, dtype=np.float32)[:, None, None]
                premult_rgb = np.clip(patch[..., :3] * total_gain * v_ramp, 0.0, 255.0)
            else:
                premult_rgb = np.clip(patch[..., :3] * total_gain, 0.0, 255.0)
        else:
            premult_rgb = patch[..., :3]

        roi = canvas[y:y + th, x:x + tw]
        canvas[y:y + th, x:x + tw] = premult_rgb + roi * (1.0 - alpha)
        occupied[y:y + th, x:x + tw] |= fg_mask

    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def _cand_clone_key(scene: Scene, slot: int, cand: dict) -> Optional[Tuple[str, str, int]]:
    if cand['kind'] != 'canonical':
        return None
    obj = scene.objects[slot]
    return (obj.cls, normalize_subject_phrase(obj.cls, obj.phrase), int(cand['index']))


def _count_clean_and_unique(scene: Scene, banks: Sequence[Sequence[dict]], choice: Sequence[int]) -> Tuple[int, int]:
    clean = 0
    seen = set()
    dups = 0
    for slot, k in enumerate(choice):
        if not banks[slot]:
            continue
        b = banks[slot][k]
        if not b['truncated']:
            clean += 1
        ck = _cand_clone_key(scene, slot, b)
        if ck is not None:
            if ck in seen:
                dups += 1
            else:
                seen.add(ck)
    return clean, scene.n - dups


def objective_v18(scene: Scene, banks: Sequence[Sequence[dict]], choice: Sequence[int],
                  ev: dict, clips: Sequence[float], global_clip_score: float) -> Tuple[int, int, int, int, float]:
    """Hierarchical M5 objective: recognize all objects first, then enforce zero clones, non-truncation, and global harmony."""
    clean_cnt, unique_cnt = _count_clean_and_unique(scene, banks, choice)
    base_both, base_rob, base_q25 = plate.objective(ev, clips)
    return (
        int(base_both),
        int(base_rob),
        int(unique_cnt),
        int(clean_cnt),
        float(base_q25 + 0.004 * float(global_clip_score)),
    )


def compose_and_verify(gdino, clip, scene: Scene, raw_backdrop: np.ndarray,
                       slot_cutouts: Sequence[Sequence[Tuple[str, int, np.ndarray, dict]]]) -> Tuple[np.ndarray, dict]:
    """M4 horizon-grounded composition + M5 zero-clone, zero-truncation two-view GDINO & CLIP verification."""
    prof = scene_ground_profile(scene)
    backdrop = apply_optical_dof(raw_backdrop, min_foot_y=prof['min_foot_y'])
    margins = core._Margins(clip, scene)
    order = sorted(range(scene.n), key=lambda i: (scene.objects[i].box[3], i))

    occluders = {}
    for pos, slot in enumerate(order):
        occ = np.zeros(scene.sketch.shape[:2], bool)
        for closer in order[pos + 1:]:
            occ |= scene.objects[closer].mask.astype(bool)
        occluders[slot] = occ

    banks: List[List[dict]] = []
    for slot, obj in enumerate(scene.objects):
        scored = []
        for kind, idx, rgba, meta in slot_cutouts[slot]:
            fit = fit_visible_sketch(
                rgba[:, :, :3], rgba[:, :, 3], obj.box, obj.mask,
                occluders[slot], prefer_unflipped=(kind == 'sketch'),
            )
            if fit is None:
                continue
            single = composite_layers(backdrop, {slot: fit}, [slot], scene=scene)
            cm = float(margins.score(single, obj))
            det_sc = float(meta.get('score') or 0.0)
            trunc = bool(meta.get('truncated', False))
            sk_bonus = 0.022 if (kind == 'sketch' and not trunc and cm > 0.005 and det_sc >= 0.50) else 0.0
            trunc_pen = 0.65 if trunc else 0.0
            rv = cm + 0.13 * fit['iou'] + 0.07 * det_sc + sk_bonus - trunc_pen
            scored.append(dict(
                kind=kind, index=int(idx), det_score=det_sc, truncated=trunc,
                clip_margin=cm, sketch_iou=fit['iou'], vis_frac=fit['vis_frac'],
                rank_val=rv, fit=fit,
            ))
        scored.sort(key=lambda r: r['rank_val'], reverse=True)
        banks.append(scored)

    # Zero-clone greedy initial assignment: assign slots with fewest clean options first
    choice = [0 for _ in range(scene.n)]
    used_canonical = set()
    init_order = sorted(
        range(scene.n),
        key=lambda i: (sum(1 for c in banks[i] if not c['truncated']), -(banks[i][0]['rank_val'] if banks[i] else -9.0), i),
    )
    for slot in init_order:
        if not banks[slot]:
            continue
        picked_k = None
        # Pass 1: non-truncated & non-duplicate canonical (or any sketch)
        for k, cand in enumerate(banks[slot]):
            ck = _cand_clone_key(scene, slot, cand)
            if not cand['truncated'] and (ck is None or ck not in used_canonical):
                picked_k = k
                break
        # Pass 2: non-duplicate even if truncated (only when zero clean unique options exist)
        if picked_k is None:
            for k, cand in enumerate(banks[slot]):
                ck = _cand_clone_key(scene, slot, cand)
                if ck is None or ck not in used_canonical:
                    picked_k = k
                    break
        if picked_k is None:
            picked_k = 0
        choice[slot] = picked_k
        ck = _cand_clone_key(scene, slot, banks[slot][picked_k])
        if ck is not None:
            used_canonical.add(ck)

    placements = {i: (banks[i][choice[i]]['fit'] if banks[i] else None) for i in range(scene.n)}
    current = composite_layers(backdrop, placements, order, scene=scene)
    ev = grounded_rank.evidence(gdino, scene, current)
    rob, q = repair.strengths(ev)
    clips = [float(margins.score(current, o)) for o in scene.objects]
    g_clip = float(clip.score([current], [scene.caption])[0])
    best_obj = objective_v18(scene, banks, choice, ev, clips, g_clip)

    swaps = []
    priority = sorted(
        range(scene.n),
        key=lambda i: (
            not (banks[i][choice[i]]['truncated'] if banks[i] else True),
            bool(rob[i]),
            clips[i] + 0.25 * float(q[i]),
            i,
        ),
    )
    for slot in priority:
        if len(banks[slot]) < 2:
            continue
        cur_cand = banks[slot][choice[slot]]
        if not cur_cand['truncated'] and rob[slot] and clips[slot] > 0.025 and q[slot] > 0.58:
            continue

        other_used = {
            _cand_clone_key(scene, j, banks[j][choice[j]])
            for j in range(scene.n) if j != slot and banks[j]
        } - {None}

        best_alt = None
        for alt_k, cand in enumerate(banks[slot][:5]):
            if alt_k == choice[slot]:
                continue
            # Never create a duplicate canonical clone; only allow truncated fallback if current slot is NOT robust
            if bool(rob[slot]) and not cur_cand['truncated'] and cand['truncated']:
                continue
            ck = _cand_clone_key(scene, slot, cand)
            if ck is not None and ck in other_used:
                continue
            # Do not let a foreground swap bury >45% of an already-placed deeper object
            cand_fg = cand['fit']['full_fg']
            slot_depth = order.index(slot)
            buries_deeper = False
            for bg_slot in order[:slot_depth]:
                bg_fit = placements.get(bg_slot)
                if bg_fit is not None:
                    bg_fg = bg_fit['full_fg']
                    bg_area = int(bg_fg.sum())
                    if bg_area > 0 and (int((bg_fg & cand_fg).sum()) / bg_area) > 0.45:
                        buries_deeper = True
                        break
            if buries_deeper:
                continue

            tchoice = list(choice)
            tchoice[slot] = alt_k
            tpl = dict(placements)
            tpl[slot] = cand['fit']
            timg = composite_layers(backdrop, tpl, order, scene=scene)
            tev = grounded_rank.evidence(gdino, scene, timg)
            trob, tq = repair.strengths(tev)
            if not bool(trob[rob].all()):
                continue
            tclips = [float(margins.score(timg, o)) for o in scene.objects]
            tg_clip = float(clip.score([timg], [scene.caption])[0])
            tobj = objective_v18(scene, banks, tchoice, tev, tclips, tg_clip)
            if tobj > best_obj:
                best_alt = (tobj, alt_k, tchoice, tpl, timg, tev, trob, tq, tclips, tg_clip)
                best_obj = tobj

        if best_alt is not None:
            _, alt_k, choice, placements, current, ev, rob, q, clips, g_clip = best_alt
            swaps.append(dict(slot=slot, kind=banks[slot][alt_k]['kind'], index=banks[slot][alt_k]['index']))

    chosen_meta = []
    for i in range(scene.n):
        if banks[i]:
            b = banks[i][choice[i]]
            chosen_meta.append({k: v for k, v in b.items() if k != 'fit'})
        else:
            chosen_meta.append(None)

    clean_cnt, unique_cnt = _count_clean_and_unique(scene, banks, choice)
    trace = dict(
        objective=list(best_obj),
        global_clip_score=g_clip,
        clean_non_truncated_count=clean_cnt,
        unique_non_cloned_count=unique_cnt,
        clone_count=scene.n - unique_cnt,
        ground_profile=prof,
        evidence=ev,
        clip_margins=clips,
        swaps=swaps,
        chosen=chosen_meta,
        sketch_guided_count=sum(1 for m in chosen_meta if m and m['kind'] == 'sketch'),
        mean_sketch_iou=float(np.mean([m['sketch_iou'] for m in chosen_meta if m])) if any(chosen_meta) else 0.0,
    )
    return current, trace


def choose_proposal(proposals: Dict[int, Tuple[np.ndarray, dict]], primary_seed: int) -> int:
    """Select the higher-ranked complete proposal using frozen v18 objective; primary wins ties."""
    ordered = [primary_seed, *[k for k in proposals if k != primary_seed]]
    return max(ordered, key=lambda k: tuple(proposals[k][1]['objective']))
