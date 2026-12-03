"""OCSD: M2 (sinh ảnh cấp đối tượng), M3 (học định danh), M4 (xây dựng cảnh) và M5 (điều kiện hóa nhận
biết đối tượng: (a) chú ý giới hạn theo vùng, (b) dẫn hướng năng lượng chú ý, (c) ControlNet cấp cảnh,
(d) kiểm tra hậu sinh). Cài đặt lại Zhang et al. (2025) = cùng khung nhưng tắt M5 và các cải tiến M2/M3."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .attention import binarize_masks, token_maps
from .config import OCSDConfig
from .engine import ID_TOKENS, Engine
from .matching import consistency, verify_pass, verify_score
from .sketch import (CropInfo, GroupedPrompt, Scene, bbox_of, build_grouped_prompt, mask_iou, paste_back,
                     scene_global_prompt, sketch_to_control, square_crop)


# ============================================================================ helpers
def _lat_mask(mask: np.ndarray, h: int, w: int, device, dtype=torch.float32, thr: Optional[float] = None):
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    t = F.interpolate(t, size=(h, w), mode="area")[0, 0]
    if thr is not None:
        t = (t > thr).float()
    return t.to(device, dtype)


def img2img_start(steps: int, strength: float) -> int:
    """First DDIM index for the requested fraction of the schedule, with at least one refinement step."""
    return min(max(int(round((1 - strength) * steps)), 0), steps - 1)


def _on_white(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full_like(img, 255)
    out[mask] = img[mask]
    return out


def _cuda_peak():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 2 ** 30
    return 0.0


# ============================================================================ plain sampling (dùng cho baseline và M2)
@torch.no_grad()
def sample(eng: Engine, prompts: Sequence[str], seeds: Sequence[int], cfg: OCSDConfig, control=None,
           cn_scale: float = 0.0, adapter_states=None, steps: Optional[int] = None,
           neg: Optional[str] = None, region: Optional[dict] = None, energy: Optional[dict] = None,
           size: Optional[Tuple[int, int]] = None, cn_end: float = 1.0) -> np.ndarray:
    """Lấy mẫu DDIM + CFG cho một batch. `region`/`energy` cho baseline có điều khiển vùng/năng lượng.

    region = dict(masks, tokens, bg_tokens, lambda0, gamma[, min_cell]) ;
    energy = dict(groups, masks_lr, eot, beta, eta, tau[, reduce, grad_norm])
    """
    H, W = size or (cfg.height, cfg.width)
    B = len(prompts)
    z = torch.cat([eng.randn(s, 1, H, W) for s in seeds])
    emb_c = eng.encode(prompts)
    emb_u = eng.encode([neg if neg is not None else cfg.negative_prompt] * B)
    ts = eng.set_timesteps(steps or cfg.steps)
    if region is not None:
        eng.ctrl.set_regions(region["masks"], region["tokens"], region["bg_tokens"],
                             min_cell=region.get("min_cell", False))
    T0 = float(ts[0])
    try:
        for j, t in enumerate(ts):
            if region is not None:
                eng.ctrl.bias_enabled = True
                eng.ctrl.lambda_t = region["lambda0"] * (float(t) / T0) ** region["gamma"]
            if energy is not None and j < energy["tau"]:
                eta_j = energy["eta"] * (1 - 0.5 * j / max(energy["tau"], 1))
                zs = []
                for b in range(B):
                    zb, _ = eng.energy_update(z[b:b + 1], t, emb_c[b:b + 1], energy["groups"], energy["masks_lr"],
                                              energy["eot"], energy["beta"], eta_j,
                                              control[b:b + 1] if control is not None else None, cn_scale,
                                              reduce=energy.get("reduce", "sum"),
                                              grad_norm=energy.get("grad_norm", False))
                    zs.append(zb)
                z = torch.cat(zs)
            use_cn = control is not None and j < cn_end * len(ts)
            eps = eng.cfg_eps(z, t, emb_c, emb_u, cfg.guidance, control if use_cn else None,
                              cn_scale if (use_cn or control is None) else 0.0, adapter_states)
            z = eng.step(eps, t, z)
    finally:
        eng.ctrl.clear_regions()
    return eng.to_image(z)


# ============================================================================ M2
@dataclass
class RankedCrop:
    img: np.ndarray
    mask: np.ndarray
    score: float
    candidate_index: int
    info: Optional[CropInfo] = None
    sketch_crop: Optional[np.ndarray] = None


@dataclass
class ObjectResult:
    img: np.ndarray        # ảnh đối tượng 512x512 (khung crop)
    mask: np.ndarray       # mặt nạ SAM (khung crop)
    info: CropInfo         # ánh xạ crop <-> cảnh
    score: float
    candidates: int
    sketch_crop: np.ndarray
    candidate_index: Optional[int] = None
    alternate: Optional[RankedCrop] = None


def object_branch(eng: Engine, vis, scene: Scene, cfg: OCSDConfig, seed: int = 0,
                  log: Optional[dict] = None, object_indices: Optional[Sequence[int]] = None) -> List[ObjectResult]:
    """M2: với mỗi phác thảo đối tượng, sinh K ứng viên bằng SD + ControlNet Scribble, tách mặt nạ bằng
    Grounding DINO + SAM, chọn ứng viên theo CLIP(vùng, cụm từ) + IoU(mặt nạ, mặt nạ phác thảo) + độ tin cậy."""
    eng.lora(False)
    out = []
    l1, l2, l3 = cfg.select_weights
    indices = list(range(scene.n)) if object_indices is None else list(object_indices)
    if indices != sorted(set(indices)) or any(i < 0 or i >= scene.n for i in indices):
        raise ValueError("object_indices must be sorted unique original scene indices")
    for i in indices:
        o = scene.objects[i]
        sk_crop, info = square_crop(o.sketch, o.box, cfg.height)
        m_crop, _ = square_crop((o.mask * 255).astype(np.uint8), o.box, cfg.height, fill=0)
        m_crop = m_crop > 127
        phrase = o.phrase if cfg.use_user_phrase else o.cls
        prompt = cfg.obj_prompt_tmpl.format(phrase=phrase, bg=scene.bg)
        prompts = [prompt] * cfg.K
        sketches, infos, targets = [sk_crop] * cfg.K, [info] * cfg.K, [m_crop] * cfg.K
        control = eng.control_tensor(sketch_to_control(sk_crop), cfg.K)
        frame_second = cfg.m2_frame_second and scene.n >= 8
        if frame_second:
            sketches[1], infos[1] = square_crop(o.sketch, o.box, cfg.height, margin=.35)
            target, _ = square_crop((o.mask * 255).astype(np.uint8), o.box, cfg.height, margin=.35, fill=0)
            targets[1] = target > 127
            prompts[1] = f"{prompt}, one complete {o.cls}, entire subject visible, empty space on all sides"
            control[1:2] = eng.control_tensor(sketch_to_control(sketches[1]))
        seeds = [seed * 1000 + 17 * i + k for k in range(cfg.K)]
        imgs = sample(eng, prompts, seeds, cfg, control, cfg.obj_cn_scale, steps=cfg.obj_steps,
                      neg=cfg.obj_negative_prompt, cn_end=cfg.obj_cn_end)
        best, alternate = None, None
        retain_alternate = scene.n >= 8 and cfg.K >= 2
        for k in range(cfg.K):
            img = imgs[k]
            target = targets[k]
            dets = vis.gdino(img, [o.cls], thr=0.25) if vis is not None else []
            if dets:
                d = max(dets, key=lambda d: d["score"])
                box, conf = d["box"], d["score"]
            else:
                box, conf = bbox_of(target), 0.0
            mask = vis.sam(img, box) if vis is not None else target.copy()
            if mask.sum() < 50:
                mask = target.copy()
            if cfg.K == 1:
                s = 0.0
            else:
                clip = float(vis.clip.score([_on_white(img, mask)], [f"a photo of a {phrase}"])[0]) / 100 \
                    if vis is not None else 0.0
                s = l1 * clip + l2 * mask_iou(mask, target) + l3 * conf
            crop = RankedCrop(img, mask, float(s), k)
            if frame_second:
                crop.info, crop.sketch_crop = infos[k], sketches[k]
            if best is None or crop.score > best.score:
                if retain_alternate:
                    alternate = best
                best = crop
            elif retain_alternate and (alternate is None or crop.score > alternate.score):
                alternate = crop
        k = best.candidate_index
        out.append(ObjectResult(best.img, best.mask, infos[k], best.score, cfg.K, sketches[k], k, alternate))
    return out


# ============================================================================ M3
def learn_identity(eng: Engine, scene: Scene, objs: List[ObjectResult], cfg: OCSDConfig, seed: int = 0,
                   log: Optional[dict] = None) -> List[str]:
    """M3: học token định danh <o_i> (giai đoạn 1: chỉ vector nhúng; giai đoạn 2: vector nhúng + LoRA) với hàm
    mất mát khuếch tán có mặt nạ L_id và số hạng tách biệt chú ý L_att trên ảnh ghép nhiều đối tượng."""
    eng.reset_identity()
    n = scene.n
    tokens = ID_TOKENS[:n]
    tok = eng.tokenizer
    layers = eng.embedding_layers()          # one per text encoder (two with SDXL)
    # khởi tạo <o_i> bằng vector nhúng của tên lớp
    with torch.no_grad():
        for tk, layer, rows in layers:
            for i, o in enumerate(scene.objects):
                ids = tk(o.cls, add_special_tokens=False).input_ids
                layer.weight[rows[i]] = layer.weight[ids].mean(0)
    if cfg.S1 + cfg.S2 == 0:
        return tokens
    rng = random.Random(seed)
    H = cfg.height
    lh = H // eng.vae_factor
    ar = lh // eng.attn_div
    # ---------------- dữ liệu huấn luyện: ảnh đơn + ảnh ghép
    samples = []
    for i, r in enumerate(objs):
        img = _on_white(r.img, r.mask)
        samples.append(dict(z0=eng.to_latent(img), masks=[r.mask], ids=[i],
                            prompt=f"a photo of {tokens[i]} {scene.objects[i].cls}"))
    if n > 1:
        for _ in range(min(6, n * (n - 1))):
            pick = rng.sample(range(n), k=min(n, rng.choice([2, 2, 3])))
            canvas = np.full((H, H, 3), 255, np.uint8)
            cell = H // len(pick)
            masks = []
            for c, i in enumerate(pick):
                r = objs[i]
                ys, xs = np.where(r.mask)
                if len(xs) == 0:
                    continue
                crop = r.img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                mcrop = r.mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                s = min((cell - 8) / crop.shape[1], (H * 0.8) / crop.shape[0])
                cw, chh = max(int(crop.shape[1] * s), 2), max(int(crop.shape[0] * s), 2)
                crop = cv2.resize(crop, (cw, chh))
                mcrop = cv2.resize(mcrop.astype(np.uint8), (cw, chh), interpolation=cv2.INTER_NEAREST) > 0
                x0, y0 = c * cell + (cell - cw) // 2, (H - chh) // 2
                full = np.zeros((H, H), bool)
                full[y0:y0 + chh, x0:x0 + cw] = mcrop
                canvas[full] = crop[mcrop]
                masks.append(full)
            if len(masks) != len(pick):
                continue
            prompt = "a photo of " + " and ".join(f"{tokens[i]} {scene.objects[i].cls}" for i in pick)
            samples.append(dict(z0=eng.to_latent(canvas), masks=masks, ids=pick, prompt=prompt))
    for s in samples:
        s["m_lat"] = torch.stack([_lat_mask(m, lh, lh, eng.device) for m in s["masks"]])
        s["m_att"] = torch.stack([_lat_mask(m, ar, ar, eng.device) for m in s["masks"]])
        s["gp"] = _token_positions(tok, s["prompt"], [tokens[i] for i in s["ids"]])
        s["eot"] = eng.eot_index(s["prompt"])
    # ---------------- tối ưu
    weights = [layer.weight for _, layer, _ in layers]
    keeps, row_masks = [], []
    for _, layer, rows in layers:
        layer.weight.requires_grad_(True)
        keeps.append(layer.weight.data.clone())
        rm = torch.zeros(layer.weight.shape[0], 1, device=layer.weight.device)
        rm[torch.tensor(rows[:n], device=layer.weight.device)] = 1
        row_masks.append(rm)
    use_lora = cfg.S2 > 0
    if use_lora:
        # Local RNG scope: initial LoRA weights must not depend on earlier methods/scenes.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(seed)
            eng.add_lora(cfg.lora_rank)
    opt = torch.optim.AdamW(weights, lr=cfg.lr_emb1, weight_decay=0.0)
    sch = eng.scheduler
    T_train = sch.config.num_train_timesteps
    losses, skipped = [], 0
    t0 = time.time()
    g = torch.Generator("cpu").manual_seed(seed)
    try:
        for step in range(cfg.S1 + cfg.S2):
            if step == cfg.S1 and use_lora:
                eng.lora(True)
                for p in eng.lora_params():
                    p.requires_grad_(True)
                opt = torch.optim.AdamW([{"params": weights, "lr": cfg.lr_emb2, "weight_decay": 0.0},
                                         {"params": eng.lora_params(), "lr": cfg.lr_lora, "weight_decay": 1e-2}])
            multi = [s for s in samples if len(s["ids"]) > 1]
            s = rng.choice(multi) if (multi and rng.random() < 0.35) else rng.choice(samples[:n])
            noise = torch.randn(s["z0"].shape, generator=g).to(eng.device, eng.dtype)
            t = torch.randint(0, T_train, (1,), generator=g).to(eng.device)
            zt = sch.add_noise(s["z0"], noise, t)
            need_att = cfg.use_att_sep and cfg.lambda_att > 0 and len(s["ids"]) > 1
            eng.ctrl.store, eng.ctrl.store_res = need_att, ar * ar
            eng.ctrl.reset_maps()
            eng.ctrl.bias_enabled = False
            with eng.autocast():
                emb = eng.encode_grad([s["prompt"]])
                pred = eng.unet_eps(zt, t, emb)
            m = s["m_lat"].amax(0)[None, None]
            prediction = sch.config.prediction_type
            if prediction == "epsilon":
                target = noise
            elif prediction == "v_prediction":
                target = sch.get_velocity(s["z0"], noise, t)
            else:
                raise ValueError(f"Unsupported prediction_type: {prediction}")
            l_id = (((pred.float() - target.float()) ** 2) * m).sum() / (m.sum() * pred.shape[1] + 1e-6)
            loss = l_id
            if need_att:
                A = eng.ctrl.aggregated_map(0)
                maps = token_maps(A, s["gp"], s["eot"], smooth=False)
                maps = maps / (maps.amax(dim=(1, 2), keepdim=True) + 1e-6)
                l_att = ((maps - s["m_att"].to(maps.dtype)) ** 2).mean()
                loss = loss + cfg.lambda_att * l_att
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):          # half-precision overflow in the forward pass: skip this step
                skipped += 1
                continue
            loss.backward()
            for w, rm in zip(weights, row_masks):
                if w.grad is not None:
                    w.grad.mul_(rm.to(w.grad.dtype))
            params = [q for group in opt.param_groups for q in group["params"]]
            if any(q.grad is not None and not torch.isfinite(q.grad).all() for q in params):
                skipped += 1                      # a non-finite gradient would turn the weights into NaN for good
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            with torch.no_grad():   # giữ nguyên các hàng không phải token định danh
                for w, rm, keep in zip(weights, row_masks, keeps):
                    w.data = torch.where(rm.bool(), w.data, keep)
            losses.append(loss.item())
    finally:
        eng.ctrl.store = False
        eng.ctrl.reset_maps()
        for w in weights:
            w.requires_grad_(False)
        for p in eng.lora_params():
            p.requires_grad_(False)
        eng.lora(False)
    if log is not None:
        log["m3_loss_first"] = float(np.mean(losses[:20])) if losses else None
        log["m3_loss_last"] = float(np.mean(losses[-20:])) if losses else None
        log["m3_time"] = time.time() - t0
        log["m3_skipped_steps"] = skipped
        log["m3_losses"] = [round(float(v), 5) for v in losses]
    return tokens


def _token_positions(tok, prompt: str, words: Sequence[str]) -> List[List[int]]:
    ids = tok(prompt).input_ids
    out = []
    for w in words:
        wid = tok(w, add_special_tokens=False).input_ids
        pos = [p for p in range(len(ids) - len(wid) + 1) if ids[p:p + len(wid)] == wid]
        out.append(list(range(pos[0], pos[0] + len(wid))) if pos else [])
    return out


# ============================================================================ M4
def compose_foreground(scene: Scene, objs: List[ObjectResult], cfg: OCSDConfig, placements=None):
    """Đặt các ảnh đối tượng vào đúng vị trí phác thảo (tìm tỉ lệ/độ dịch tối đa IoU với m_i), xa trước gần sau."""
    H = cfg.height
    canvas = np.full((H, H, 3), 255, np.uint8)
    order = sorted(range(scene.n), key=lambda i: scene.objects[i].box[3])
    placed = [np.zeros((H, H), bool) for _ in range(scene.n)]
    grid = [(s, dx, dy) for s in (0.9, 1.0, 1.1) for dx in (-8, 0, 8) for dy in (-8, 0, 8)] \
        if cfg.placement_search else [(1.0, 0, 0)]
    for i in order:
        r = objs[i]
        if r is None:  # sparse repair: retain scene-length masks and original object indexing
            continue
        best, best_iou = (1.0, 0, 0), -1
        for s, dx, dy in grid:
            _, pm = paste_back(np.zeros((H, H, 3), np.uint8), None, r.img, r.mask, r.info, s, dx, dy)
            iou = mask_iou(pm, scene.objects[i].mask)
            if iou > best_iou:
                best, best_iou = (s, dx, dy), iou
        if placements is not None:placements[i]=best
        canvas, pm = paste_back(canvas, None, r.img, r.mask, r.info, *best)
        for j in range(scene.n):     # đối tượng gần hơn che khuất đối tượng xa hơn
            if j != i:
                placed[j] &= ~pm
        placed[i] = pm
    m_init = np.any(placed, 0)
    return canvas, placed, m_init


# ============================================================================ M4 + M5
@dataclass
class SceneCond:
    """Prompts, sketch control and region masks of one scene for one configuration (shared by both samplers)."""
    text: str
    emb_g: torch.Tensor
    emb_u: torch.Tensor
    emb_bg: torch.Tensor
    emb_ubg: torch.Tensor
    eot: int
    control: Optional[torch.Tensor]
    omega: float
    region_masks: List[np.ndarray]     # m_i OR the placed object, scene resolution
    om: torch.Tensor                   # M5(a) masks at latent resolution: objects, then caption class unions
    att_tokens: List[List[int]]        # token groups aligned with om
    bg_tok: List[int]
    en_groups: List[List[int]]         # M5(b) token groups (objects)
    masks_lr: torch.Tensor             # M5(b) masks at attention-map resolution


def attn_masks(masks: Sequence[np.ndarray], res: int, device, min_cell: bool = False) -> torch.Tensor:
    """Binary masks at attention-map resolution (cell > 30% covered, or the strongest cell with min_cell)."""
    soft = torch.stack([_lat_mask(m, res, res, device) for m in masks])
    return binarize_masks(soft, min_cell).float()


def scene_cond(eng: Engine, scene: Scene, cfg: OCSDConfig, id_tokens: Optional[List[str]], fg=None) -> SceneCond:
    H = cfg.height
    lh = H // eng.vae_factor
    ar = lh // eng.attn_div
    gp = scene_global_prompt(eng.tokenizer, scene, id_tokens, use_phrase=cfg.use_user_phrase, caption=cfg.use_caption,
                             class_groups=cfg.caption_class_masks)
    bg_text = cfg.bg_prompt_tmpl.format(bg=scene.bg)
    neg_bg = cfg.negative_prompt + ", " + ", ".join(sorted({o.cls for o in scene.objects}))
    if cfg.prompt_mode == "bg_only":
        custom = build_grouped_prompt(eng.tokenizer, [(bg_text, "bg")])
    else:
        custom = gp
    bg_branch_text = gp.text if cfg.prompt_mode == "global_only" else bg_text
    control = eng.control_tensor(sketch_to_control(scene.sketch)) if cfg.use_scene_cn else None
    # vùng cho M5: mặt nạ phác thảo m_i hợp với vùng đã đặt đối tượng
    placed = fg[1] if fg is not None else [o.mask for o in scene.objects]
    region_masks = [np.logical_or(o.mask, p) for o, p in zip(scene.objects, placed)]
    obj_tok = [custom.groups.get(f"obj{i}", []) for i in range(scene.n)]
    id_groups = [custom.groups.get(f"id{i}", []) for i in range(scene.n)]
    om = [_lat_mask(m, lh, lh, eng.device) for m in region_masks]
    att_tokens = list(obj_tok)
    for c in sorted({o.cls for o in scene.objects}):      # caption words of a class: inside that class's masks
        toks = custom.groups.get(f"cls:{c}", [])
        if toks:
            om.append(_lat_mask(np.any([m for m, o in zip(region_masks, scene.objects) if o.cls == c], 0),
                                lh, lh, eng.device))
            att_tokens.append(toks)
    return SceneCond(
        text=custom.text, emb_g=eng.encode([custom.text]), emb_u=eng.encode([cfg.negative_prompt]),
        emb_bg=eng.encode([bg_branch_text]),
        emb_ubg=eng.encode([neg_bg if cfg.prompt_mode != "global_only" else cfg.negative_prompt]),
        eot=eng.eot_index(custom.text), control=control, omega=cfg.omega if cfg.use_scene_cn else 0.0,
        region_masks=region_masks, om=torch.stack(om), att_tokens=att_tokens, bg_tok=custom.groups.get("bg", []),
        en_groups=obj_tok if cfg.energy_tokens == "phrase" else id_groups,
        masks_lr=attn_masks(region_masks, ar, eng.device, cfg.region_min_cell))


def anchor_masks(placed: Sequence[np.ndarray], shrink: float, steps: int, res: int, device, dtype) -> List[torch.Tensor]:
    """Joint mode: the anchor mask for each of the first `steps` steps - the union of the placed objects, each
    shrunk from its border by a growing fraction (0 -> `shrink`) of its own inner radius, so small objects keep their
    core and the model redraws contact and edges. Latent resolution, soft (area-averaged) edges."""
    dists = []
    for m in placed:
        if m.any():
            d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
            dists.append(d / max(float(d.max()), 1e-6))
    shape = placed[0].shape if len(placed) else (res, res)
    out = []
    for i in range(steps):
        p = shrink * i / max(steps - 1, 1)
        u = np.zeros(shape, bool)
        for d in dists:
            u |= d > p
        out.append(_lat_mask(u, res, res, device, dtype)[None, None])
    return out


# ---------------------------------------------------------------------------- M4 harmonised blending (2026-11-24)
def erode_placed(placed: Sequence[np.ndarray], px: int) -> List[np.ndarray]:
    """Erode every placed object mask by `px` pixels (drops the white SAM edge halo of the M2 crops). An object that
    would vanish keeps its own mask."""
    if px <= 0:
        return [np.asarray(m, bool) for m in placed]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    out = []
    for m in placed:
        e = cv2.erode(np.asarray(m, np.uint8), k) > 0
        out.append(e if e.sum() >= 16 else np.asarray(m, bool))
    return out


def fill_outside(img: np.ndarray, mask: np.ndarray, levels: int = 8) -> np.ndarray:
    """Push-pull fill: pixels outside `mask` take colours extrapolated from the inside (a coarse-to-fine pyramid of
    the masked image), so the VAE latent near an object border is not mixed with the white page. uint8 HxWx3."""
    mask = np.asarray(mask, bool)
    if not mask.any() or mask.all():
        return img.copy()
    f = img.astype(np.float32)
    w = mask.astype(np.float32)
    pyr = [(f * w[..., None], w)]
    for _ in range(levels):
        a, b = pyr[-1]
        if min(b.shape) < 8:
            break
        pyr.append((cv2.pyrDown(a), cv2.pyrDown(b)))
    a, b = pyr[-1]
    mean = (f * w[..., None]).sum((0, 1)) / max(float(w.sum()), 1e-6)
    out = np.where(b[..., None] > 1e-6, a / np.maximum(b, 1e-6)[..., None], mean[None, None])
    for a, b in reversed(pyr[:-1]):
        up = cv2.resize(out, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)
        own = a / np.maximum(b, 1e-6)[..., None]
        trust = np.clip(b * 4.0, 0.0, 1.0)[..., None]
        out = own * trust + up * (1 - trust)
    res = f.copy()
    res[~mask] = out[~mask]
    return np.clip(np.rint(res), 0, 255).astype(np.uint8)


def harmonized_masks(placed: Sequence[np.ndarray], shrink: float, feather_px: float, steps: int, res: int, device,
                     dtype) -> List[torch.Tensor]:
    """Anchor mask for each of the first `steps` steps: the union of the (eroded) objects, each shrunk from its
    border by a growing fraction (0 -> `shrink`) of its inner radius, feathered with a Gaussian of `feather_px`
    pixels and area-averaged to latent resolution (soft values in [0, 1])."""
    dists = []
    for m in placed:
        if np.any(m):
            d = cv2.distanceTransform(np.asarray(m, np.uint8), cv2.DIST_L2, 3)
            dists.append(d / max(float(d.max()), 1e-6))
    shape = placed[0].shape if len(placed) else (res * 8, res * 8)
    cache, out = {}, []
    for i in range(steps):
        p = round(shrink * i / max(steps - 1, 1), 4)
        if p not in cache:
            u = np.zeros(shape, np.float32)
            for d in dists:
                u = np.maximum(u, (d > p).astype(np.float32))
            if feather_px > 0:
                u = np.clip(cv2.GaussianBlur(u, (0, 0), float(feather_px)), 0.0, 1.0)
            t = torch.from_numpy(u)[None, None]
            cache[p] = F.interpolate(t, size=(res, res), mode="area").to(device, dtype)
        out.append(cache[p])
    return out


def anchor_weight(idx: int, k_hold: int, k_end: int) -> float:
    """1 while idx < k_hold, then a cosine decay that is close to 0 at the last anchored step k_end - 1; 0 after."""
    if idx >= k_end:
        return 0.0
    if idx < k_hold:
        return 1.0
    n = k_end - k_hold
    return 0.5 * (1.0 + float(np.cos(np.pi * (idx - k_hold + 1) / (n + 1))))


def _lowpass(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of a latent (reflect padding)."""
    r = max(1, int(round(3 * sigma)))
    g = torch.exp(-(torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).to(x.dtype)
    c = x.shape[1]
    y = F.pad(x, (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, g.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    return F.conv2d(y, g.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def harmonized_anchor(eng: Engine, cfg: OCSDConfig, fg, k: int, T: int, seed: int, z_init: torch.Tensor):
    """(z0, noise, masks, k_hold) of the harmonised M4 anchor, or None when nothing is anchored."""
    if k <= 0 or fg is None:
        return None
    H = cfg.height
    lh = H // eng.vae_factor
    placed = erode_placed(fg[1], cfg.m4_erode_px)
    canvas = fill_outside(fg[0], np.any(placed, 0)) if cfg.m4_fill else fg[0]
    z0 = eng.to_latent(canvas)
    noise = z_init.clone() if cfg.m4_shared_noise else eng.randn(seed + 7919, 1, H, H)
    masks = harmonized_masks(placed, cfg.anchor_shrink, cfg.m4_feather_px, k, lh, eng.device, eng.dtype)
    k_hold = min(max(k - int(round(cfg.m4_release * T)), 0), k)
    return z0, noise, masks, k_hold, canvas


def _harmonized(eng: Engine, ctx: SceneCond, cfg: OCSDConfig, ts, k: int, seed: int, fg, lambda0: float,
                use_id: bool, energy_E: List[float], trace: Optional[dict] = None) -> torch.Tensor:
    """M4 harmonised blending (blend_mode "harmonized"): one trajectory with the scene prompt, the scene ControlNet
    and M5(a)/(b) from the first step (as "joint"). While idx < k the M2 objects are re-imposed inside a soft mask
    with weight w(idx): z <- z + w * m * (q(z0, t) - z); w = 1 until k_hold, then decays smoothly to 0, and during
    the decay only the low frequencies of the difference are re-imposed (m4_lowpass), so colour and layout stay while
    edges, texture, contact shadows and lighting are redrawn by the model on the last steps."""
    T = len(ts)
    z = eng.randn(seed, 1, cfg.height, cfg.height)
    anc = harmonized_anchor(eng, cfg, fg, k, T, seed, z)
    if trace is not None and anc is not None:
        trace.update(k_hold=anc[3], k_end=k, weights=[anchor_weight(i, anc[3], k) for i in range(T)])
    t_ref = float(ts[0])
    for idx, t in enumerate(ts):
        if anc is not None and idx < k:
            z0, noise, masks, k_hold, _ = anc
            w = anchor_weight(idx, k_hold, k)
            if w > 0:
                d = eng.q_sample(z0, noise, t) - z
                if cfg.m4_lowpass and idx >= k_hold:
                    d = _lowpass(d.float(), cfg.m4_lowpass_sigma).to(z.dtype)
                z = z + (w * masks[idx]).to(z.dtype) * d
        eng.lora(use_id and idx >= cfg.m4_lora_start * T)
        eng.ctrl.bias_enabled = cfg.use_region_attn
        eng.ctrl.lambda_t = lambda0 * (float(t) / t_ref) ** cfg.gamma
        if cfg.use_energy and idx < cfg.tau and any(ctx.en_groups):
            eta_j = cfg.eta * (1 - 0.5 * idx / max(cfg.tau, 1))
            z, E = eng.energy_update(z, t, ctx.emb_g, ctx.en_groups, ctx.masks_lr, ctx.eot, cfg.beta, eta_j,
                                     ctx.control, ctx.omega, reduce=cfg.energy_reduce, grad_norm=cfg.energy_grad_norm)
            energy_E.append(E)
        eps = eng.cfg_eps(z, t, ctx.emb_g, ctx.emb_u, cfg.guidance, ctx.control, ctx.omega)
        z = eng.step(eps, t, z)
    return z


def _denoise(eng: Engine, ctx: SceneCond, cfg: OCSDConfig, ts, start: int, z: torch.Tensor, lambda0: float,
             anchors, use_id: bool, energy_log: List[float]) -> torch.Tensor:
    """Joint-mode denoising from step `start`: before each U-Net call, every anchor (z0, noise, mask(s), until)
    re-imposes q(z0, t) inside its mask while idx < until; then M5(a)/(b)/(c) and CFG on the whole composite.
    Region attention decays from lambda0 at ts[start]; energy acts on the first tau steps from `start`."""
    t_ref = float(ts[start])
    for idx in range(start, len(ts)):
        t = ts[idx]
        for z0, noise, masks, until in anchors:
            if idx < until:
                m = masks[idx] if isinstance(masks, (list, tuple)) else masks
                z = z * (1 - m) + eng.q_sample(z0, noise, t) * m
        eng.lora(use_id)
        eng.ctrl.bias_enabled = cfg.use_region_attn
        eng.ctrl.lambda_t = lambda0 * (float(t) / t_ref if t_ref else 1.0) ** cfg.gamma
        j = idx - start
        if cfg.use_energy and j < cfg.tau and any(ctx.en_groups):
            eta_j = cfg.eta * (1 - 0.5 * j / max(cfg.tau, 1))
            z, E = eng.energy_update(z, t, ctx.emb_g, ctx.en_groups, ctx.masks_lr, ctx.eot, cfg.beta, eta_j,
                                     ctx.control, ctx.omega, reduce=cfg.energy_reduce, grad_norm=cfg.energy_grad_norm)
            energy_log.append(E)
        eps = eng.cfg_eps(z, t, ctx.emb_g, ctx.emb_u, cfg.guidance, ctx.control, ctx.omega)
        z = eng.step(eps, t, z)
    return z


class _SceneRun:
    """Region attention + LoRA strength for one sampling run; always restored, even after an error."""

    def __init__(self, eng: Engine, ctx: SceneCond, cfg: OCSDConfig, use_id: bool):
        self.eng, self.ctx, self.cfg, self.use_id = eng, ctx, cfg, use_id

    def __enter__(self):
        if self.use_id and self.cfg.lora_scale != 1.0:
            self.eng.set_lora_scale(self.cfg.lora_scale)
        self.eng.ctrl.set_regions(self.ctx.om, self.ctx.att_tokens, self.ctx.bg_tok, min_cell=self.cfg.region_min_cell)
        return self

    def __exit__(self, *exc):
        self.eng.ctrl.clear_regions()
        if self.use_id and self.cfg.lora_scale != 1.0:
            self.eng.set_lora_scale(1.0)
        self.eng.lora(False)
        return False


def build_scene(eng: Engine, scene: Scene, objs: Optional[List[ObjectResult]], cfg: OCSDConfig, seed: int,
                id_tokens: Optional[List[str]], lambda0: Optional[float] = None, fg=None,
                log: Optional[dict] = None, diagnose=None) -> np.ndarray:
    H = cfg.height
    lh = H // eng.vae_factor
    lambda0 = cfg.lambda0 if lambda0 is None else lambda0
    use_id = id_tokens is not None
    ctx = scene_cond(eng, scene, cfg, id_tokens, fg)
    dense = cfg.uses_dense_canvas(scene.n) and fg is not None
    if dense:
        if not 0 < cfg.dense_canvas_strength <= 1:
            raise ValueError("dense_canvas_strength must be in (0, 1]")
        # Sample the global scene first. sample() clears region state, so install M5(a)
        # for the identity-conditioned refinement only after this pass.
        eng.lora(False)
        backdrop = sample(eng, [scene.caption], [seed], cfg, ctx.control, cfg.cn_scale)[0]
        canvas = np.where(fg[2][..., None], fg[0], backdrop)
        if diagnose is not None:
            diagnose("m4_canvas", canvas)
    ts = eng.set_timesteps(cfg.steps)
    T = len(ts)
    k = int(round((1 - cfg.alpha) * T)) if (cfg.use_blend and fg is not None) else 0
    k = min(max(k, 0), T)
    energy_E = []
    with torch.no_grad(), _SceneRun(eng, ctx, cfg, use_id):
        if dense:
            k = 0  # M2 was placed in pixels; no latent anchor steps on this path.
            start = img2img_start(T, cfg.dense_canvas_strength)
            noise = eng.randn(seed + 1, 1, H, cfg.width)
            initial = eng.q_sample(eng.to_latent(canvas), noise, ts[start])
            z = _denoise(eng, ctx, cfg, ts, start, initial, lambda0, [], use_id, energy_E)
            if log is not None:
                log["m4"] = dict(mode="dense_canvas", canvas_steps=T, refine_start=start,
                                 refine_steps=T - start, strength=cfg.dense_canvas_strength,
                                 canvas_seed=seed, refine_seed=seed + 1, placed_pixels=int(fg[2].sum()))
        elif cfg.blend_mode == "joint":
            anchors = []
            if k > 0:
                anchors.append((eng.to_latent(fg[0]), eng.randn(seed + 7919, 1, H, H),
                                anchor_masks(fg[1], cfg.anchor_shrink, k, lh, eng.device, eng.dtype), k))
            z = _denoise(eng, ctx, cfg, ts, 0, eng.randn(seed, 1, H, H), lambda0, anchors, use_id, energy_E)
        elif cfg.blend_mode == "separate":
            z = _separate(eng, ctx, cfg, ts, k, seed, fg, lambda0, use_id, energy_E)
        elif cfg.blend_mode == "harmonized":
            z = _harmonized(eng, ctx, cfg, ts, k, seed, fg, lambda0, use_id, energy_E,
                            trace=log.setdefault("m4", {}) if log is not None else None)
        else:
            raise ValueError(f"unknown blend_mode {cfg.blend_mode!r}")
    if log is not None:
        log.setdefault("energy", []).append(energy_E[:1] + energy_E[-1:])
        log["global_prompt"] = ctx.text
        log["blend_steps"] = k
    return eng.to_image(z)[0]


def _separate(eng: Engine, ctx: SceneCond, cfg: OCSDConfig, ts, k: int, seed: int, fg, lambda0: float, use_id: bool,
              energy_E: List[float]) -> torch.Tensor:
    """Thesis OCSD (blend_mode "separate"): while idx < k the background is denoised alone with the background prompt
    and the objects are pasted back into the latent; the composite meets the scene prompt at step k - 1, and the
    scene ControlNet / M5 act only on the remaining steps."""
    H = cfg.height
    lh = H // eng.vae_factor
    if k > 0:
        z_fg0 = eng.to_latent(fg[0])
        m_lat = _lat_mask(fg[2], lh, lh, eng.device, eng.dtype)[None, None]
        eps_fix = eng.randn(seed + 7919, 1, H, H)
        z_bg = eng.randn(seed, 1, H, H)
    z = eng.randn(seed, 1, H, H)
    for idx, t in enumerate(ts):
        if idx < k:                                            # ---- suy luận trộn tiềm ẩn
            eng.lora(False)
            eng.ctrl.bias_enabled = False
            z_t = z_bg * (1 - m_lat) + eng.q_sample(z_fg0, eps_fix, t) * m_lat
            if idx == k - 1:
                eng.lora(use_id)
                eps = eng.cfg_eps(z_t, t, ctx.emb_g, ctx.emb_u, cfg.guidance)
                z = eng.step(eps, t, z_t)
            else:
                eps_b = eng.cfg_eps(z_bg, t, ctx.emb_bg, ctx.emb_ubg, cfg.guidance)
                z_bg = eng.step(eps_b, t, z_bg)
            continue
        # ---- suy luận tùy biến + điều kiện hóa nhận biết đối tượng (M5)
        eng.lora(use_id)
        frac = float(t) / float(ts[k])
        eng.ctrl.bias_enabled = cfg.use_region_attn
        eng.ctrl.lambda_t = lambda0 * frac ** cfg.gamma
        j = idx - k
        if cfg.use_energy and j < cfg.tau and any(ctx.en_groups):
            eta_j = cfg.eta * (1 - 0.5 * j / max(cfg.tau, 1))
            z, E = eng.energy_update(z, t, ctx.emb_g, ctx.en_groups, ctx.masks_lr, ctx.eot, cfg.beta, eta_j,
                                     ctx.control, ctx.omega, reduce=cfg.energy_reduce, grad_norm=cfg.energy_grad_norm)
            energy_E.append(E)
        eps = eng.cfg_eps(z, t, ctx.emb_g, ctx.emb_u, cfg.guidance, ctx.control, ctx.omega)
        z = eng.step(eps, t, z)
    return z


def repair_regions(scene: Scene, ctx: SceneCond, c: Dict, dets: Sequence[dict], size: int) -> Tuple[np.ndarray, List[int]]:
    """Regions M5(d) re-denoises: the region of every object the check missed, plus the boxes of unmatched detections
    of the scene's classes outside all object regions (extra instances). Returns (mask, missing object indices)."""
    missing = [i for i, (j, _) in enumerate(c["matched"]) if j < 0]
    used = {j for j, _ in c["matched"] if j >= 0}
    objects = np.any(ctx.region_masks, 0)
    M = np.zeros((size, size), bool)
    for i in missing:
        M |= ctx.region_masks[i]
    for jd, d in enumerate(dets):
        if jd in used:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in d["box"]]
        box = np.zeros((size, size), bool)
        box[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
        M |= box & ~objects
    if M.any():
        M = cv2.dilate(M.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return M, missing


def repair_scene(eng: Engine, scene: Scene, prep: "Prepared", cfg: OCSDConfig, img: np.ndarray, c: Dict,
                 dets: Sequence[dict], seed: int, lambda0: float, log: Optional[dict] = None,
                 protect_matched: bool = False, diagnose=None, replacement_ids=None, focus_ids=None, isolate_replacement=False, replacement_extra_ids=None, clean_init=False, clean_blend=False, foreground_override=None, context_anchor=False,
                 previous_masks=None) -> Optional[np.ndarray]:
    """M5(d) repair (joint mode): re-noise `img` to (1 - repair_strength) of the trajectory and denoise again only
    inside repair_regions - the rest is held to the previous image at every step (and pasted back at the end), and a
    missing object's M2 latent is re-imposed for the same alpha fraction of the remaining steps. Region attention
    starts at `lambda0`. Returns None when there is nothing to repair."""
    H = cfg.height
    lh = H // eng.vae_factor
    use_id = prep.id_tokens is not None
    ctx = scene_cond(eng, scene, cfg, prep.id_tokens, prep.fg)
    if focus_ids is not None:
        if list(focus_ids) != list(replacement_ids or ()) or not isolate_replacement:
            raise ValueError('Focus and isolated replacement target must agree')
        if len(focus_ids) != 1 or cfg.use_energy or cfg.use_region_attn or use_id:
            raise ValueError('Focused repair requires one target, no region attention, energy or identity')
        i = focus_ids[0]
        if i < 0 or i >= scene.n:
            raise ValueError('Invalid focus index')
        target = scene.objects[i]
        # Change conditioning only; full-scene masks below still protect other objects.
        prompt = f'a photo of a single {target.phrase} {scene.bg}, high quality'
        # Do not negate an ancestor of the requested class (e.g. bird while drawing a duck).
        related = {'duck': {'bird'}, 'sailboat': {'boat'}}.get(target.cls, set())
        other_classes = sorted({o.cls for o in scene.objects} - {target.cls} - related)
        negative = cfg.negative_prompt + (', ' + ', '.join(other_classes) if other_classes else '')
        ctx.text, ctx.emb_g, ctx.emb_u = prompt, eng.encode([prompt]), eng.encode([negative])
        ctx.eot = eng.eot_index(prompt)
        if cfg.use_scene_cn:
            ctx.control = eng.control_tensor(sketch_to_control(target.sketch))
        if log is not None:
            log['focus_conditioning'] = dict(original_index=i, prompt=prompt, negative_prompt=negative,
                                             control='target_sketch_only')
    if isolate_replacement and diagnose is not None:
        control_sketch = scene.objects[focus_ids[0]].sketch if focus_ids is not None else scene.sketch
        diagnose('conditioning_control', sketch_to_control(control_sketch))
    M, missing = repair_regions(scene, ctx, c, dets, H)
    if replacement_ids is not None and any(i < 0 or i >= scene.n or c['matched'][i][0] >= 0 for i in replacement_ids):
        raise ValueError('Replacement target must be released in repair matching')
    if isolate_replacement and replacement_ids is not None:
        missing = list(replacement_ids)
        M = np.any([ctx.region_masks[i] for i in missing], axis=0) if missing else np.zeros((H,H),bool)
    for i in replacement_ids or ():
        if i < 0 or i >= scene.n or c['matched'][i][0] >= 0:
            raise ValueError('Replacement target must be released in repair matching')
        x0,y0,x1,y1 = scene.objects[i].box
        x0,y0 = max(0,int(np.floor(x0))),max(0,int(np.floor(y0)))
        x1,y1 = min(H,int(np.ceil(x1))),min(H,int(np.ceil(y1)))
        M[y0:y1,x0:x1] = True
    if replacement_extra_ids is not None:
        if not isolate_replacement or not protect_matched or len(replacement_ids or ()) != 1:
            raise ValueError('Extra replacement requires one isolated, protected target')
        for jd in replacement_extra_ids:
            if jd < 0 or jd >= len(dets) or any(j == jd for j,_ in c['matched']):
                raise ValueError('Cannot replace a protected detection')
            x0,y0,x1,y1=dets[jd]['box']
            x0,y0=max(0,int(np.floor(x0))),max(0,int(np.floor(y0)))
            x1,y1=min(H,int(np.ceil(x1))),min(H,int(np.ceil(y1)))
            M[y0:y1,x0:x1]=True
    if previous_masks is not None:
        # prep.fg now uses the proposed donors. Include the prior silhouette in the edit, so
        # a change of placement can erase the edge of the previous crop.
        for i in missing:
            M |= previous_masks[i]
    proposed = M.copy()
    if protect_matched:
        M = protect_regions(M, ctx.region_masks, c, dets)
        if previous_masks is not None:
            # Overlaps may expose different pixels of a verified slot under the two placements.
            M = protect_regions(M, previous_masks, c, dets)
    if diagnose is not None:
        diagnose('edit_mask', np.repeat((M * 255).astype(np.uint8)[..., None], 3, axis=2))
        excluded = proposed & ~M
        diagnose('excluded_mask', np.repeat((excluded * 255).astype(np.uint8)[..., None], 3, axis=2))
    if log is not None:
        log.setdefault('repair_regions', []).append(dict(missing_ids=list(missing),
            matched=c['matched'], detections=list(dets), proposed_area=float(proposed.mean()),
            editable_area=float(M.mean())))
    if not M.any():
        return None
    seed_image=img
    donor_mask = None
    if previous_masks is not None and missing:
        donor_mask = np.any([prep.fg[1][i] for i in missing], axis=0) & M
        seed_image = np.where(donor_mask[..., None], prep.fg[0], img)
        if log is not None:
            log["repair_regions"][-1]["donor_pixels"] = {
                str(i): int((prep.fg[1][i] & M).sum()) for i in missing}
    if clean_init or clean_blend:
        if not protect_matched or not isolate_replacement or len(replacement_ids or ())!=1 or prep.fg is None:
            raise ValueError('Clean repair requires one isolated protected M2 target')
        if M.all() or not (prep.fg[1][replacement_ids[0]] & M).any():
            if log is not None:log['repair_skip_reason']='no_clean_canvas_context_or_foreground'
            return None
        from .clean_repair import clean_canvas
        seed_image,background=clean_canvas(img,M,prep.fg[0],prep.fg[1][replacement_ids[0]])
        if foreground_override is not None:
            rgb,alpha=foreground_override
            if rgb.shape!=img.shape or alpha.shape!=M.shape or not np.isfinite(alpha).all() or alpha.min()<0 or alpha.max()>1:
                raise ValueError('Invalid placed foreground')
            alpha=alpha*M
            if not (alpha>0).any():
                if log is not None:log['repair_skip_reason']='empty_refined_foreground'
                return None
            seed_image=np.rint(background*(1-alpha[...,None])+rgb*alpha[...,None]).clip(0,255).astype(np.uint8)
            if diagnose is not None:diagnose('foreground_probability',np.repeat((alpha*255).round().astype(np.uint8)[...,None],3,axis=2))
        if diagnose is not None:
            diagnose('clean_background',background)
            diagnose('clean_seed',seed_image)
    if log is not None:
        log['repair_canvas']=dict(clean_init=bool(clean_init),clean_blend=bool(clean_blend),
                                  extra_vae_encodes=int(clean_init and not context_anchor),context_anchor=bool(context_anchor),background_fill='telea_radius_3' if clean_init or clean_blend else None)
        if previous_masks is not None:
            log["repair_canvas"] = dict(context_anchor=donor_mask is not None, donor=cfg.m5_repair_donor,
                                        initialization="donors_in_previous_scene",
                                        vae_encodes=1 + int(donor_mask is not None))
    ts = eng.set_timesteps(cfg.steps)
    T = len(ts)
    start = img2img_start(T, cfg.repair_strength)
    z0 = eng.to_latent(img)
    noise = eng.randn(seed + 31337, 1, H, H)
    anchors = [(z0, noise, 1 - _lat_mask(M, lh, lh, eng.device, eng.dtype)[None, None], T)]
    start_latent=eng.to_latent(seed_image) if clean_init or donor_mask is not None else z0
    if context_anchor and not (clean_init and clean_blend):
        raise ValueError('Context anchor requires a clean canvas in both factors')
    if foreground_override is not None and not context_anchor:
        raise ValueError('Refined foreground requires a context anchor')
    if missing and prep.fg is not None and cfg.use_blend:
        until = start + int(round((1 - cfg.alpha) * (T - start)))
        miss = np.any([prep.fg[1][i] for i in missing], 0).astype(np.float32)
        if foreground_override is not None:miss=foreground_override[1].copy()
        if protect_matched:
            miss *= M
        if miss.any() and until > start:
            source = start_latent if context_anchor or donor_mask is not None else eng.to_latent(prep.fg[0])
            anchor_noise = noise if donor_mask is not None else eng.randn(seed + 7919, 1, H, H)
            anchors.append((source, anchor_noise,
                            _lat_mask(miss, lh, lh, eng.device, eng.dtype)[None, None], until))
    energy_E = []
    with torch.no_grad(), _SceneRun(eng, ctx, cfg, use_id):
        z = _denoise(eng, ctx, cfg, ts, start, eng.q_sample(start_latent, noise, ts[start]), lambda0, anchors, use_id, energy_E)
    out = eng.to_image(z)[0].astype(np.float32)
    soft = np.clip(cv2.GaussianBlur(M.astype(np.float32), (0, 0), 4) * 1.5, 0, 1)[..., None]
    if protect_matched:
        soft *= M[..., None]  # preserve every pixel outside the permitted edit region exactly
    if log is not None:
        log.setdefault("repairs", []).append(dict(missing=len(missing), area=float(M.mean()), start=start))
    composite_base=seed_image if clean_blend or donor_mask is not None else img
    if diagnose is not None and isolate_replacement:
        diagnose("decoded_candidate",out.round().clip(0,255).astype(np.uint8))
    return (composite_base.astype(np.float32) * (1 - soft) + out * soft).round().clip(0, 255).astype(np.uint8)


def protect_regions(mask, region_masks, c, dets):
    """Remove verified object regions/boxes from a proposed local edit mask."""
    mask = mask.copy()
    h, w = mask.shape
    for i, (j, _) in enumerate(c['matched']):
        if j < 0:
            continue
        mask[region_masks[i]] = False
        x0, y0, x1, y1 = dets[j]['box']
        x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        x1, y1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
        mask[y0:y1, x0:x1] = False
    return mask


# ============================================================================ toàn bộ OCSD
@dataclass
class Prepared:
    objs: Optional[List[ObjectResult]]
    fg: Optional[tuple]
    id_tokens: Optional[List[str]]
    times: Dict[str, float] = field(default_factory=dict)


def prepare(eng: Engine, vis, scene: Scene, cfg: OCSDConfig, objs: Optional[List[ObjectResult]] = None,
            seed: int = 0, log: Optional[dict] = None) -> Prepared:
    """Các bước 1-3 (M1 đã có trong Scene, M2, M3) - làm một lần cho mỗi cảnh, dùng lại cho mọi seed/biến thể."""
    times = {}
    if objs is None:
        t0 = time.time()
        objs = object_branch(eng, vis, scene, cfg, seed, log)
        times["m2"] = time.time() - t0
    fg = compose_foreground(scene, objs, cfg)
    id_tokens = None
    if cfg.use_identity:
        t0 = time.time()
        id_tokens = learn_identity(eng, scene, objs, cfg, seed, log)
        times["m3"] = time.time() - t0
    return Prepared(objs, fg, id_tokens, times)


def _donor_proposal(scene, original, current, cfg, missing):
    """Replace the missing slots as a group; keep donors from earlier accepted repairs at all other slots."""
    assets = list(current.objs)
    donors = []
    for i in missing:
        first = original.objs[i]
        if cfg.m5_repair_donor == "alternate":
            crop = first.alternate
            assets[i] = replace(first, img=crop.img, mask=crop.mask, score=crop.score,
                                candidate_index=crop.candidate_index, info=crop.info if crop.info is not None else first.info,
                                sketch_crop=crop.sketch_crop if crop.sketch_crop is not None else first.sketch_crop)
        else:
            assets[i] = first
        donors.append(dict(slot=i, rank=2 if cfg.m5_repair_donor == "alternate" else 1,
                           candidate_index=assets[i].candidate_index, score=assets[i].score))
    fg = compose_foreground(scene, assets, cfg) if missing else current.fg
    return replace(current, objs=assets, fg=fg), donors


def generate(eng: Engine, vis, scene: Scene, prep: Prepared, cfg: OCSDConfig, seed: int,
             eval_iou: float = 0.1, log: Optional[dict] = None, diagnose=None) -> np.ndarray:
    """M4 + M5 với vòng kiểm tra hậu sinh M5(d): sinh lại (seed mới, lambda0 tăng) tối đa R lần.
    With blend_mode "joint" and repair, a failed check re-denoises only the failing regions (repair_scene) of the
    best image so far, up to R times, instead of generating the whole image again."""
    log = log if log is not None else {}
    t0 = time.time()
    tries = []
    dense = cfg.uses_dense_canvas(scene.n) and prep.fg is not None
    donor_repair = scene.n >= 8 and cfg.m5_repair_donor != "legacy"
    if donor_repair:
        if not (cfg.use_blend and cfg.use_verify and cfg.repair and cfg.blend_mode in ("joint", "harmonized")
                and vis is not None and prep.fg is not None):
            raise ValueError("Dense donor repair requires M2 foregrounds, joint scene sampling and M5 verification")
        if (cfg.K < 2 or prep.objs is None or len(prep.objs) != scene.n
                or any(r is None or r.candidate_index is None or r.alternate is None for r in prep.objs)):
            raise ValueError("Dense donor repair requires two ranked M2 crops for every scene slot")
        best_prep = prep
        previous_masks = prep.fg[1]
        donor_log = log["donor_repair"] = dict(
            mode=cfg.m5_repair_donor, m2_candidates=cfg.K * scene.n, extra_m2_samples=0,
            max_attempts=cfg.R, max_steps_per_attempt=cfg.steps - img2img_start(cfg.steps, cfg.repair_strength),
            repair_steps=0, attempts=[])
    if cfg.blend_mode in ("joint", "harmonized") and cfg.repair:
        best_img = build_scene(eng, scene, prep.objs, cfg, seed, prep.id_tokens, cfg.lambda0, prep.fg, log,
                               **({"diagnose": diagnose} if diagnose is not None else {}))
        if diagnose is not None:
            diagnose("m4_refined", best_img)
        if cfg.use_verify and vis is not None:
            classes = [o.cls for o in scene.objects]
            dets = vis.gdino(best_img, classes, thr=cfg.verify_thr)
            best_c = consistency(scene, dets, eval_iou)
            best_s = verify_score(best_c)
            tries.append(dict(score=best_s, opr=best_c["opr"], oce_c=best_c["oce_c"], kind="full"))
            if donor_repair:
                donor_log["initial_missing_ids"] = [i for i, (j, _) in enumerate(best_c["matched"]) if j < 0]
            for r in range(cfg.R):
                if verify_pass(best_c):
                    break
                proposal, repair_kwargs = prep, dict(protect_matched=dense)
                repair_seed = seed + 100003 * (r + 1)
                if donor_repair:
                    missing = [i for i, (j, _) in enumerate(best_c["matched"]) if j < 0]
                    proposal, donors = _donor_proposal(scene, prep, best_prep, cfg, missing)
                    repair_kwargs = dict(protect_matched=True, previous_masks=previous_masks)
                    audit = dict(seed=repair_seed, missing_ids=missing, donors=donors,
                                 recovered_ids=[], lost_ids=[], accepted=False, steps=0)
                    donor_log["attempts"].append(audit)
                img = repair_scene(eng, scene, proposal, cfg, best_img, best_c, dets, repair_seed,
                                   cfg.lambda0 * cfg.lambda0_boost ** (r + 1), log, **repair_kwargs)
                if img is None:
                    if donor_repair:
                        audit["skip"] = "empty_edit_mask"
                    break
                d2 = vis.gdino(img, classes, thr=cfg.verify_thr)
                c = consistency(scene, d2, eval_iou)
                s = verify_score(c)
                attempt = dict(score=s, opr=c["opr"], oce_c=c["oce_c"], kind="repair")
                accept = s > best_s
                if dense or donor_repair:
                    # Scene object indices survive re-detection; detection-list indices may be reordered.
                    lost = [i for i, ((prev, _), (cur, _)) in enumerate(zip(best_c["matched"], c["matched"]))
                            if prev >= 0 and cur < 0]
                    accept = accept and not lost
                    attempt.update(lost_object_indices=lost, accepted=accept)
                if donor_repair:
                    steps = cfg.steps - log["repairs"][-1]["start"]
                    audit.update(recovered_ids=[i for i in missing if c["matched"][i][0] >= 0],
                                 lost_ids=lost, accepted=accept, steps=steps,
                                 donor_pixels=log["repair_regions"][-1].get("donor_pixels", {}))
                    donor_log["repair_steps"] += steps
                    if accept:
                        best_prep = proposal
                        previous_masks = [old | new for old, new in zip(previous_masks, proposal.fg[1])]
                tries.append(attempt)
                if accept:
                    best_img, best_s, best_c, dets = img, s, c, d2
            if donor_repair:
                donor_log["final_missing_ids"] = [i for i, (j, _) in enumerate(best_c["matched"]) if j < 0]
    else:
        lam = cfg.lambda0
        best_img, best_s = None, -1e9
        n_try = (cfg.R + 1) if cfg.use_verify else 1
        for r in range(n_try):
            img = build_scene(eng, scene, prep.objs, cfg, seed + 100003 * r, prep.id_tokens, lam, prep.fg, log)
            if cfg.use_verify and vis is not None:
                dets = vis.gdino(img, [o.cls for o in scene.objects], thr=cfg.verify_thr)
                c = consistency(scene, dets, eval_iou)
                s = verify_score(c)
                tries.append(dict(score=s, opr=c["opr"], oce_c=c["oce_c"]))
                if s > best_s:
                    best_img, best_s = img, s
                if verify_pass(c):
                    break
                lam *= cfg.lambda0_boost
            else:
                best_img = img
    log["tries"] = len(tries) if tries else 1
    log["verify"] = tries
    log["scene_time"] = time.time() - t0
    log["peak_gb"] = _cuda_peak()
    return best_img
