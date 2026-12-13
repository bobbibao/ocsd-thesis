"""OCSD-H: put a diffusion step back into M4 of the object-first pipeline (tools/grounded_natural.py, "v18").

v18 builds the scene by pasting segmented M2 objects on a generated background (a 2D composite with drawn shadows).
Its objects survive (high OPR) but the picture looks pasted (lower PickScore). This module adds one short SD 1.5
pass over that composite, with the same scene conditioning as the thesis OCSD (global prompt with identity tokens,
scene ControlNet M5(c), region attention M5(a), attention energy M5(b), M3 identity LoRA):

  1. M3   learn the identity tokens <o_i> (+ LoRA) on the very cut-outs that v18 placed (method.learn_identity).
  2. M4   noise the composite to an intermediate step (img2img, `strength` of the 30 DDIM steps) and denoise it with
          the scene prompt. During the first part of that pass the objects are re-imposed in the latent inside their
          eroded, feathered masks (as harmonised M4 of the thesis OCSD): held fully for `hold` of the pass, then
          released with a cosine weight and only in the low frequencies until `release_end`; the rest is free. So
          colour and shape stay, while edges, contact shadows and lighting are redrawn by the model.
  3. M5(d) safety check with the pipeline's own detector (Grounding DINO two-view evidence, tools/grounded_rank):
          an object that was robustly found in the composite but is lost after the pass gets its composite pixels back
          (feathered, dilated mask); if objects are still lost, the composite itself is kept. The evaluator (OWLv2)
          and PickScore are never used to make a choice.

compose_with_layers runs grounded_natural.compose_and_verify UNCHANGED (its file is frozen by the H8 bundle) and only
records the final placements it composited, so that the object masks of the composite are exact.
"""
from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from tools import grounded_natural as gn


@dataclass(frozen=True)
class HarmonizeParams:
    strength: float = 0.45        # fraction of the DDIM schedule that is re-run over the composite
    hold: float = 0.35            # fraction of that pass with the objects fully re-imposed
    release_end: float = 0.75     # fraction of that pass after which nothing is re-imposed (cosine decay between)
    use_identity: bool = True     # M3 tokens + LoRA learned on the placed cut-outs
    repair: bool = True           # M5(d) safety check (Grounding DINO, composite pixels back for lost objects)
    repair_dilate_px: int = 6
    repair_feather_px: float = 3.0
    noise_offset: int = 4241      # noise seed = scene seed + offset (fixed, not searched)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------------------------- composite layers
def compose_with_layers(gdino, clip, scene, raw_backdrop: np.ndarray, slot_cutouts):
    """grounded_natural.compose_and_verify, unchanged, plus the placements of the image it returns:
    (image, trace, dict(placements={slot: fit or None}, order=[far ... near]))."""
    calls = []
    original = gn.composite_layers

    def recording(backdrop, placements, order, scene=None):
        out = original(backdrop, placements, order, scene=scene)
        calls.append((out, dict(placements), list(order)))
        return out

    gn.composite_layers = recording
    try:
        img, trace = gn.compose_and_verify(gdino, clip, scene, raw_backdrop, slot_cutouts)
    finally:
        gn.composite_layers = original
    for out, placements, order in reversed(calls):
        if out is img:
            return img, trace, dict(placements=placements, order=order)
    raise RuntimeError("compose_and_verify returned an image that composite_layers did not produce")


def visible_masks(placements: Dict[int, Optional[dict]], order: Sequence[int], n: int, shape) -> List[np.ndarray]:
    """Visible pixels of every placed object (nearer objects, later in `order`, hide farther ones)."""
    placed = [np.zeros(shape, bool) for _ in range(n)]
    for slot in order:
        p = placements.get(slot)
        if p is None:
            continue
        m = np.asarray(p["full_fg"], bool)
        for j in range(n):
            if j != slot:
                placed[j] &= ~m
        placed[slot] = m.copy()
    return placed


def chosen_cutouts(trace: dict, slot_cutouts, placements) -> List[Optional[Tuple[np.ndarray, np.ndarray]]]:
    """(rgb, mask) of the cut-out placed in every slot (mirrored like its placement), for M3."""
    out = []
    for slot, meta in enumerate(trace["chosen"]):
        if meta is None or placements.get(slot) is None:
            out.append(None)
            continue
        hit = [c for c in slot_cutouts[slot] if c[0] == meta["kind"] and int(c[1]) == int(meta["index"])]
        if not hit:
            out.append(None)
            continue
        rgba = hit[0][2]
        if placements[slot].get("flip"):
            rgba = rgba[:, ::-1]
        out.append((np.ascontiguousarray(rgba[..., :3]), rgba[..., 3] > 127))
    return out


def identity_objects(cutouts, size: int):
    """method.learn_identity reads only .img and .mask (object image and mask, size x size)."""
    objs = []
    for c in cutouts:
        if c is None:
            objs.append(None)
            continue
        rgb, m = c
        if rgb.shape[0] != size or rgb.shape[1] != size:
            rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
            m = cv2.resize(m.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
        objs.append(SimpleNamespace(img=rgb, mask=m))
    return objs


def learn_identity_on_cutouts(eng, scene, cutouts, cfg, seed: int, log: Optional[dict] = None):
    """M3 on the placed cut-outs. A slot without a cut-out gets a grey placeholder with an empty mask, which the masked
    loss ignores. Returns the identity tokens."""
    from ocsd.method import learn_identity
    objs = identity_objects(cutouts, cfg.height)
    blank = SimpleNamespace(img=np.full((cfg.height, cfg.height, 3), 255, np.uint8),
                            mask=np.zeros((cfg.height, cfg.height), bool))
    blank.mask[cfg.height // 2, cfg.height // 2] = True        # one pixel, so the crop helpers never see nothing
    objs = [o if o is not None else blank for o in objs]
    return learn_identity(eng, scene, objs, cfg, seed, log)


# ---------------------------------------------------------------------------------------------- M4 diffusion pass
def _resize_img(img, size):
    return img if img.shape[0] == size and img.shape[1] == size else cv2.resize(img, (size, size),
                                                                                interpolation=cv2.INTER_AREA)


def _resize_mask(m, size):
    if m.shape[0] == size and m.shape[1] == size:
        return np.asarray(m, bool)
    return cv2.resize(np.asarray(m, np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0


def scene_at(scene, size: int):
    """The scene with its sketch and object masks at size x size (the sampler's resolution)."""
    if scene.sketch.shape[0] == size and scene.sketch.shape[1] == size:
        return scene
    sk = cv2.resize(scene.sketch, (size, size), interpolation=cv2.INTER_AREA)
    sk = np.where(sk < 235, 0, 255).astype(np.uint8)
    objs = [dataclasses.replace(o, mask=_resize_mask(o.mask, size)) for o in scene.objects]
    return dataclasses.replace(scene, sketch=sk, objects=objs)


def schedule(T: int, hp: HarmonizeParams) -> Tuple[int, int, int]:
    """(start, k_hold, k_end) as DDIM indices: the pass runs start..T-1; objects re-imposed fully before k_hold,
    decaying until k_end, free after."""
    from ocsd.method import img2img_start
    start = img2img_start(T, hp.strength)
    n = T - start
    k_hold = start + int(round(hp.hold * n))
    k_end = max(k_hold, start + int(round(hp.release_end * n)))
    return start, min(k_hold, T), min(k_end, T)


def diffusion_pass(eng, scene, composite: np.ndarray, placed: Sequence[np.ndarray], cfg, hp: HarmonizeParams,
                   seed: int, id_tokens: Optional[List[str]], trace: Optional[dict] = None) -> np.ndarray:
    """One SD 1.5 img2img pass over the composite with the thesis OCSD's scene conditioning and a released object
    anchor. Returns an image the size of `composite`."""
    import torch
    from ocsd import method
    H = cfg.height
    lh = H // eng.vae_factor
    comp = _resize_img(composite, H)
    placed_h = [_resize_mask(m, H) for m in placed]
    scene = scene_at(scene, H)                        # no-op at 512 px (the paper setting)
    use_id = id_tokens is not None
    ctx = method.scene_cond(eng, scene, cfg, id_tokens, (comp, placed_h, np.any(placed_h, 0)))
    ts = eng.set_timesteps(cfg.steps)
    T = len(ts)
    start, k_hold, k_end = schedule(T, hp)
    eroded = method.erode_placed(placed_h, cfg.m4_erode_px)
    n_anchor = max(k_end - start, 0)
    masks = method.harmonized_masks(eroded, cfg.anchor_shrink, cfg.m4_feather_px, n_anchor, lh, eng.device,
                                    eng.dtype) if n_anchor and any(m.any() for m in eroded) else []
    energy = []
    with torch.no_grad(), method._SceneRun(eng, ctx, cfg, use_id):
        z0 = eng.to_latent(comp)
        noise = eng.randn(seed + hp.noise_offset, 1, H, H)
        z = eng.q_sample(z0, noise, ts[start])
        t_ref = float(ts[start])
        weights = []
        for idx in range(start, T):
            t = ts[idx]
            w = method.anchor_weight(idx, k_hold, k_end) if masks else 0.0
            weights.append(w)
            if w > 0:
                d = eng.q_sample(z0, noise, t) - z
                if cfg.m4_lowpass and idx >= k_hold:
                    d = method._lowpass(d.float(), cfg.m4_lowpass_sigma).to(z.dtype)
                z = z + (w * masks[idx - start]).to(z.dtype) * d
            eng.lora(use_id and idx >= cfg.m4_lora_start * T)
            eng.ctrl.bias_enabled = cfg.use_region_attn
            eng.ctrl.lambda_t = cfg.lambda0 * (float(t) / t_ref if t_ref else 1.0) ** cfg.gamma
            j = idx - start
            if cfg.use_energy and j < cfg.tau and any(ctx.en_groups):
                eta_j = cfg.eta * (1 - 0.5 * j / max(cfg.tau, 1))
                z, E = eng.energy_update(z, t, ctx.emb_g, ctx.en_groups, ctx.masks_lr, ctx.eot, cfg.beta, eta_j,
                                         ctx.control, ctx.omega, reduce=cfg.energy_reduce,
                                         grad_norm=cfg.energy_grad_norm)
                energy.append(E)
            eps = eng.cfg_eps(z, t, ctx.emb_g, ctx.emb_u, cfg.guidance, ctx.control, ctx.omega)
            z = eng.step(eps, t, z)
        out = eng.to_image(z)[0]
    if trace is not None:
        trace.update(start=start, k_hold=k_hold, k_end=k_end, steps=T, refine_steps=T - start, weights=weights,
                     prompt=ctx.text, identity=use_id)
    if out.shape[:2] != composite.shape[:2]:
        out = cv2.resize(out, (composite.shape[1], composite.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    return out


# ---------------------------------------------------------------------------------------------- M5(d) safety check
def robust_slots(gdino, scene, img) -> Tuple[np.ndarray, dict]:
    from tools import canonical_repair, grounded_rank
    ev = grounded_rank.evidence(gdino, scene, img)
    rob, _ = canonical_repair.strengths(ev)
    return np.asarray(rob, bool), ev


def safety_repair(gdino, scene, composite, out, placed, hp: HarmonizeParams):
    """Objects robustly found in the composite but lost after the pass get their composite pixels back. If objects are
    still lost, the composite is kept. Returns (image, info)."""
    rob0, _ = robust_slots(gdino, scene, composite)
    rob1, _ = robust_slots(gdino, scene, out)
    lost = rob0 & ~rob1
    info = dict(robust_composite=int(rob0.sum()), robust_pass=int(rob1.sum()), lost=[int(i) for i in np.nonzero(lost)[0]],
                action="kept")
    if not lost.any():
        return out, info
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * hp.repair_dilate_px + 1, 2 * hp.repair_dilate_px + 1))
    m = np.zeros(composite.shape[:2], np.float32)
    for i in np.nonzero(lost)[0]:
        m = np.maximum(m, cv2.dilate(np.asarray(placed[i], np.uint8), k).astype(np.float32))
    a = np.clip(cv2.GaussianBlur(m, (0, 0), hp.repair_feather_px), 0, 1)[..., None]
    fixed = np.clip(np.rint(out * (1 - a) + composite * a), 0, 255).astype(np.uint8)
    rob2, _ = robust_slots(gdino, scene, fixed)
    info.update(robust_repaired=int(rob2.sum()), repaired_pixels=float(a.sum()))
    if (rob0 & ~rob2).any():
        info["action"] = "composite"
        return composite.copy(), info
    info["action"] = "repaired"
    return fixed, info


def harmonize(eng, gdino, scene, composite, placed, cfg, hp: HarmonizeParams, seed: int,
              id_tokens: Optional[List[str]]):
    """The whole OCSD-H M4+M5 step on one v18 composite: (image, trace)."""
    trace = {}
    out = diffusion_pass(eng, scene, composite, placed, cfg, hp, seed, id_tokens if hp.use_identity else None, trace)
    if hp.repair:
        out, trace["repair"] = safety_repair(gdino, scene, composite, out, placed, hp)
    return out, trace
