"""Frozen selective dense M2/M5 repair for a pair of production renders on a new scene."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from ocsd.data import QD_CLASSES
from ocsd.matching import consistency, verify_score
from ocsd.method import ObjectResult, compose_foreground, protect_regions, sample
from ocsd.provenance import digest
from ocsd.sketch import article, bbox_of, sketch_to_control, square_crop


def _framed_donor(engine, vis, scene, slot, cfg):
    """Sample draw index 1 alone, in its original scene-slot random stream."""
    obj = scene.objects[slot]
    sketch, info = square_crop(obj.sketch, obj.box, cfg.height, margin=.35)
    target, _ = square_crop((obj.mask * 255).astype(np.uint8), obj.box, cfg.height, margin=.35, fill=0)
    target = target > 127
    phrase = obj.phrase if cfg.use_user_phrase else obj.cls
    prompt = cfg.obj_prompt_tmpl.format(phrase=phrase, bg=scene.bg)
    prompt += f", one complete {obj.cls}, entire subject visible, empty space on all sides"
    draw_seed = 17 * slot + 1
    engine.lora(False)
    pixels = sample(engine, [prompt], [draw_seed], cfg, engine.control_tensor(sketch_to_control(sketch)),
                    cfg.obj_cn_scale, steps=cfg.obj_steps, neg=cfg.obj_negative_prompt, cn_end=cfg.obj_cn_end)[0]
    if pixels.shape != (cfg.height, cfg.width, 3) or pixels.dtype != np.uint8:
        raise ValueError("Invalid framed donor pixels")
    detections = vis.gdino(pixels, [obj.cls], thr=.25)
    box = max(detections, key=lambda d: d['score'])['box'] if detections else bbox_of(target)
    mask = vis.sam(pixels, box)
    fallback = int(mask.sum()) < 50
    if fallback:
        mask = target
    if mask.shape != target.shape or mask.dtype != np.bool_:
        raise ValueError("Invalid donor mask")
    donor = ObjectResult(pixels, mask, info, 0., 2, sketch, candidate_index=1)
    trace = dict(slot=slot, seed=draw_seed, crop_pixels_sha256=sha256(pixels.tobytes()).hexdigest(),
                 mask_pixels_sha256=sha256(mask.tobytes()).hexdigest(), fallback_box=not detections,
                 fallback_mask=fallback)
    return donor, trace


def _detect(vis, scene, pixels, threshold):
    dets = vis.gdino(pixels, [obj.cls for obj in scene.objects], thr=threshold)
    return dets, consistency(scene, dets, .10)


def _found(check):
    return [i for i, (matched, _) in enumerate(check['matched']) if matched >= 0]


def _propose(scene, cfg, pixels, targets, state, get_donor):
    dets, check = state
    objects = [None] * scene.n
    protected = list(check['matched'])
    for slot in targets:
        objects[slot] = get_donor(slot)
        protected[slot] = (-1, 0.)
    foreground, _, covered = compose_foreground(scene, objects, cfg)
    allowed = protect_regions(covered, [obj.mask for obj in scene.objects], {'matched': protected}, dets)
    image = np.where(allowed[..., None], foreground, pixels)
    audit = dict(targets=list(targets), covered=int(covered.sum()), allowed=int(allowed.sum()),
                 changed_pixels=int(np.any(image != pixels, axis=2).sum()))
    return image, audit


def _transition(before, after, step, *, local_margin=None):
    old, new = _found(before), _found(after)
    score_before, score_after = float(verify_score(before)), float(verify_score(after))
    retained = set(old) <= set(new)
    better = score_after > score_before
    if local_margin is not None:
        margin_before, margin_after = local_margin
        better = margin_after > margin_before
        step.update(margin_before=margin_before, margin_after=margin_after)
    accepted = bool(step['changed_pixels'] and retained and better)
    step.update(before=old, proposed=new, score_before=score_before, score_proposed=score_after,
                retained_all=retained, accepted=accepted)
    return accepted


class _Margins:
    """Identical vocabulary, crop geometry and single-crop CLIP calls to the H2 router."""

    def __init__(self, model, scene):
        self.model = model
        self.classes = sorted(set(QD_CLASSES.values()) | {obj.cls for obj in scene.objects})
        queries = [f"a photo of {article(cls)} {cls}." for cls in self.classes]
        self.text = model.text_emb([*queries, f"a photo of the scenery {scene.bg}."])

    def score(self, pixels, obj):
        crop, _ = square_crop(pixels, obj.box, 224, margin=.12)
        sims = (self.model.image_emb([crop]) @ self.text.T)[0].cpu().numpy()
        if not np.isfinite(sims).all():
            raise ValueError("Non-finite CLIP similarity for a routing crop")
        i = self.classes.index(obj.cls)
        return float(sims[i] - np.max(np.delete(sims, i)))


def _ranked_targets(margins, budget):
    return sorted(margins, key=lambda slot: (margins[slot], slot))[:budget]


def _generation_log(scene, seed, pixels, log, cfg):
    if ((log['sid'], log['seed'], log['n_obj']) != (scene.sid, seed, scene.n)
            or pixels.shape != (cfg.height, cfg.width, 3) or pixels.dtype != np.uint8):
        raise ValueError("Selected generation log and image have incompatible identities or dimensions")
    mode = log['cfg']['m5_repair_donor']
    if log['method'] != 'ocsd_' + mode + '_donor' or mode not in ('primary', 'alternate'):
        raise ValueError("Expected a selected dense production donor arm")
    if digest(log['cfg']) != digest(cfg.replace(m5_repair_donor=mode).to_dict()):
        raise ValueError("Selected donor settings differ from the frozen configuration")


def run_scene(engine, vis, scene, cfg, starts, *, acceptance, extra_slot_budget=2):
    """Return {seed: {baseline, first_two, candidate, audit}} for two selected byte-verified images.

    starts maps seeds 0 and 1 to (RGB uint8 image, generation log) from the paired
    primary/alternate runs. The caller verifies their original PNG checksums and
    performs the fixed internal arm selection before calling. One candidate policy
    applies to every item. Donor samples are reused across seeds and both stages.
    """
    if acceptance not in ('strict', 'clip') or type(extra_slot_budget) != int or extra_slot_budget < 0:
        raise ValueError("Specify a frozen acceptance rule and non-negative integer slot budget")
    if (set(starts) != {0, 1} or scene.n < 8 or cfg.K != 2 or cfg.m2_per_seed or cfg.obj_steps != 20
            or cfg.verify_thr != .35 or (cfg.height, cfg.width) != (512, 512)):
        raise ValueError("Expected the frozen dense study configuration and both seeds 0 and 1")

    donors, donor_costs = {}, {}
    def get_donor(slot):
        if slot not in donors:
            start = perf_counter()
            donors[slot], donor_costs[slot] = _framed_donor(engine, vis, scene, slot, cfg)
            donor_costs[slot]['seconds'] = perf_counter() - start
        return donors[slot]

    margins = None
    output = {}
    for seed in (0, 1):
        start = perf_counter()
        pixels, log = starts[seed]
        _generation_log(scene, seed, pixels, log, cfg)
        state = _detect(vis, scene, pixels, cfg.verify_thr)
        missing = sorted(set(range(scene.n)) - set(_found(state[1])))
        if missing != sorted(log['donor_repair']['final_missing_ids']):
            raise ValueError(f"GDINO changed the selected image's original missing slots for {scene.sid}/{seed}")
        baseline = pixels
        stage1 = dict(targets=missing, changed_pixels=0, accepted=False)
        previously_sampled = set(donors)
        if missing:
            proposal, stage1 = _propose(scene, cfg, pixels, missing, state, get_donor)
            proposed_state = _detect(vis, scene, proposal, cfg.verify_thr)
            if _transition(state[1], proposed_state[1], stage1):
                baseline, state = proposal, proposed_state
        stage1['new_donor_slots'] = sorted(set(donors) - previously_sampled)
        stage1['seconds'] = perf_counter() - start

        start = perf_counter()
        previously_sampled = set(donors)
        eligible = sorted(set(_found(state[1])) - set(missing))
        rankings = {}
        if eligible and extra_slot_budget:
            if margins is None:
                margins = _Margins(vis.clip, scene)
            rankings = {slot: margins.score(baseline, scene.objects[slot]) for slot in eligible}
        selected = _ranked_targets(rankings, extra_slot_budget)
        current = first_two = baseline
        steps = []
        for rank, slot in enumerate(selected, 1):
            proposal, step = _propose(scene, cfg, current, [slot], state, get_donor)
            proposed_state = _detect(vis, scene, proposal, cfg.verify_thr)
            local = None
            if acceptance == 'clip':
                obj = scene.objects[slot]
                prior_margin = rankings[slot] if current is baseline else margins.score(current, obj)
                local = (prior_margin, margins.score(proposal, obj))
            if _transition(state[1], proposed_state[1], step, local_margin=local):
                current, state = proposal, proposed_state
            if rank <= 2:
                first_two = current
            steps.append(step)
        new_slots = sorted(set(donors) - previously_sampled)
        accessed = sorted(set(missing) | set(selected))
        audit = dict(sid=scene.sid, seed=seed, selected_arm=log['method'], source_png_sha256=log['sha256'],
                     source_pixels_sha256=sha256(pixels.tobytes()).hexdigest(), stage1=stage1,
                     acceptance=acceptance, extra_slot_budget=extra_slot_budget,
                     eligible=eligible, initial_margins=rankings, selected=selected, steps=steps,
                     stage2_new_donor_slots=new_slots, stage2_seconds=perf_counter() - start,
                     donors=[donor_costs[slot] for slot in accessed])
        output[seed] = dict(baseline=baseline, first_two=first_two, candidate=current, audit=audit)
    return output
