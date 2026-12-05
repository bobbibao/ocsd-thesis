"""Apply the H2-developed policy to unseen selected renders without consulting the score detector."""
from hashlib import sha256
from time import perf_counter

import numpy as np

from ocsd import method
from ocsd.sketch import bbox_of, sketch_to_control, square_crop
from tools import routed_generation as core


def fresh_donor(eng, vis, scene, slot, cfg):
    obj = scene.objects[slot]
    crop, info = square_crop(obj.sketch, obj.box, cfg.height, margin=.35)
    mask, _ = square_crop(np.uint8(obj.mask) * 255, obj.box, cfg.height, margin=.35, fill=0)
    target = mask > 127
    phrase = obj.phrase if cfg.use_user_phrase else obj.cls
    prompt = cfg.obj_prompt_tmpl.format(phrase=phrase, bg=scene.bg)
    prompt += f", one complete {obj.cls}, entire subject visible, empty space on all sides"
    seed = 1010 + 17 * slot
    eng.lora(False)
    pixels = method.sample(eng, [prompt], [seed], cfg, eng.control_tensor(sketch_to_control(crop)),
                           cfg.obj_cn_scale, steps=cfg.obj_steps, neg=cfg.obj_negative_prompt, cn_end=cfg.obj_cn_end)[0]
    dets = vis.gdino(pixels, [obj.cls], thr=.25)
    box = max(dets, key=lambda d:d['score'])['box'] if dets else bbox_of(target)
    mask = vis.sam(pixels, box)
    fallback = int(mask.sum()) < 50
    if fallback:
        mask = target
    trace = dict(slot=slot, seed=seed, crop_pixels_sha256=sha256(pixels.tobytes()).hexdigest(),
                 mask_pixels_sha256=sha256(mask.tobytes()).hexdigest(), fallback_box=not dets, fallback_mask=fallback)
    return method.ObjectResult(pixels, mask, info, 0., 1, crop), trace


def redraw_missing(vis, scene, cfg, image, state, donor):
    targets = sorted(set(range(scene.n)) - set(core._found(state[1])))
    steps = []
    for slot in targets:
        before = set(core._found(state[1]))
        if slot in before:
            steps.append(dict(slot=slot, skipped=True))
            continue
        proposed, audit = core._propose(scene, cfg, image, [slot], state, lambda i:donor('fresh', i))
        next_state = core._detect(vis, scene, proposed, cfg.verify_thr)
        after = set(core._found(next_state[1]))
        accepted = bool(audit['changed_pixels'] and slot in after and before <= after)
        steps.append(dict(slot=slot, before=sorted(before), after=sorted(after), accepted=accepted, **audit))
        if accepted:
            image, state = proposed, next_state
    return image, state, steps


def fit_missing(vis, scene, cfg, image, state, donor):
    from tools.routed_placement import allowed_region, choose_refit, fit_donor
    targets = sorted(set(range(scene.n)) - set(core._found(state[1])))
    margins = core._Margins(vis.clip, scene) if targets else None
    steps = []
    for slot in targets:
        before = set(core._found(state[1]))
        if slot in before:
            steps.append(dict(slot=slot, skipped=True))
            continue
        obj = scene.objects[slot]
        margin = margins.score(image, obj)
        allowed = allowed_region(scene, slot, state)
        candidates, records = {}, []
        for name in ('original','fresh'):
            ref = donor(name, slot)
            pixels, detail = fit_donor(image, ref.img, ref.mask, obj.box, allowed)
            next_state = core._detect(vis, scene, pixels, cfg.verify_thr)
            found = set(core._found(next_state[1]))
            records.append(dict(donor=name, margin=margins.score(pixels, obj), retained_all=before<=found,
                                target_matched=slot in found, **detail))
            candidates[name] = pixels, next_state
        choice = choose_refit(margin, records)
        steps.append(dict(slot=slot, before=sorted(before), initial_margin=margin, selected=choice, candidates=records))
        if choice is not None:
            image, state = candidates[choice]
    return image, state, steps


def run_scene(engine, vis, scene, cfg, starts, *, acceptance, extra_slot_budget, redraw=False, align=False):
    if type(redraw) is not bool or type(align) is not bool or (align and not redraw):
        raise ValueError('Alignment requires the preceding redraw stage')
    results = core.run_scene(engine, vis, scene, cfg, starts, acceptance=acceptance, extra_slot_budget=extra_slot_budget)
    bank, traces = {}, {}
    archived = {r['slot']:r for output in results.values() for r in output['audit']['donors']}

    def donor(name, slot):
        key = name, slot
        if key not in bank:
            start = perf_counter()
            fn = fresh_donor if name == 'fresh' else core._framed_donor
            bank[key], trace = fn(engine, vis, scene, slot, cfg)
            trace['seconds'] = perf_counter() - start
            trace['donor'] = name
            if name == 'original' and slot in archived:
                for field in ('crop_pixels_sha256', 'mask_pixels_sha256'):
                    if archived[slot][field] != trace[field]:
                        raise ValueError('Repeated original donor differs from its recorded pixels')
            traces[key] = trace
        return bank[key]

    for result in results.values():
        audit = result['audit']
        image = result['before_redraw'] = result['candidate']
        audit.update(redraw_seconds=0., align_seconds=0., redraw_steps=[], align_steps=[])
        previous = set(bank)
        if redraw:
            start = perf_counter()
            state = core._detect(vis, scene, image, cfg.verify_thr)
            image, state, audit['redraw_steps'] = redraw_missing(vis, scene, cfg, image, state, donor)
            audit['redraw_seconds'] = perf_counter() - start
        result['after_redraw'] = image
        if align:
            start = perf_counter()
            image, state, audit['align_steps'] = fit_missing(vis, scene, cfg, image, state, donor)
            audit['align_seconds'] = perf_counter() - start
        audit['additional_draws'] = [traces[key] for key in sorted(set(bank) - previous)]
        result['candidate'] = image
    return results
