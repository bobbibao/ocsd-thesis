"""Bounded M5 repair from compatible instances already present in the same generated image."""
import math
import re

import numpy as np

from tools import routed_generation as core
from tools.routed_placement import allowed_region, fit_donor


def qualifiers(obj):
    ignored = set(re.findall(r'[a-z]+', obj.cls.lower())) | {'a', 'an', 'the'}
    return tuple(word for word in re.findall(r'[a-z]+', obj.phrase.lower()) if word not in ignored)


def route(scene, state, margins):
    """Choose stronger same-class exemplars using the unmodified image for all ranks."""
    dets, check = state
    matched = core._found(check)
    options = []
    for target, obj in enumerate(scene.objects):
        needs = qualifiers(obj)
        compatible = [i for i in matched if i != target and scene.objects[i].cls == obj.cls
                      and (not needs or needs == qualifiers(scene.objects[i])) and margins[i] > margins[target]]
        if compatible:
            donor = min(compatible, key=lambda i: (-margins[i], i))
            detection = dets[check['matched'][donor][0]]
            options.append(dict(target=target, donor=donor, cls=obj.cls, donor_box=list(detection['box']),
                                target_missing=target not in matched, target_margin=margins[target],
                                donor_margin=margins[donor], advantage=margins[donor]-margins[target]))
    return sorted(options, key=lambda r: (not r['target_missing'], -r['advantage'], r['target'], r['donor']))[:2]


def segment(model, original, box):
    """Intersect SAM's highest IoU mask with the exact detector rectangle."""
    h, w = original.shape[:2]
    x0, y0, x1, y1 = box
    area = np.s_[max(0,math.floor(y0)):min(h,math.ceil(y1)), max(0,math.floor(x0)):min(w,math.ceil(x1))]
    raw = model(original, box)
    if raw.dtype != np.bool_ or raw.shape != (h,w):
        raise ValueError('Expected one Boolean full-scene SAM mask')
    clipped = np.zeros((h,w), bool)
    clipped[area] = raw[area]
    return clipped


def apply(scene, original, state, routes, donor_mask, gdino, margins):
    """Donor pixels are immutable; proposal validation and protection use each live accepted scene."""
    current = original
    steps = []
    for plan in routes:
        slot, src = plan['target'], plan['donor']
        before = set(core._found(state[1]))
        mask = donor_mask(src)
        step = dict(target=slot, donor=src, before=sorted(before), mask_pixels=int(mask.sum()), accepted=False)
        steps.append(step)
        if step['mask_pixels'] < 50:
            step['skip'] = 'insufficient SAM foreground'
            continue
        obj = scene.objects[slot]
        new, details = fit_donor(current, original, mask, obj.box, allowed_region(scene, slot, state))
        step.update(details)
        if not step['changed_pixels']:
            continue
        proposed_state = core._detect(gdino, scene, new, .35)
        found = set(core._found(proposed_state[1]))
        old_margin, new_margin = margins.score(current, obj), margins.score(new, obj)
        recovered = slot not in before and slot in found
        accepted = before <= found and (recovered or new_margin > old_margin)
        step.update(proposed=sorted(found), retained_all=before <= found, target_recovered=recovered,
                    margin_before=old_margin, margin_after=new_margin, accepted=accepted)
        if accepted:
            current, state = new, proposed_state
    return current, steps


def run_image(vis, scene, pixels):
    state = core._detect(vis, scene, pixels, .35)
    m = core._Margins(vis.clip, scene)
    scores = [m.score(pixels, o) for o in scene.objects]
    choices = route(scene, state, scores)
    masks = {r['donor']: segment(vis.sam, pixels, r['donor_box']) for r in choices}
    result, steps = apply(scene, pixels, state, choices, masks.__getitem__, vis, m)
    return result, dict(routes=choices, steps=steps)
