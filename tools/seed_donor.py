"""Registered same-slot transfer between two immutable OCSD outputs for the same sketch."""
from math import ceil, floor

import cv2
import numpy as np

from tools import routed_generation as core
from tools.routed_placement import allowed_region


def auxiliary_seed(seed):
    return seed ^ 1


def prepare(vis, scene, pixels, margins):
    state = core._detect(vis, scene, pixels, .35)
    scores = [margins.score(pixels, obj) for obj in scene.objects]
    return state, scores


def routes(state, scores, donor_state, donor_scores):
    matched = set(core._found(state[1]))
    proposals = []
    for slot in core._found(donor_state[1]):
        advantage = donor_scores[slot] - scores[slot]
        if slot not in matched or advantage > 0:
            proposals.append(dict(slot=slot, missing=slot not in matched, advantage=advantage))
    proposals.sort(key=lambda p: (not p['missing'], -p['advantage'], p['slot']))
    return proposals[:2]


def transfer(scene, slot, current, donor, state, donor_state):
    # The registered crops already share a camera and spatial coordinates.
    h, w = current.shape[:2]
    box = scene.objects[slot].box
    x0, y0 = max(0, floor(box[0])), max(0, floor(box[1]))
    x1, y1 = min(w, ceil(box[2])), min(h, ceil(box[3]))
    keep = np.zeros((h,w), np.uint8)
    if x1 <= x0 or y1 <= y0:
        return current.copy()
    keep[y0:y1, x0:x1] = 1
    keep &= allowed_region(scene, slot, state) & allowed_region(scene, slot, donor_state)
    distance = cv2.distanceTransform(keep, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    feather = max(1, round(.06 * min(x1-x0, y1-y0)))
    alpha = np.minimum(distance / feather, 1.)[..., None]
    return np.rint(current * (1. - alpha) + donor * alpha).clip(0,255).astype(np.uint8)


def apply(vis, scene, pixels, donor, own_info, aux_info, margins):
    state, start_scores = own_info
    donor_state, donor_scores = aux_info
    plans = routes(state, start_scores, donor_state, donor_scores)
    steps = []
    current = pixels
    for p in plans:
        slot = p['slot']
        before = set(core._found(state[1]))
        new = transfer(scene, slot, current, donor, state, donor_state)
        step = dict(**p, before=sorted(before), changed_pixels=int(np.any(current != new,axis=-1).sum()), accepted=False)
        steps.append(step)
        if not step['changed_pixels']:
            continue
        next_state = core._detect(vis, scene, new, .35)
        after = set(core._found(next_state[1]))
        old_margin, new_margin = (margins.score(im, scene.objects[slot]) for im in (current,new))
        recovered = slot not in before and slot in after
        accepted = before <= after and (recovered or new_margin > old_margin)
        step.update(after=sorted(after), old_margin=old_margin, new_margin=new_margin, recovered=recovered, accepted=accepted)
        if accepted:
            current, state = new, next_state
    return current, dict(steps=steps)


def run_pair(vis, scene, originals):
    """Compute both requested outputs together when their predetermined auxiliary seeds coincide."""
    if len(originals) != 2 or any(auxiliary_seed(s) not in originals for s in originals):
        raise ValueError('Expected the requested seed and its bitwise-XOR-1 auxiliary seed')
    margins = core._Margins(vis.clip, scene)
    evidence = {s:prepare(vis,scene,im,margins) for s,im in originals.items()}
    return {s:apply(vis, scene, im, originals[auxiliary_seed(s)], evidence[s], evidence[auxiliary_seed(s)], margins)
            for s,im in originals.items()}
