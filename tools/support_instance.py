"""Retrieve a compatible, verified foreground from frozen development renders for bounded M5 repair."""
from pathlib import Path

import numpy as np
from PIL import Image

from ocsd.provenance import file_hash
from tools import peer_instance, routed_generation as core
from tools.routed_placement import allowed_region, fit_donor


def route(scene, state, margins, bank):
    plans = []
    matched = set(core._found(state[1]))
    for slot, obj in enumerate(scene.objects):
        if slot in matched and margins[slot] >= 0:
            continue
        x0, y0, x1, y1 = obj.box
        aspect = (x1 - x0) / max(1., y1 - y0)
        need = peer_instance.qualifiers(obj)
        donors = [item for item in bank
                  if item['sid'] != scene.sid and item['cls'] == obj.cls
                  and (not need or tuple(item['qualifiers']) == need)
                  and .5 <= aspect / item['aspect'] <= 2.
                  and item['margin'] > max(0., margins[slot])]
        if not donors:
            continue
        chosen = min(donors, key=lambda r: (-r['margin'], r['key']))
        plans.append(dict(slot=slot, donor=chosen['key'], missing=slot not in matched,
                          advantage=chosen['margin'] - margins[slot]))
    return sorted(plans, key=lambda p:(not p['missing'], -p['advantage'], p['slot']))[:2]


def run_image(vis, scene, source, bank, directory):
    state = core._detect(vis,scene,source,.35)
    m = core._Margins(vis.clip,scene)
    margins = [m.score(source,obj) for obj in scene.objects]
    chosen = route(scene,state,margins,bank)
    by_key = {r['key']:r for r in bank}
    current = source
    steps = []
    for p in chosen:
        slot = p['slot']
        obj = scene.objects[slot]
        item = by_key[p['donor']]
        exemplar = Path(directory) / item['file']
        if file_hash(exemplar) != item['sha256']:
            raise ValueError('Development exemplar changed')
        with Image.open(exemplar) as image:
            rgba = np.asarray(image.convert('RGBA'))
        new, placement = fit_donor(current, rgba[:,:,:3], rgba[:,:,3]>0, obj.box, allowed_region(scene,slot,state))
        before = set(core._found(state[1]))
        step = dict(**p, **placement, before=sorted(before), accepted=False)
        steps.append(step)
        if not placement['changed_pixels']:
            continue
        next_state = core._detect(vis,scene,new,.35)
        after = set(core._found(next_state[1]))
        old_margin, new_margin = (m.score(im,obj) for im in (current,new))
        recovered = slot not in before and slot in after
        accepted = before <= after and (recovered or new_margin > old_margin)
        step.update(after=sorted(after), new_margin=new_margin, old_margin=old_margin, accepted=accepted)
        if accepted:
            current, state = new, next_state
    return current, dict(initial_margins=margins, choices=chosen, steps=steps)
