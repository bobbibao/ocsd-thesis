"""Object-centric SD1.5 recovery in M2/M5 for weakly grounded requests."""
from ocsd import method
from ocsd.sketch import sketch_to_control, square_crop
from tools import peer_instance, routed_generation as core
from tools.routed_placement import allowed_region, fit_donor


def targets(scene, state, margins):
    found = set(core._found(state[1]))
    return sorted(range(scene.n), key=lambda slot: (slot in found, margins[slot], slot))[:2]


def draw(engine, scene, slot, cfg):
    obj = scene.objects[slot]
    sketch, _ = square_crop(obj.sketch, obj.box, cfg.height, margin=.45)
    prompt = (f'A realistic studio catalog photograph of one {obj.phrase}, complete {obj.cls} centered '
              'in the frame, clear characteristic silhouette, soft directional light, plain light gray backdrop.')
    engine.lora(False)
    return method.sample(engine, [prompt], [2222+17*slot], cfg, engine.control_tensor(sketch_to_control(sketch)),
                         cn_scale=.55, cn_end=.65, steps=cfg.obj_steps, neg=cfg.obj_negative_prompt)[0]


def object_box(detector, rgb, obj):
    dets = detector(rgb, [obj.cls], thr=.25)
    return max(dets, key=lambda d:d['score'])['box'] if dets else None


def repair(vis, scene, source, selected, exemplar):
    state = core._detect(vis, scene, source, .35)
    margins = core._Margins(vis.clip, scene)
    current, audit = source, []
    for slot in selected:
        obj = scene.objects[slot]
        donor, mask = exemplar(slot)
        step = dict(slot=slot, accepted=False)
        audit.append(step)
        if mask is None or mask.sum() < 50:
            step['skip'] = 'no isolated object'
            continue
        proposal, detail = fit_donor(current, donor, mask, obj.box, allowed_region(scene,slot,state))
        step.update(detail)
        if not detail['changed_pixels']:
            continue
        new_state = core._detect(vis,scene,proposal,.35)
        before, after = (set(core._found(x[1])) for x in (state,new_state))
        margin_before, margin_after = (margins.score(x,obj) for x in (current,proposal))
        accept = (before <= after and slot in after and margin_after > margin_before)
        step.update(before=sorted(before), after=sorted(after), margin_before=margin_before,
                    margin_after=margin_after, accepted=accept)
        if accept:
            current, state = proposal, new_state
    return current, audit


def run_scene(engine, vis, scene, cfg, originals):
    bank = {}
    def exemplar(slot):
        if slot not in bank:
            rgb = draw(engine,scene,slot,cfg)
            box = object_box(vis.gdino,rgb,scene.objects[slot])
            mask = peer_instance.segment(vis.sam,rgb,box) if box is not None else None
            bank[slot] = (rgb,mask)
        return bank[slot]
    out = {}
    for seed, source in originals.items():
        state = core._detect(vis,scene,source,.35)
        margins = core._Margins(vis.clip,scene)
        selected = targets(scene,state,[margins.score(source,obj) for obj in scene.objects])
        out[seed] = repair(vis,scene,source,selected,exemplar)
    return out
