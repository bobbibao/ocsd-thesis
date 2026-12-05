"""Redraw each remaining internally missing slot once with a fresh seed on H2."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import types

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import cv2
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = PARENT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PARENT))
from donors import object_patch, pilot, metal
from repair import infer, matches, scene_data, summarize, write_image
from ocsd import dense_study, method
from ocsd.provenance import atomic_json, file_hash
from ocsd.sketch import bbox_of, square_crop
from ocsd.vision import GroundingDINO, OWLv2, SAM
from tools.routed_generation import _propose
from tools.verify_m2_replay import WEIGHTS

FILES = ['clip_accept_decisions.json', 'clip_accept_tree.json', 'clip_accept_protocol.json']
RULE = dict(
    scope="Six H2 development sketches and both image seeds. Start at the frozen two-slot CLIP endpoint.",
    route="Use all currently missing IDs in the accepted two-slot GDINO state, ascending by original slot index. Skip a planned target if an earlier accepted proposal already recovered it.",
    donor="One new raw framed M2 sampling call per distinct (scene,slot), shared across scene seeds. Seed 1009 + 17*slot + 1. Use margin .35, existing whole-object prompt, SD1.5 + ControlNet, 20 DDIM steps. Crop GDINO .25 and SAM, with the standard fallbacks.",
    placement="Use the original M4 placement and protect other currently GDINO-matched masks and detection boxes. No additional denoising.",
    acceptance="Require changed pixels, the newly matched target and retention of every previously matched instance under full-image GDINO .35 / IoU .10. No CLIP or OWLv2 input.",
    measurement="Freeze decisions and final PNG digests for all 12 images before OWLv2. Reproduce baseline per-slot under OWLv2 .30 / IoU .10; use the published mean of seed means per scene, gains, losses and the paired scene-bootstrap interval.",
)


def read(path):
    return json.loads(path.read_bytes())


def bind(path, obj):
    if path.exists() and read(path) != obj:
        raise ValueError(f'Frozen file differs: {path.name}')
    atomic_json(path, obj)


def rgb(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f'Pixel file changed: {path.name}')
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))


def route():
    trees = read(PARENT / 'clip_accept_tree.json')
    dec = read(PARENT / 'clip_accept_decisions.json')
    if dec['tree_sha256'] != file_hash(PARENT / 'clip_accept_tree.json'):
        raise ValueError('Two-slot endpoint belongs to another state tree')
    t = {(r['sid'], r['seed']): r for r in trees['cases']}
    cases = []
    for r in dec['cases']:
        k = r['sid'], r['seed']
        entry = t[k]
        node = entry['nodes'][r['final_node']]
        path = f"clip_accept_states/{k[0]}_s{k[1]}_{r['final_node']}.png"
        if node['sha256'] != r['final_sha256'] or file_hash(PARENT / path) != node['sha256']:
            raise ValueError(f'Invalid starting image for {k}')
        missing = sorted(set(range(entry['n'])) - set(node['slots']))
        cases.append(dict(sid=k[0], seed=k[1], n=entry['n'], input_path=path,
                          sha256=node['sha256'], matched=node['slots'], missing=missing))
    if len(cases) != 12 or {k for k in t} != {(p.name, s) for p in dense_study.pilot_scenes(2) for s in (0, 1)}:
        raise ValueError('Incomplete H2 panel')
    targets = sorted({(r['sid'], i) for r in cases for i in r['missing']})
    return dict(cases=cases, targets=[dict(sid=sid, slot=i, sample_seed=1010 + 17*i) for sid, i in targets])


def contract():
    return dict(**RULE, source_files={k: file_hash(PARENT/k) for k in FILES},
                code={str(p.relative_to(ROOT)): file_hash(p) for p in
                      (Path(__file__), PARENT/'donors.py', PARENT/'repair.py', Path(pilot.__file__),
                       Path(metal.__file__), ROOT/'tools/routed_generation.py', ROOT/'ocsd/method.py')},
                checkpoints={'gdino': WEIGHTS['gdino'], 'sam': metal.MODEL_SHA['masks'], 'owlv2': WEIGHTS['owlv2'],
                             'sd_controlnet': read(PARENT.parent/'m2_h2_replay/generation_protocol.json')['files']})


def lock():
    bind(HERE/'protocol.json', contract())
    bind(HERE/'route.json', dict(protocol_sha256=file_hash(HERE/'protocol.json'), **route()))


def stage_donors(stage, weights, plan, scenes, cfg):
    checkpoint = contract()['checkpoints']
    if stage == 'draws':
        if any(file_hash(weights / k) != h for k, h in checkpoint['sd_controlnet'].items()):
            raise ValueError('SD1.5 or ControlNet checkpoint differs')
        model = pilot.load_engine(weights)
        model.lora(False)
    else:
        if file_hash(weights/'model.safetensors') != checkpoint['gdino' if stage == 'boxes' else 'sam']:
            raise ValueError('Wrong detector or SAM checkpoint')
        model = (GroundingDINO if stage == 'boxes' else SAM)('mps', str(weights))
        if stage == 'masks':
            model.proc = metal.Processor(model.proc)
            for i in model.model.config.vision_config.global_attn_indexes:
                layer = model.model.vision_encoder.layers[i].attn
                layer.forward = types.MethodType(metal.split_heads, layer)
    prior_path = HERE/({'masks':'boxes','boxes':'draws'}.get(stage, 'route')+'.json')
    previous = {} if stage == 'draws' else {
        (r['sid'], r['slot']):r for r in read(prior_path)['rows']}
    rows = []
    for r in plan['targets']:
        sid, slot = r['sid'], r['slot']
        scene = scenes[sid]
        obj = scene.objects[slot]
        _, target, prompt, control = object_patch(scene, slot, cfg)
        filename = f'{sid}_{slot}.png'
        crop = HERE/'crops'/filename
        record = dict(**r, filename=filename)
        if stage == 'draws':
            image = method.sample(model, [prompt], [r['sample_seed']], cfg, model.control_tensor(control),
                                  cfg.obj_cn_scale, steps=cfg.obj_steps, neg=cfg.obj_negative_prompt,
                                  cn_end=cfg.obj_cn_end)[0]
            if image.shape != (512,512,3) or image.dtype != np.uint8 or image.std() < 1:
                raise ValueError('Invalid redraw')
            record.update(sha256=write_image(crop, image), prompt=prompt)
        else:
            prev = previous[sid, slot]
            image = rgb(crop, prev['sha256'])
            record['sha256'] = prev['sha256']
            if stage == 'boxes':
                dets = model(image, [obj.cls], thr=.25)
                box = max(dets, key=lambda d:d['score'])['box'] if dets else bbox_of(target)
                record.update(box=list(map(float,box)), fallback_box=not dets)
            else:
                mask = model(image, prev['box'])
                fallback = int(mask.sum()) < 50
                if fallback:
                    mask = target
                record.update(mask_sha256=write_image(HERE/'masks'/filename, np.uint8(mask)*255),
                              fallback_mask=fallback)
        rows.append(record)
        print(stage, sid, slot, flush=True)
        torch.mps.synchronize()
        torch.mps.empty_cache()
    atomic_json(HERE/(stage+'.json'), dict(previous_sha256=file_hash(prior_path),
                route_sha256=file_hash(HERE/'route.json'), rows=rows))


def repair(weights, plan, scenes, cfg):
    if file_hash(weights/'model.safetensors') != WEIGHTS['gdino']:
        raise ValueError('Wrong GDINO weights')
    model = GroundingDINO('mps', str(weights))
    masks = read(HERE/'masks.json')
    records = {(r['sid'],r['slot']):r for r in masks['rows']}
    @lru_cache(maxsize=64)
    def donor(sid, i):
        row = records[sid, i]
        p = HERE/'masks'/row['filename']
        if file_hash(p) != row['mask_sha256']:
            raise ValueError('Redraw mask changed')
        with Image.open(p) as im:
            mask = np.array(im.convert('L')) > 127
        obj = scenes[sid].objects[i]
        sketch, info = square_crop(obj.sketch, obj.box, 512, margin=.35)
        return method.ObjectResult(rgb(HERE/'crops'/row['filename'], row['sha256']), mask, info, 0., 1, sketch)
    decisions = []
    for row in plan['cases']:
        sid, seed = row['sid'], row['seed']
        scene = scenes[sid]
        source = current = rgb(PARENT/row['input_path'], row['sha256'])
        state = infer(model, scene, current, .35)
        if matches(state[1]) != row['matched']:
            raise ValueError(f'Different GDINO starting matches in {sid}/{seed}')
        attempts = []
        for i in row['missing']:
            before = matches(state[1])
            if i in before:
                attempts.append(dict(slot=i, skipped=True))
                continue
            proposed, audit = _propose(scene, cfg, current, [i], state, lambda slot: donor(sid,slot))
            after_state = infer(model,scene,proposed,.35)
            after = matches(after_state[1])
            accepted = bool(audit['changed_pixels'] and i in after and set(before) <= set(after))
            attempts.append(dict(slot=i, before=before, after=after, accepted=accepted, **audit))
            if accepted:
                current, state = proposed, after_state
        final_file = f'finals/{sid}_s{seed}.png'
        decisions.append(dict(sid=sid, seed=seed, input_sha256=row['sha256'], attempts=attempts,
                              final=final_file, final_sha256=write_image(HERE/final_file, current),
                              final_gdino=matches(state[1]), changed=not np.array_equal(source, current)))
    atomic_json(HERE/'decisions.json', dict(rows=decisions, masks_sha256=file_hash(HERE/'masks.json'),
                route_sha256=file_hash(HERE/'route.json')))


def score(weights, plan, scenes):
    if file_hash(weights/'model.safetensors') != WEIGHTS['owlv2']:
        raise ValueError('Wrong OWLv2 weights')
    decisions = read(HERE/'decisions.json')
    baseline_report = read(PARENT/'clip_accept_result.json')
    baseline = {(r['sid'],r['seed']):r for r in baseline_report['rows']}
    ds = {(d['sid'],d['seed']):d for d in decisions['rows']}
    if decisions['route_sha256'] != file_hash(HERE/'route.json') or len(ds) != 12:
        raise ValueError('Incomplete or stale decisions')
    model = OWLv2('mps', str(weights))
    observations = []
    for row in plan['cases']:
        k = row['sid'], row['seed']
        scene, dec = scenes[k[0]], ds[k]
        source = rgb(PARENT/row['input_path'], row['sha256'])
        end = rgb(HERE/dec['final'],dec['final_sha256'])
        a = matches(infer(model, scene, source, .3)[1])
        if a != baseline[k]['clip_accept']:
            raise ValueError(f'OWLv2 failed to reproduce two-slot source {k}')
        b = a if np.array_equal(source,end) else matches(infer(model,scene,end,.3)[1])
        observations.append(dict(sid=k[0],seed=k[1],n=scene.n,baseline=a,redraw=b,
                                 targeted=row['missing'], gained=sorted(set(b)-set(a)), lost=sorted(set(a)-set(b))))
    report = {arm:summarize(observations,arm) for arm in ('baseline','redraw')}
    attempts = [a for row in decisions['rows'] for a in row['attempts'] if not a.get('skipped')]
    budget = dict(targets=sum(len(r['missing']) for r in plan['cases']), unique_draws=len(plan['targets']),
                  attempted=len(attempts), accepted=sum(a['accepted'] for a in attempts),
                  targeted_owl_misses_before=sum(len(set(r['targeted'])-set(r['baseline'])) for r in observations))
    atomic_json(HERE/'result.json',dict(decisions_sha256=file_hash(HERE/'decisions.json'),
                measurements=report, budget=budget, rows=observations))
    print(report, budget, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('lock','draws','boxes','masks','repair','score'))
    parser.add_argument('weights',type=Path,nargs='?')
    args=parser.parse_args()
    if args.stage == 'lock':
        lock()
        sys.exit()
    if read(HERE/'protocol.json') != contract():
        raise ValueError('Experiment differs from design lock')
    plan=read(HERE/'route.json')
    if plan != dict(protocol_sha256=file_hash(HERE/'protocol.json'), **route()):
        raise ValueError('Targets changed')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.mps.set_per_process_memory_fraction(.46)
    scenes = scene_data()
    cfg = dense_study.configurations(dense_study.references()[0],fixed=True)[dense_study.ALTERNATE]
    begin = perf_counter()
    if args.stage in ('draws','boxes','masks'):
        stage_donors(args.stage,args.weights,plan,scenes,cfg)
    elif args.stage == 'repair':
        repair(args.weights,plan,scenes,cfg)
    else:
        score(args.weights,plan,scenes)
    stamp=HERE/'timing.json'
    times = read(stamp) if stamp.exists() else {}
    times[args.stage] = perf_counter() - begin
    atomic_json(stamp,times)
