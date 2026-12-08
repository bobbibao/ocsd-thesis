"""Render additional OCSD samples with their true seeds, including the frozen four-slot and peer repair."""
from hashlib import sha256
import gc
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from ocsd.data import load_scene
from ocsd.provenance import atomic_json, digest, file_hash
from tools import donor_replay, peer_instance, routed_candidate, routed_generation as core
from tools.peer_holdout import read

SEEDS = (2, 3)


def image_path(folder, sid, seed):
    return Path(folder) / 'auxiliary' / 'finals' / f'{sid}_s{seed}.png'


def _decisions(folder, sid):
    return Path(folder) / 'auxiliary' / 'decisions' / f'{sid}.json'


def _seed_pair(seeds):
    if len(seeds) != 2 or len(set(seeds)) != 2 or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError('Expected two distinct nonnegative integer generation seeds')
    return tuple(seeds)


def _ranked_repair(vis, scene, cfg, pixels, log, seed, get_donor, margins):
    core._generation_log(scene, seed, pixels, log, cfg)
    state = core._detect(vis, scene, pixels, cfg.verify_thr)
    missing = sorted(set(range(scene.n)) - set(core._found(state[1])))
    if missing != sorted(log['donor_repair']['final_missing_ids']):
        raise ValueError(f'GDINO and the original generation record disagree for {scene.sid}/{seed}')
    current = pixels
    grouped = dict(targets=missing, changed_pixels=0, accepted=False)
    if missing:
        proposal, grouped = core._propose(scene, cfg, pixels, missing, state, get_donor)
        proposed_state = core._detect(vis, scene, proposal, cfg.verify_thr)
        if core._transition(state[1], proposed_state[1], grouped):
            current, state = proposal, proposed_state
    baseline = current
    eligible = sorted(set(core._found(state[1])) - set(missing))
    rankings = {i: margins.score(baseline, scene.objects[i]) for i in eligible}
    selected = core._ranked_targets(rankings, 4)
    steps = []
    for slot in selected:
        proposal, step = core._propose(scene, cfg, current, [slot], state, get_donor)
        proposed_state = core._detect(vis, scene, proposal, cfg.verify_thr)
        obj = scene.objects[slot]
        before = rankings[slot] if current is baseline else margins.score(current, obj)
        if core._transition(state[1], proposed_state[1], step, local_margin=(before, margins.score(proposal,obj))):
            current, state = proposal, proposed_state
        steps.append(step)
    return current, dict(seed=seed, selected_arm=log['method'], source_png_sha256=log['sha256'],
                         source_pixels_sha256=sha256(pixels.tobytes()).hexdigest(), stage1=grouped,
                         selected=selected, initial_margins={str(i):v for i,v in rankings.items()}, steps=steps)


def complete_scene(engine, vis, scene, cfg, starts, seeds=SEEDS):
    """Complete both selected raw renders using the existing fixed-order correction and peer policy."""
    seeds = _seed_pair(seeds)
    if (set(starts) != set(seeds) or scene.n < 8 or cfg.K != 2 or cfg.m2_per_seed or cfg.obj_steps != 20
            or cfg.verify_thr != .35 or (cfg.height,cfg.width) != (512,512)):
        raise ValueError('Expected complete raw auxiliary renders and frozen dense settings')
    banks, donor_records = {}, {}
    def donor(kind, slot):
        key = (kind, slot)
        if key not in banks:
            fn = core._framed_donor if kind == 'original' else routed_candidate.fresh_donor
            banks[key], donor_records[key] = fn(engine, vis, scene, slot, cfg)
        return banks[key]

    margins = core._Margins(vis.clip, scene)
    outputs = {}
    for seed in seeds:
        pixels, log = starts[seed]
        image, audit = _ranked_repair(vis, scene, cfg, pixels, log, seed, lambda i:donor('original',i), margins)
        outputs[seed] = dict(image=image, audit=audit)
    for result in outputs.values():
        image = result['image']
        state = core._detect(vis, scene, image, cfg.verify_thr)
        image, _, redraw = routed_candidate.redraw_missing(vis, scene, cfg, image, state, donor)
        result['audit']['redraw_steps'] = redraw
        result['audit']['four_redraw_pixels_sha256'] = sha256(image.tobytes()).hexdigest()
        result['image'], result['audit']['peer'] = peer_instance.run_image(vis, scene, image)
    draws = [dict(kind=kind, **record) for (kind,_),record in sorted(donor_records.items())]
    return outputs, draws


def raw_choices(folder, scene, cfgs, seeds):
    choices = {}
    for seed in seeds:
        sources = {}
        logs = []
        for arm in donor_replay.DONORS:
            stem = Path(folder)/'outputs/quickdraw'/arm/f'{scene.sid}_s{seed}'
            meta = stem.with_suffix('.json')
            entry = read(meta)
            image = stem.with_suffix('.png')
            if ((entry['sid'],entry['seed'],entry['n_obj'],entry['method']) != (scene.sid,seed,scene.n,arm)
                    or digest(entry['cfg']) != digest(cfgs[arm].to_dict()) or entry['sha256'] != file_hash(image)):
                raise ValueError(f'Changed source for {scene.sid}/{seed}/{arm}')
            logs.append(entry)
            sources[arm] = dict(image_sha256=entry['sha256'], log_sha256=file_hash(meta))
        selected, internal = donor_replay.select_donor(*logs)
        choices[str(seed)] = dict(seed=seed, selected=selected, internal_scores=internal, sources=sources)
    return choices


def _receipt_inputs(folder, scene):
    """Bind a completed render to the actual sketch, slot annotations and registered runtime."""
    def plane(array):
        return (array.shape, str(array.dtype), sha256(array.tobytes()).hexdigest())

    objects = [(o.cls,o.phrase,o.box,plane(o.sketch),plane(o.mask)) for o in scene.objects]
    scene_sha = digest((scene.sid,scene.bg,scene.caption,scene.relations,plane(scene.sketch),objects))
    protocol = Path(folder).parent / 'protocol.json'
    return dict(scene_sha256=scene_sha, auxiliary_code_sha256=file_hash(__file__),
                stage_protocol_sha256=file_hash(protocol) if protocol.is_file() else None)


def checked(folder, scene, cfgs, seeds=SEEDS):
    receipt = read(_decisions(folder,scene.sid))
    seeds = _seed_pair(seeds)
    keys = {str(s) for s in seeds}
    payload = {name:value for name,value in receipt.items() if name != 'receipt_sha256'}
    if (receipt.get('receipt_sha256') != digest(payload) or receipt.get('inputs') != _receipt_inputs(folder,scene)
            or receipt['sid'] != scene.sid or receipt['seeds'] != list(seeds) or receipt['n_obj'] != scene.n
            or receipt['choices'] != raw_choices(folder,scene,cfgs,seeds)
            or set(receipt['images']) != keys or set(receipt['audits']) != keys):
        raise ValueError('Incomplete auxiliary render decisions')
    for seed in seeds:
        key = str(seed)
        record, choice = receipt['audits'][key], receipt['choices'][key]
        arm = choice['selected']
        if (record['seed'] != seed or record['selected_arm'] != arm
                or record['source_png_sha256'] != choice['sources'][arm]['image_sha256']
                or receipt['images'][key] != file_hash(image_path(folder,scene.sid,seed))):
            raise ValueError('Auxiliary image or true generation identity changed')
    return receipt


def render(folder, paths, configs, seeds=SEEDS):
    """Return one checked receipt per scene. Raw output uses Runner's normal M2 cache and source signatures."""
    import torch
    from ocsd.engine import Engine
    from ocsd.runner import Runner, _save_png
    from ocsd.vision import Vision

    seeds = _seed_pair(seeds)
    folder, paths = Path(folder), list(paths)
    pending = [p for p in paths if not _decisions(folder,p.name).is_file()]
    if pending:
        if not torch.cuda.is_available():
            raise RuntimeError('Auxiliary rendering needs a CUDA runtime')
        cache = os.environ.get('HF_HOME')
        vis = Vision('cuda',cache_dir=cache)
        engine = Engine.from_pretrained('sd15','cuda',True,load_adapter=False,cache_dir=cache)
        runner = Runner(engine,vis,str(folder/'outputs'),variants=configs,baselines={})
        try:
            runner.run([str(p) for p in pending],list(donor_replay.DONORS),seeds,'quickdraw')
            for path in pending:
                scene = load_scene(str(path))
                if not all(runner.valid_image('quickdraw',arm,scene,seed) for arm in donor_replay.DONORS for seed in seeds):
                    raise RuntimeError(f'Incomplete raw renders for {scene.sid}; resume the stage')
                choices = raw_choices(folder,scene,configs,seeds)
                starts = {}
                for seed in seeds:
                    choice = choices[str(seed)]
                    stem = folder/'outputs/quickdraw'/choice['selected']/f'{scene.sid}_s{seed}'
                    with Image.open(stem.with_suffix('.png')) as image:
                        starts[seed] = np.array(image.convert('RGB')), read(stem.with_suffix('.json'))
                start = perf_counter()
                outputs, draws = complete_scene(engine,vis,scene,configs[donor_replay.ALTERNATE],starts,seeds)
                hashes, audits = {}, {}
                for seed in seeds:
                    dest = image_path(folder,scene.sid,seed)
                    image = outputs[seed]['image']
                    if image.dtype != np.uint8 or image.shape != starts[seed][0].shape:
                        raise ValueError(f'Invalid auxiliary image {scene.sid}/{seed}')
                    _save_png(str(dest),image)
                    hashes[str(seed)] = file_hash(dest)
                    audits[str(seed)] = outputs[seed]['audit']
                record = dict(sid=scene.sid,n_obj=scene.n,seeds=list(seeds),inputs=_receipt_inputs(folder,scene),
                              choices=choices,images=hashes,audits=audits,draws=draws,postprocess_seconds=perf_counter()-start)
                record['receipt_sha256'] = digest(record)
                atomic_json(_decisions(folder,scene.sid),record)
                print(f'{scene.sid} · auxiliary OCSD {seeds}',flush=True)
        finally:
            del runner, engine
            vis.unload()
            gc.collect()
            torch.cuda.empty_cache()
    return [checked(folder,load_scene(str(p)),configs,seeds) for p in paths]
