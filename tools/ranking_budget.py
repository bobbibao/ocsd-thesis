"""Score the exact uniform-choice control on the same two complete renders as the ranker."""
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from ocsd import dense_study as study
from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.provenance import atomic_json, digest, file_hash
from tools import auxiliary_render as aux


def read(path):
    return json.loads(path.read_bytes())


def pixels(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f'Sealed image changed: {path}')
    with Image.open(path) as image:
        rgb = image.convert('RGB')
        key = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        return key, np.asarray(rgb)


def slots_checked(slots, n):
    if (not isinstance(slots,list) or len(slots)!=len(set(slots))
            or any(type(i) is not int or not 0<=i<n for i in slots)):
        raise ValueError('Invalid evaluator slot IDs')
    return sorted(slots)


def evaluate(folder, paths, panel, *, reference='peer_instance', candidate=study.FINAL, device='cuda'):
    """Return and save a scene-macro paired summary after the entire ranked output panel is sealed."""
    from ocsd.vision import Vision
    folder = Path(folder)
    paths = list(paths)
    seal = folder/'candidate_decisions.json'
    lock = file_hash(seal)
    records = read(seal)
    if [r['sid'] for r in records] != [p.name for p in paths] or len({p.name for p in paths})!=len(paths):
        raise ValueError('Global candidate decisions do not cover the requested panel')
    study.check_panel(panel,[p.name for p in paths],(reference,candidate))
    scores = panel.set_index(['sid','seed','method'])
    work = []
    # Verify every file and both complete source sets before issuing any new OWLv2 calls.
    for path,record in zip(paths,records,strict=True):
        sid = path.name
        score_file = folder/'evaluation'/f'{sid}.json'
        scored = read(score_file)
        if scored['lock']!=lock or scored['rows_sha256']!=digest(scored['rows']):
            raise ValueError('Scores do not match the sealed global decisions')
        aux_file = folder/'auxiliary/decisions'/f'{sid}.json'
        source = read(aux_file)
        if source['sid']!=sid or source['seeds']!=list(aux.SEEDS):
            raise ValueError('Wrong auxiliary generation identities')
        n = read(path/'scene.json')['n_obj']
        pairs, known = [], {}
        for seed,second in zip(study.SEEDS,aux.SEEDS,strict=True):
            row = record['rows'][str(seed)]
            hashes = {'peer':row['reference'], 'auxiliary':source['images'][str(second)]}
            if (row['sample_hashes']!=hashes or row['selected'] not in hashes
                    or row['auxiliary_seed']!=second or row['candidate']!=hashes[row['selected']]):
                raise ValueError('Equal-compute source pair or winner differs from the global decisions')
            keys = {}
            filename = f'{sid}_s{seed}.png'
            for name,loc,sha in [('base',folder/'peer_finals'/filename,row['reference']),
                                 ('selected',folder/'candidate_finals'/filename,row['candidate']),
                                 ('aux',aux.image_path(folder,sid,second),source['images'][str(second)])]:
                key,_ = pixels(loc,sha)
                keys[name] = key
                if name!='aux':
                    method = reference if name=='base' else candidate
                    r = scores.loc[(sid,seed,method)]
                    ids = slots_checked(json.loads(r.matched_slots),n)
                    original = [item for item in scored['rows'] if (item['seed'],item['method'],item['sid'])==(seed,method,sid)]
                    if (len(original)!=1 or ids!=sorted(json.loads(original[0]['matched_slots']))
                            or r.n_obj!=n or r.n_preserved!=len(ids) or abs(r.opr-len(ids)/n)>1e-12):
                        raise ValueError('Input panel differs from its evaluation receipts')
                    if ids != known.setdefault(key,ids):
                        raise ValueError('Different score for identical pixels in one layout')
            if keys['selected'] not in (keys['base'],keys['aux']):
                raise ValueError('Ranked output differs from both paired source images')
            pairs.append(dict(seed=seed,aux_seed=second,**keys))
        work.append((path,n,pairs,known,source['images'],file_hash(aux_file),file_hash(score_file)))
    by_scene = {}
    unique = additional = same_pair = 0
    vis = None
    try:
        for path,n,pairs,known,images,aux_lock,score_lock in work:
            sid = path.name
            cache = folder/'ranking_budget'/f'{sid}.json'
            identity = digest(dict(global_lock=lock,aux=aux_lock,scores=score_lock,pairs=pairs))
            distinct = {p[k] for p in pairs for k in ('base','aux')}
            unique += len(distinct)
            missing = distinct - known.keys()
            additional += len(missing)
            same_pair += sum(p['base']==p['aux'] for p in pairs)
            if cache.exists():
                stored = read(cache)
                if (stored['identity']!=identity or stored['slots_sha256']!=digest(stored['slots'])
                        or set(stored['slots'])!=distinct):
                    raise ValueError('Changed auxiliary score receipt')
                if any(known.get(k,v)!=slots_checked(v,n) for k,v in stored['slots'].items()):
                    raise ValueError('Cached matches disagree with primary scores')
                known.update(stored['slots'])
            else:
                scene = load_scene(str(path))
                for pair in pairs:
                    key, seed = pair['aux'], pair['aux_seed']
                    if key not in known:
                        verified, image = pixels(aux.image_path(folder,sid,seed),images[str(seed)])
                        if verified!=key:
                            raise ValueError('Changed auxiliary pixels')
                        if vis is None:
                            vis = Vision(device,cache_dir=os.environ.get('HF_HOME'))
                        dets = vis.owlv2(image,[obj.cls for obj in scene.objects],thr=.30)
                        found = consistency(scene,dets,.10)['matched']
                        known[key] = [i for i,(j,_) in enumerate(found) if j>=0]
                atomic_json(cache,dict(sid=sid,identity=identity,n=n,pairs=pairs,slots=known,slots_sha256=digest(known)))
            selected = mean(len(known[p['selected']])/n for p in pairs)
            random = mean((len(known[p['base']])+len(known[p['aux']]))/(2*n) for p in pairs)
            by_scene[sid] = dict(selected_opr=selected,uniform_opr=random,delta=selected-random)
    finally:
        if vis is not None:
            vis.unload()
    report = dict(decisions_sha256=lock,per_scene=by_scene,independent_layouts=len(paths),
                  pairs=len(paths)*len(study.SEEDS),input_renders=len(paths)*2*len(study.SEEDS),
                  unique_input_images_within_scenes=unique,identical_pairs=same_pair,
                  extra_unique_images_for_evaluation=additional)
    for k in ('selected_opr','uniform_opr','delta'):
        score,lo,hi = study.m4_study.boot([r[k] for r in by_scene.values()])
        report[k] = score
        report[k+'_ci95'] = [lo,hi]
    atomic_json(folder/'ranking_budget/summary.json',report)
    return report
