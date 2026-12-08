"""Confirm one frozen OCSD revision on H6, then compare it on the original dense benchmark."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from shutil import copyfile

import numpy as np
import pandas as pd
from PIL import Image

from ocsd import dense_study as study
from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.provenance import atomic_json, digest, file_hash
from tools import auxiliary_render, donor_holdout, paper_dense_inputs, peer_holdout as peer, routed_holdout, grounded_rank, ranking_budget


ROOT = study.ROOT
H6 = ROOT / 'assets/heldout_v6'
REFERENCE, CANDIDATE = 'peer_instance', study.FINAL
ARMS = (REFERENCE, CANDIDATE)
read, freeze = peer.read, peer.freeze


def load_plan():
    selection = read(H6/'selection.json')
    if selection['policy'] != 'stochastic_pair' or selection['seed_pairs'] != [[0,2],[1,3]]:
        raise ValueError('Unexpected registered seed pairs or selection rule')
    for name, sha in selection['files'].items():
        if file_hash(ROOT/name) != sha:
            raise ValueError(f'Frozen H6 dependency changed: {name}')
    plan, cfgs, historical = peer.load_protocol(ROOT/'assets/heldout_v5/selection.json')
    plan.update(h6_repair=selection, h6_selection_sha256=file_hash(H6/'selection.json'),
                h6_runner_sha256=file_hash(__file__))
    return plan, cfgs, historical


def h6_inputs():
    expected = read(H6/'manifest.json')
    actual = {p.relative_to(H6).as_posix():file_hash(p) for p in (H6/'quickdraw').rglob('*') if p.is_file()}
    if expected != actual:
        raise ValueError('Changed H6 input files')
    paths = sorted(p.parent for p in (H6/'quickdraw').glob('*/scene.json'))
    if {p.name for p in paths} != {f'h6_qd_8p_{level}_{i:03d}' for level in ('simple','medium','complex') for i in range(4)}:
        raise ValueError('Expected the twelve registered H6 layouts')
    return paths


def previous_outputs(folder, paths, cfgs, plan):
    if not (folder/'choices.json').exists():
        donor_holdout.render(folder, paths, cfgs)
    choices = donor_holdout.select_from_outputs(folder, paths)
    freeze(folder/'choices.json', choices)
    old = routed_holdout.route(folder, paths, choices, cfgs[study.ALTERNATE], plan['policy']['baseline_policy'])
    freeze(folder/'baseline_decisions.json', old)
    before = peer.apply_peers(folder, paths, old)
    freeze(folder/'decisions.json', before)
    return peer.load_sealed(folder, paths)[2]


def image_path(folder, sid, seed, arm):
    filename = f'{sid}_s{seed}.png'
    return folder/('peer_finals' if arm == REFERENCE else 'candidate_finals')/filename


def verify_images(folder, sid, base):
    rec = read(folder/'candidate_decisions'/f'{sid}.json')
    if (rec['sid'] != sid or rec['source'] != digest(base)
            or rec['auxiliary_receipt'] != file_hash(folder/'auxiliary/decisions'/f'{sid}.json')
            or set(rec['rows']) != {str(s) for s in study.SEEDS}):
        raise ValueError('Incomplete candidate decision')
    for seed in study.SEEDS:
        row = rec['rows'][str(seed)]
        hashes, internal = row['sample_hashes'], row['internal']
        if (row['auxiliary_seed'] != seed+2 or set(hashes) != {'peer','auxiliary'}
                or set(internal) != set(hashes) or row['reference'] != hashes['peer']
                or row['selected'] != grounded_rank.choose({n:internal[n] for n in ('peer','auxiliary')})
                or row['candidate'] != hashes[row['selected']]
                or hashes['auxiliary'] != file_hash(auxiliary_render.image_path(folder,sid,seed+2))
                or row['reference'] != base['images'][str(seed)][peer.CANDIDATE]):
            raise ValueError('Invalid ranking or source image')
        for arm, key in [(REFERENCE,'reference'), (CANDIDATE,'candidate')]:
            if row[key] != file_hash(image_path(folder,sid,seed,arm)):
                raise ValueError(f'Changed image {sid}/{seed}/{arm}')
    return rec


def render_candidate(folder, paths, baselines, cfgs):
    """Rank only complete images and retain the provenance of every proposal."""
    from ocsd.vision import Vision
    vis = None
    auxiliary = auxiliary_render.render(folder,paths,cfgs)
    receipts = []
    try:
        for index,(path,base) in enumerate(zip(paths,baselines,strict=True)):
            dest = folder/'candidate_decisions'/f'{path.name}.json'
            if not dest.exists():
                if vis is None:
                    vis = Vision('cuda',cache_dir=os.environ.get('HF_HOME'))
                scene = load_scene(str(path))
                rows = {}
                for seed in study.SEEDS:
                    source = image_path(folder,path.name,seed,REFERENCE)
                    samples = {'peer':source,'auxiliary':auxiliary_render.image_path(folder,path.name,seed+2)}
                    if auxiliary[index]['images'][str(seed+2)] != file_hash(samples['auxiliary']):
                        raise ValueError('Auxiliary rendering does not match its receipt')
                    evidence,hashes,seen = {},{},{}
                    for name,p in samples.items():
                        sha = hashes[name] = file_hash(p)
                        if sha not in seen:
                            with Image.open(p) as im:
                                seen[sha] = grounded_rank.evidence(vis.gdino,scene,np.array(im.convert('RGB')))
                        evidence[name] = seen[sha]
                    if hashes['peer'] != base['images'][str(seed)][peer.CANDIDATE]:
                        raise ValueError('Changed reference image')
                    chosen = grounded_rank.choose(evidence)
                    p = image_path(folder,path.name,seed,CANDIDATE)
                    p.parent.mkdir(exist_ok=True,parents=True)
                    copyfile(samples[chosen],p)
                    if file_hash(p) != hashes[chosen]:
                        raise ValueError('Selected image copy changed')
                    rows[str(seed)] = dict(reference=hashes['peer'],candidate=hashes[chosen],selected=chosen,
                                           sample_hashes=hashes,internal=evidence,auxiliary_seed=seed+2)
                atomic_json(dest,dict(sid=path.name,source=digest(base),rows=rows,
                                      auxiliary_receipt=file_hash(folder/'auxiliary/decisions'/f'{path.name}.json')))
            receipts.append(verify_images(folder,path.name,base))
            print('M5',path.name,flush=True)
    finally:
        if vis is not None:
            vis.unload()
    freeze(folder/'candidate_decisions.json',receipts)
    return receipts


def evaluate(folder,paths,receipts,lock,*,cached_only=False):
    from ocsd.vision import Vision
    vis = None
    panel = []
    try:
        for path,rec in zip(paths,receipts,strict=True):
            cache = folder/'evaluation'/f'{path.name}.json'
            if rec['sid'] != path.name:
                raise ValueError('Scene mismatch')
            if not cache.exists():
                if cached_only:
                    raise ValueError('Missing sealed OWLv2 result')
                if vis is None:
                    vis = Vision('cuda',cache_dir=os.environ.get('HF_HOME'))
                scene = load_scene(str(path))
                rows = []
                for seed in study.SEEDS:
                    observed = {}
                    for arm,key in [(REFERENCE,'reference'),(CANDIDATE,'candidate')]:
                        p = image_path(folder,path.name,seed,arm)
                        sha = rec['rows'][str(seed)][key]
                        if file_hash(p) != sha:
                            raise ValueError('Changed image after final selection')
                        if sha not in observed:
                            with Image.open(p) as im:
                                boxes = vis.owlv2(np.array(im.convert('RGB')),[obj.cls for obj in scene.objects],thr=.30)
                            check = consistency(scene,boxes,.10)
                            slots = [i for i,(j,_) in enumerate(check['matched']) if j>=0]
                            observed[sha] = dict(n_preserved=len(slots),matched_slots=json.dumps(slots),
                                                 **{m:check[m] for m in study.METRICS})
                        rows.append(dict(sid=scene.sid,method=arm,seed=seed,n_obj=scene.n,**observed[sha]))
                atomic_json(cache,dict(lock=lock,rows=rows,rows_sha256=digest(rows)))
            saved = read(cache)
            if saved['lock'] != lock or saved['rows_sha256'] != digest(saved['rows']):
                raise ValueError('Stale score cache')
            panel.extend(saved['rows'])
    finally:
        if vis is not None:
            vis.unload()
    return pd.DataFrame(panel)


def summarize(panel,paths):
    # The H5 summary checks the full Cartesian panel and slot consistency. Relabel
    # the reference for its input schema, then restore its actual identity in all outputs.
    study.check_panel(panel,[p.name for p in paths],ARMS)
    paired = panel.replace({'method':{REFERENCE:peer.BASE}})
    out = peer.summarize(paired,paths)
    out['reference'] = out['effect']['reference'] = REFERENCE
    for values in [out['counts'],out['structural_means'],*out['per_scene'].values()]:
        values[REFERENCE] = values.pop(peer.BASE)
    return out


def confirm_h6(root):
    folder = root/'h6'
    report = read(folder/'report.json')
    for key,path in [('protocol_sha256',root/'protocol.json'),('scores_sha256',folder/'per_image.csv'),
                     ('decisions_sha256',folder/'candidate_decisions.json')]:
        if report[key] != file_hash(path):
            raise ValueError('H6 evidence changed')
    inputs = h6_inputs()
    baselines = peer.load_sealed(folder,inputs)[2]
    recs = [verify_images(folder,p.name,b) for p,b in zip(inputs,baselines,strict=True)]
    if recs != read(folder/'candidate_decisions.json'):
        raise ValueError('Changed H6 decision panel')
    raw = evaluate(folder,inputs,recs,report['decisions_sha256'],cached_only=True)
    if not raw.equals(pd.read_csv(folder/'per_image.csv',float_precision='round_trip')):
        raise ValueError('H6 summary and raw receipts differ')
    if read(folder/'ranking_budget/summary.json') != report['equal_compute']:
        raise ValueError('Equal-compute summary changed')
    actual = summarize(raw,inputs)
    if report['stage'] != 'h6' or not actual['passed'] or any(report[k]!=v for k,v in actual.items()):
        raise ValueError('Independent H6 gate did not pass')
    return file_hash(folder/'report.json')


def package(folder,paths):
    dest = folder/f'ocsd_{folder.name}_complete.zip'
    tmp = dest.with_suffix('.partial')
    include = [folder.parent/'protocol.json',*(folder/name for name in ('choices.json','baseline_decisions.json',
               'decisions.json','candidate_decisions.json','report.json','per_image.csv'))]
    include.append(folder/'ranking_budget/summary.json')
    for path in paths:
        include.append(folder/'ranking_budget'/f'{path.name}.json')
        include.extend([folder/'evaluation'/f'{path.name}.json',folder/'auxiliary/decisions'/f'{path.name}.json'])
        for seed in study.SEEDS:
            # The selection receipt identifies the candidate as one of these two exact PNGs.
            include.extend([image_path(folder,path.name,seed,REFERENCE),
                            auxiliary_render.image_path(folder,path.name,seed+2)])
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED) as z:
        for p in include:
            z.write(p,p.relative_to(folder.parent),compress_type=ZIP_STORED if p.suffix=='.png' else ZIP_DEFLATED)
    tmp.replace(dest)
    return dest


def run(drive,stage):
    import torch
    plan,cfgs,historical = load_plan()
    if stage not in ('h6','paper'):
        raise ValueError('Unknown stage')
    root = drive/'ocsd_confirmation_h6'/digest(plan)[:16]
    freeze(root/'protocol.json',plan)
    h6_report = confirm_h6(root) if stage=='paper' else None
    paths = paper_dense_inputs.paper_scenes(plan['paper']) if stage=='paper' else h6_inputs()
    if not torch.cuda.is_available():
        raise RuntimeError('Chọn GPU Colab rồi chạy lại.')
    folder = root/stage
    baselines = previous_outputs(folder,paths,cfgs,plan)
    receipts = render_candidate(folder,paths,baselines,cfgs)
    lock = file_hash(folder/'candidate_decisions.json')
    frame = evaluate(folder,paths,receipts,lock)
    result = summarize(frame,paths)
    result['equal_compute'] = ranking_budget.evaluate(folder,paths,frame,reference=REFERENCE,candidate=CANDIDATE)
    csv = folder/'per_image.csv'
    with NamedTemporaryFile(dir=folder,mode='w',delete=False) as temp:
        frame.to_csv(temp,index=False)
    os.replace(temp.name,csv)
    if stage=='paper':
        comparison = study.compare(frame[frame.method==CANDIDATE],historical,plan['paper'])
        comparison['first_including_peer'] = comparison['first_by_mean'] and study.above_opr(result['effect']['delta'],0.)
        result.update(benchmark=comparison,passed=(comparison['exceeds_target'] and comparison['first_including_peer']),
                      h6_report_sha256=h6_report)
    result.update(stage=stage,protocol_sha256=file_hash(root/'protocol.json'),
                  scores_sha256=file_hash(csv),decisions_sha256=lock)
    freeze(folder/'report.json',result)
    return package(folder,paths)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drive-root',required=True,type=Path)
    parser.add_argument('--stage',required=True,choices=['h6','paper'])
    parser.add_argument('--receipt',required=True,type=Path)
    args=parser.parse_args()
    args.receipt.write_text(str(run(args.drive_root,args.stage)))
