"""Prospective H5 and original dense evaluation of the frozen same-scene peer repair."""
import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from ocsd import dense_study as study
from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.provenance import MODEL_REVISIONS, atomic_json, digest, file_hash, runtime_versions, source_identity
from tools import donor_holdout, paper_dense_inputs, peer_instance, routed_holdout

ROOT = study.ROOT
H5 = ROOT/'assets/heldout_v5'
BASE, CANDIDATE = 'four_redraw', study.FINAL
ARMS = (BASE,CANDIDATE)
POLICY = dict(acceptance='clip',budget=4,redraw=True,align=False)
read, freeze = routed_holdout.read, donor_holdout.freeze


def h5_paths():
    declared = read(H5/'manifest.json')
    actual = {p.relative_to(H5).as_posix():file_hash(p) for p in (H5/'quickdraw').rglob('*') if p.is_file()}
    if declared != actual:
        raise ValueError('H5 sketches or annotations differ from their frozen manifest')
    paths = sorted(p.parent for p in (H5/'quickdraw').glob('*/scene.json'))
    expected = {f'h5_qd_8p_{c}_{i:03}' for c in ('simple','medium','complex') for i in range(4)}
    if {p.name for p in paths} != expected:
        raise ValueError('H5 requires four frozen dense layouts of each complexity')
    return paths


def load_protocol(selection):
    rule = read(selection)
    if (rule['schema'] != 'ocsd-h5-peer-v1' or rule['baseline_policy'] != POLICY
            or rule['seeds'] != list(study.SEEDS) or (rule['reference'],rule['candidate']) != ARMS
            or file_hash(selection) != file_hash(H5/'selection.json')):
        raise ValueError('Selection differs from registered H5 peer policy')
    for name,sha in rule['required_files'].items():
        if file_hash(ROOT/name) != sha:
            raise ValueError(f'Changed registered input or code: {name}')
    p, historical = study.references()
    all_cfgs = study.configurations(p,fixed=True)
    cfgs = {name:all_cfgs[name] for name in donor_holdout.ARMS}
    models = read(ROOT/'docs/paper3_20261105/run_manifest.json')['model_revisions']
    MODEL_REVISIONS.update(models)
    plan = dict(policy=rule,selection_sha256=file_hash(selection),paper=p,models=models,
                arms={a:cfg.to_dict() for a,cfg in cfgs.items()},libraries=runtime_versions(),
                code=source_identity(),runner_sha256=file_hash(__file__))
    return plan,cfgs,historical


def image_path(folder,sid,seed,arm):
    filename = f'{sid}_s{seed}.png'
    return folder/'finals'/routed_holdout.CANDIDATE/filename if arm==BASE else folder/'peer_finals'/filename


def checked_peer(folder,path,source):
    rec = read(path)
    seeds = {str(s) for s in study.SEEDS}
    if (rec['sid'] != path.stem or rec['sid'] != source['sid'] or rec['source_receipt'] != digest(source)
            or set(rec['images']) != seeds or set(rec['audits']) != seeds):
        raise ValueError(f'Incomplete peer decision for {path.stem}')
    for seed in seeds:
        pair = rec['images'][seed]
        if set(pair) != set(ARMS) or pair[BASE] != source['images'][seed][routed_holdout.CANDIDATE]:
            raise ValueError('Peer image refers to another routed baseline')
        for arm in ARMS:
            if file_hash(image_path(folder,rec['sid'],seed,arm)) != pair[arm]:
                raise ValueError(f'Final PNG changed for {path.stem}/{seed}/{arm}')
    return rec


def apply_peers(folder,paths,sources):
    from ocsd.vision import Vision
    vis = None
    results = []
    try:
        for path,source in zip(paths,sources,strict=True):
            if source['sid'] != path.name:
                raise ValueError('Wrong routed source scene')
            receipt = folder/'peer_decisions'/f'{path.name}.json'
            if not receipt.is_file():
                if vis is None:
                    vis = Vision('cuda',cache_dir=os.environ.get('HF_HOME'))
                scene = load_scene(str(path))
                images, audits = {}, {}
                for seed in study.SEEDS:
                    key = str(seed)
                    before = image_path(folder,path.name,seed,BASE)
                    before_sha = source['images'][key][routed_holdout.CANDIDATE]
                    if file_hash(before) != before_sha:
                        raise ValueError('Routed source changed before peer selection')
                    with Image.open(before) as im:
                        rgb = np.array(im.convert('RGB'))
                    start = perf_counter()
                    end, info = peer_instance.run_image(vis,scene,rgb)
                    info['peer_seconds'] = perf_counter()-start
                    if end.shape != rgb.shape or end.dtype != np.uint8:
                        raise ValueError('Invalid peer image')
                    dest = image_path(folder,path.name,seed,CANDIDATE)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(end).save(dest)
                    audits[key] = info
                    images[key] = {BASE:before_sha,CANDIDATE:file_hash(dest)}
                atomic_json(receipt,dict(sid=path.name,source_receipt=digest(source),images=images,audits=audits))
            results.append(checked_peer(folder,receipt,source))
            print(f'{path.name} · peer OK',flush=True)
    finally:
        if vis is not None:
            vis.unload()
    return results


def validate_scores(frame,counts):
    if not set(donor_holdout.STATS) <= set(frame.columns):
        raise ValueError('Missing paired evaluation columns')
    study.check_panel(frame,counts,ARMS)
    for r in frame.itertuples(index=False):
        slots = json.loads(r.matched_slots)
        if (r.n_obj != counts[r.sid] or not isinstance(slots,list) or len(set(slots)) != len(slots)
                or any(type(i) is not int or not 0 <= i < r.n_obj for i in slots)
                or r.n_preserved != len(slots) or not math.isclose(r.opr,len(slots)/r.n_obj,abs_tol=1e-12,rel_tol=0)):
            raise ValueError('Detector slot identities and OPR disagree')


def scores(folder,paths,decisions,lock,*,cached_only=False):
    from ocsd.vision import Vision
    model = None
    all_rows = []
    try:
        for path,rec in zip(paths,decisions,strict=True):
            scene = load_scene(str(path))
            if scene.sid != rec['sid']:
                raise ValueError('Scoring scene identity changed')
            cache = folder/'scores'/f'{scene.sid}.json'
            if not cache.exists():
                if cached_only:
                    raise ValueError('Incomplete H5 score receipts')
                if model is None:
                    model = Vision('cuda',cache_dir=os.environ.get('HF_HOME'))
                rows = []
                for seed in study.SEEDS:
                    found = {}
                    for arm in ARMS:
                        image = image_path(folder,scene.sid,seed,arm)
                        sha = rec['images'][str(seed)][arm]
                        if file_hash(image) != sha:
                            raise ValueError('Sealed image changed before OWLv2')
                        if sha not in found:
                            with Image.open(image) as im:
                                dets = model.owlv2(np.array(im.convert('RGB')),[o.cls for o in scene.objects],thr=.30)
                            check = consistency(scene,dets,.10)
                            found[sha] = {m:check[m] for m in study.METRICS}
                            slots = [i for i,(j,_) in enumerate(check['matched']) if j >= 0]
                            found[sha].update(n_preserved=len(slots),matched_slots=json.dumps(slots))
                        rows.append(dict(sid=scene.sid,method=arm,seed=seed,n_obj=scene.n,**found[sha]))
                atomic_json(cache,dict(lock=lock,rows=rows,rows_sha256=digest(rows)))
            saved = read(cache)
            if saved['lock'] != lock or saved['rows_sha256'] != digest(saved['rows']):
                raise ValueError('Stale detector receipt')
            validate_scores(pd.DataFrame(saved['rows']),{scene.sid:scene.n})
            all_rows.extend(saved['rows'])
    finally:
        if model is not None:
            model.unload()
    return pd.DataFrame(all_rows)


def summarize(frame,paths):
    metadata = {p.name:read(p/'scene.json') for p in paths}
    validate_scores(frame,{sid:scene['n_obj'] for sid,scene in metadata.items()})
    paired = frame.groupby(['sid','method']).opr.mean().unstack()
    paired['delta'] = paired[CANDIDATE]-paired[BASE]
    paired['complexity'] = [metadata[sid]['complexity'] for sid in paired.index]
    effect = study.paired_slot_effect(frame,BASE,CANDIDATE)
    opr,lo,hi = study.m4_study.boot(paired[CANDIDATE].to_numpy())
    by_complexity = {}
    for cx,group in paired.groupby('complexity'):
        delta,lower,upper = study.m4_study.boot(group['delta'].to_numpy())
        by_complexity[cx] = dict(scenes=len(group),reference_opr=float(group[BASE].mean()),
            candidate_opr=float(group[CANDIDATE].mean()),delta=delta,paired_ci95=[lower,upper])
    changes = []
    for (sid,seed),case in frame.groupby(['sid','seed']):
        slots = case.set_index('method').matched_slots
        before,after = (set(json.loads(slots[arm])) for arm in ARMS)
        changes.append(dict(sid=sid,seed=int(seed),gained=sorted(after-before),lost=sorted(before-after)))
    return dict(opr=opr,opr_ci95=[lo,hi],reference=BASE,candidate=CANDIDATE,effect=effect,
                counts=frame.groupby('method')[['n_preserved','n_obj']].sum().astype(int).to_dict('index'),
                slot_changes=changes,gained=sum(len(r['gained']) for r in changes),lost=sum(len(r['lost']) for r in changes),
                structural_means=study.scene_means(frame).to_dict('index'),per_scene=paired.to_dict('index'),
                by_complexity=by_complexity,passed=study.above_opr(opr,.80) and study.above_opr(effect['delta'],0.))


def load_sealed(folder,paths):
    choices = donor_holdout.select_from_outputs(folder,paths)
    if digest(choices) != digest(read(folder/'choices.json')):
        raise ValueError('Sealed internal donor choices changed')
    expected = {(p.name,seed) for p in paths for seed in study.SEEDS}
    if len(choices)!=len(expected) or {(c['sid'],c['seed']) for c in choices}!=expected:
        raise ValueError('Incomplete donor choices')
    sources,peers = [],[]
    for path in paths:
        items = [c for c in choices if c['sid']==path.name]
        source = routed_holdout.checked_files(folder,folder/'decisions'/f'{path.name}.json',
                                               digest(items),{str(s) for s in study.SEEDS})
        sources.append(source)
        peers.append(checked_peer(folder,folder/'peer_decisions'/f'{path.name}.json',source))
    if digest(sources) != digest(read(folder/'baseline_decisions.json')) or digest(peers) != digest(read(folder/'decisions.json')):
        raise ValueError('Sealed global baseline or peer decisions changed')
    return choices,sources,peers


def confirmed_h5(root):
    folder=root/'h5'
    if not (folder/'report.json').exists():
        raise ValueError('Paper requires a completed passing H5 panel.')
    report=read(folder/'report.json')
    for key,p in [('protocol_sha256',root/'protocol.json'),('scores_sha256',folder/'per_image.csv'),
                  ('choices_sha256',folder/'choices.json'),('baseline_decisions_sha256',folder/'baseline_decisions.json'),
                  ('decisions_sha256',folder/'decisions.json')]:
        if not p.is_file() or report.get(key)!=file_hash(p):
            raise ValueError(f'Changed H5 evidence: {p.name}')
    paths=h5_paths()
    _,_,peers=load_sealed(folder,paths)
    raw=scores(folder,paths,peers,report['decisions_sha256'],cached_only=True)
    panel=pd.read_csv(folder/'per_image.csv',float_precision='round_trip')
    if list(panel.columns)!=list(raw.columns) or not panel.equals(raw):
        raise ValueError('H5 CSV disagrees with the locked per-scene score receipts')
    actual=summarize(raw,paths)
    if report.get('stage')!='h5' or any(digest(report.get(k))!=digest(v) for k,v in actual.items()) or not actual['passed']:
        raise ValueError('Paper requires H5 OPR >80% and a positive paired gain.')
    return file_hash(folder/'report.json')


def package(folder,paths):
    compact=[folder/'report.json',folder/'per_image.csv']
    traces=[folder.parent/'protocol.json',folder/'choices.json',folder/'baseline_decisions.json',folder/'decisions.json']
    for path in paths:
        traces.extend(folder/direct/f'{path.name}.json' for direct in ('decisions','peer_decisions','scores'))
        for seed in study.SEEDS:
            stem=f'{path.name}_s{seed}'
            for arm in donor_holdout.ARMS:
                base=folder/'outputs/quickdraw'/arm/stem
                traces.append(base.with_suffix('.json'))
            traces.extend(image_path(folder,path.name,seed,arm) for arm in ARMS)
    for kind,items in [('scores',compact),('results',compact+traces)]:
        archive=folder/f'ocsd_peer_{folder.name}_{kind}.zip'
        tmp=archive.with_suffix('.partial')
        with ZipFile(tmp,'w',compression=ZIP_DEFLATED) as z:
            for p in items:
                z.write(p,p.relative_to(folder.parent),compress_type=ZIP_STORED if p.suffix=='.png' else ZIP_DEFLATED)
        tmp.replace(archive)
    return archive


def run(drive,selection,stage='h5'):
    import torch
    if stage not in ('h5','paper'):
        raise ValueError(f'Unknown stage {stage}')
    plan,cfgs,historical=load_protocol(selection)
    root=Path(drive)/'peer_sd15_v1'/digest(plan)[:16]
    freeze(root/'protocol.json',plan)
    h5_sha=None
    if stage=='paper':
        h5_sha=confirmed_h5(root)
        paths=paper_dense_inputs.paper_scenes(plan['paper'])
    else:
        paths=h5_paths()
    if not torch.cuda.is_available():
        raise RuntimeError('Chọn runtime GPU trên Colab.')
    folder=root/stage
    print(f'{stage} · {folder}',flush=True)
    if not (folder/'choices.json').exists():
        donor_holdout.render(folder,paths,cfgs)
    choices=donor_holdout.select_from_outputs(folder,paths)
    freeze(folder/'choices.json',choices)
    previous=routed_holdout.route(folder,paths,choices,cfgs[study.ALTERNATE],plan['policy']['baseline_policy'])
    freeze(folder/'baseline_decisions.json',previous)
    peers=apply_peers(folder,paths,previous)
    freeze(folder/'decisions.json',peers)
    # Reload both complete panels and hash every selected image before allowing the evaluator to start.
    choices,previous,peers=load_sealed(folder,paths)
    lock=file_hash(folder/'decisions.json')
    data=scores(folder,paths,peers,lock)
    result=summarize(data,paths)
    csv=folder/'per_image.csv'
    with NamedTemporaryFile(dir=folder,mode='w',suffix='.tmp',delete=False) as temp:
        data.to_csv(temp,index=False)
    os.replace(temp.name,csv)
    if stage=='paper':
        comparison=study.compare(data[data.method==CANDIDATE],historical,plan['paper'])
        comparison['four_redraw_opr']=result['structural_means'][BASE]['opr']
        comparison['peer_minus_four_redraw']=result['effect']['delta']
        comparison['first_including_four_redraw']=(comparison['first_by_mean']
                                                   and study.above_opr(result['effect']['delta'],0.))
        result['benchmark']=comparison
        result['passed']=comparison['exceeds_target'] and comparison['first_including_four_redraw']
        result['h5_report_sha256']=h5_sha
    peer_audits=[a for r in peers for a in r['audits'].values()]
    costs=dict(two_render_seconds_excluding_shared_M2_M3=sum(c['two_render_seconds'] for c in choices),
               baseline_route_seconds=sum(r['route_seconds'] for r in previous),
               peer_seconds=sum(a['peer_seconds'] for a in peer_audits),
               peer_proposals=sum(len(a['steps']) for a in peer_audits),
               peer_accepted=sum(bool(t['accepted']) for a in peer_audits for t in a['steps']),
               peer_extra_diffusion_calls=0)
    report=folder/'report.json'
    gpu=read(report)['gpu'] if report.exists() else torch.cuda.get_device_name()
    result.update(stage=stage,gpu=gpu,costs=costs,protocol_sha256=file_hash(root/'protocol.json'),
                  choices_sha256=file_hash(folder/'choices.json'),baseline_decisions_sha256=file_hash(folder/'baseline_decisions.json'),
                  decisions_sha256=lock,scores_sha256=file_hash(csv))
    freeze(report,result)
    return package(folder,paths)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drive-root',required=True,type=Path)
    parser.add_argument('--selection',required=True,type=Path)
    parser.add_argument('--stage',choices=('h5','paper'),default='h5')
    parser.add_argument('--receipt',type=Path)
    args=parser.parse_args()
    archive=run(args.drive_root,args.selection,args.stage)
    print(archive,flush=True)
    if args.receipt:
        args.receipt.write_text(str(archive))
