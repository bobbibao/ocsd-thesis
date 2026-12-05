"""Confirm a single H2-developed M5 rule on H4, then compare it on the paper benchmark."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from ocsd import dense_study as study
from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.provenance import MODEL_REVISIONS, atomic_json, digest, file_hash, runtime_versions, source_identity
from tools import donor_holdout, donor_replay, paper_dense_inputs, routed_candidate, routed_generation, routed_placement

ROOT = study.ROOT
BASE, TWO, CANDIDATE = 'framed_missing', 'routed_first_two', study.FINAL
BEFORE_REDRAW, AFTER_REDRAW = 'routed_before_redraw', 'routed_after_redraw'
LABELS = {'baseline': BASE, 'first_two': TWO, 'before_redraw': BEFORE_REDRAW,
          'after_redraw': AFTER_REDRAW, 'candidate': CANDIDATE}
CLIP_REV = '32bd64288804d66eefd0ccbe215aa642df71cc41'
H4_MANIFEST = '913c5633e740fb67503e03777369230922e1ceabc262667c9be906878ccefe86'


def read(path):
    return json.loads(path.read_bytes())


def load_protocol(selection):
    ref, refs = study.references()
    cfgs = study.configurations(ref, fixed=True)
    rule = read(selection)
    redraw, align = rule.get('redraw',False), rule.get('align',False)
    if (rule['acceptance'] != 'clip' or type(rule['budget']) is not int or rule['budget'] not in (2, 4)
            or type(redraw) is not bool or type(align) is not bool or (align and not redraw)):
        raise ValueError('Unsupported registered H2 policy')
    if rule['reference'] != BASE:
        raise ValueError('The registered H4 reference is the framed missing-slot procedure')
    models = read(ROOT/'docs/paper3_20261105/run_manifest.json')['model_revisions']
    if models['openai/clip-vit-large-patch14'] != CLIP_REV:
        raise ValueError('CLIP revision differs from the H2 router')
    MODEL_REVISIONS.update(models)
    configs = {a: cfgs[a] for a in donor_holdout.ARMS}
    manifest = ROOT/'assets/heldout_v4/manifest.json'
    if file_hash(manifest) != H4_MANIFEST:
        raise ValueError('H4 input manifest changed')
    plan = dict(policy=rule, h4_protocol=file_hash(manifest.with_name('protocol.json')),
                h4_manifest=H4_MANIFEST, paper=ref, models=models, seeds=list(study.SEEDS),
                arms={k:v.to_dict() for k,v in configs.items()}, libraries=runtime_versions(),
                code=source_identity(), tools={Path(m.__file__).name:file_hash(m.__file__)
                for m in (donor_holdout, donor_replay, paper_dense_inputs, routed_candidate, routed_generation, routed_placement)},
                runner_sha256=file_hash(__file__))
    return plan, configs, refs


def checked_files(folder, path, choice_id, seed_set):
    rec = read(path)
    if (rec['sid'] != path.stem or rec['choice_id'] != choice_id
            or set(rec['images']) != seed_set or set(rec['audits']) != seed_set):
        raise ValueError(f'Incomplete or mismatched routed result {path}')
    for seed in seed_set:
        if (rec['audits'][seed]['sid'], rec['audits'][seed]['seed']) != (path.stem, int(seed)):
            raise ValueError('Routed audit refers to another scene or seed')
        if set(rec['images'][seed]) != set(LABELS.values()):
            raise ValueError('Incomplete routed images')
        for label, sha in rec['images'][seed].items():
            if file_hash(folder/'finals'/label/f'{path.stem}_s{seed}.png') != sha:
                raise ValueError(f'Changed routed image {path.stem}/{seed}/{label}')
    return rec


def route(folder, paths, choices, cfg, rule):
    import torch
    from ocsd.engine import Engine
    from ocsd.vision import Vision
    cache = os.environ.get('HF_HOME')
    vis = Vision('cuda', cache_dir=cache)
    engine = None
    receipts = []
    seeds = {str(s) for s in study.SEEDS}
    try:
        for path in paths:
            items = [c for c in choices if c['sid'] == path.name]
            choice_id = digest(items)
            receipt = folder/'decisions'/(path.name+'.json')
            if not receipt.exists():
                if engine is None:
                    engine = Engine.from_pretrained('sd15','cuda',True,load_adapter=False,cache_dir=cache)
                starts = {}
                for c in items:
                    stem = folder/'outputs/quickdraw'/c['selected']/f"{path.name}_s{c['seed']}"
                    if file_hash(stem.with_suffix('.png')) != c['image_sha256']:
                        raise ValueError('Base image changed')
                    with Image.open(stem.with_suffix('.png')) as image:
                        starts[c['seed']] = np.array(image.convert('RGB')), read(stem.with_suffix('.json'))
                begin = perf_counter()
                results = routed_candidate.run_scene(engine, vis, load_scene(str(path)), cfg, starts,
                                                     acceptance=rule['acceptance'], extra_slot_budget=rule['budget'],
                                                     redraw=rule.get('redraw',False), align=rule.get('align',False))
                images, audits = {}, {}
                for seed, result in results.items():
                    audits[str(seed)] = result['audit']
                    images[str(seed)] = {}
                    for key,label in LABELS.items():
                        dest = folder/'finals'/label/f'{path.name}_s{seed}.png'
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        Image.fromarray(result[key]).save(dest)
                        images[str(seed)][label] = file_hash(dest)
                atomic_json(receipt, dict(sid=path.name, choice_id=choice_id, images=images, audits=audits,
                                          route_seconds=perf_counter()-begin))
            receipts.append(checked_files(folder, receipt, choice_id, seeds))
            print(f'{path.name} · M5 OK', flush=True)
    finally:
        del engine
        vis.unload()
        gc.collect()
        torch.cuda.empty_cache()
    return receipts


def evaluate(folder, paths, receipts, lock):
    from ocsd.vision import Vision
    model = Vision('cuda', cache_dir=os.environ.get('HF_HOME'))
    rows = []
    try:
        for path, rec in zip(paths, receipts, strict=True):
            scene = load_scene(str(path))
            if rec['sid'] != scene.sid:
                raise ValueError('Scene order differs from sealed manifest')
            score_path = folder/'scores'/(scene.sid+'.json')
            if score_path.exists():
                saved = read(score_path)
                if saved['lock'] != lock:
                    raise ValueError('Score refers to different internal decisions')
                validate_scores(pd.DataFrame(saved['rows']), {scene.sid: scene.n})
                if saved.get('rows_sha256') != digest(saved['rows']):
                    raise ValueError('Cached detector scores have changed')
                rows.extend(saved['rows'])
                continue
            case = []
            for seed in study.SEEDS:
                observed = {}
                for label,sha in rec['images'][str(seed)].items():
                    image = folder/'finals'/label/f'{scene.sid}_s{seed}.png'
                    if file_hash(image) != sha:
                        raise ValueError('Image changed after selection')
                    if sha not in observed:
                        with Image.open(image) as im:
                            det = model.owlv2(np.array(im.convert('RGB')), [o.cls for o in scene.objects], thr=.30)
                        c = consistency(scene, det, .10)
                        observed[sha] = {**{k:c[k] for k in study.METRICS},'n_preserved':c['n_preserved'],
                                         'matched_slots':json.dumps([i for i,(j,_) in enumerate(c['matched']) if j >= 0])}
                    case.append(dict(method=label,sid=scene.sid,seed=seed,n_obj=scene.n,**observed[sha]))
            validate_scores(pd.DataFrame(case), {scene.sid: scene.n})
            atomic_json(score_path,dict(lock=lock,rows=case,rows_sha256=digest(case)))
            rows.extend(case)
    finally:
        model.unload()
    data = pd.DataFrame(rows)
    study.check_panel(data,[p.name for p in paths],LABELS.values())
    return data


def validate_scores(data, counts):
    if not set(donor_holdout.STATS) <= set(data.columns):
        raise ValueError('Incomplete routed score columns')
    study.check_panel(data, counts, LABELS.values())
    for row in data.itertuples(index=False):
        n = counts[row.sid]
        slots = json.loads(row.matched_slots)
        if (row.n_obj != n or not isinstance(slots, list)
                or any(type(i) is not int or not 0 <= i < n for i in slots)
                or len(slots) != len(set(slots)) or row.n_preserved != len(slots)
                or not math.isclose(row.opr, len(slots) / n, abs_tol=1e-12, rel_tol=0)):
            raise ValueError(f'Inconsistent object matches for {row.sid}/{row.seed}/{row.method}')


def summarize(data, rule):
    per_scene = data.groupby(['sid','method']).opr.mean().unstack()
    effects = {ref:study.paired_slot_effect(data,ref,CANDIDATE) for ref in (BASE,TWO,BEFORE_REDRAW,AFTER_REDRAW)}
    primary = rule['reference']
    opr, lo, hi = study.m4_study.boot(per_scene[CANDIDATE])
    summary = data.groupby('method')[['n_preserved','n_obj']].sum().astype(int).to_dict('index')
    return dict(opr=opr, opr_ci95=[lo,hi], counts=summary, effects=effects, per_scene=per_scene.to_dict('index'),
                structural_means=study.scene_means(data).to_dict('index'),
                reference=primary,passed=study.above_opr(opr,.80) and study.above_opr(effects[primary]['delta'],0.))


def confirmed_h4(root, rule):
    """Open the paper stage only from the complete, reproducible H4 panel for this protocol."""
    folder = root/'h4'
    report_path = folder/'report.json'
    if not report_path.is_file():
        raise ValueError('Paper cần kết quả H4 vượt 80% và cao hơn đối chứng ghép cặp.')
    report = read(report_path)
    for key, path in [('protocol_sha256', root/'protocol.json'), ('scores_sha256', folder/'per_image.csv'),
                      ('decisions_sha256', folder/'decisions.json'), ('choices_sha256', folder/'choices.json')]:
        if not path.is_file() or file_hash(path) != report.get(key):
            raise ValueError(f'Incomplete or changed H4 evidence: {path.name}')
    paths = study.pilot_scenes(4)
    counts = {p.name: read(p/'scene.json')['n_obj'] for p in paths}
    choices = read(folder/'choices.json')
    expected = {(sid, seed) for sid in counts for seed in study.SEEDS}
    if len(choices) != len(expected) or {(c['sid'], c['seed']) for c in choices} != expected:
        raise ValueError('Incomplete H4 choices')
    seeds = {str(s) for s in study.SEEDS}
    receipts = []
    for path in paths:
        items = [c for c in choices if c['sid'] == path.name]
        receipts.append(checked_files(folder, folder/'decisions'/(path.name+'.json'), digest(items), seeds))
    if digest(receipts) != digest(read(folder/'decisions.json')):
        raise ValueError('Changed H4 decisions')
    panel = pd.read_csv(folder/'per_image.csv', float_precision='round_trip')
    validate_scores(panel, counts)
    actual = summarize(panel, rule)
    if (report.get('stage') != 'h4' or any(digest(report.get(k)) != digest(v) for k,v in actual.items())
            or not actual['passed']):
        raise ValueError('Paper cần kết quả H4 vượt 80% và cao hơn đối chứng ghép cặp.')
    return file_hash(report_path)


def package(folder):
    archive = folder/f'ocsd_routed_{folder.name}_results.zip'
    temp = archive.with_suffix('.partial')
    files = [folder.parent/'protocol.json',folder/'report.json',folder/'choices.json',folder/'decisions.json',
             folder/'per_image.csv',*sorted((folder/'finals').rglob('*.png')),*sorted((folder/'decisions').glob('*.json'))]
    with ZipFile(temp,'w',compression=ZIP_DEFLATED) as out:
        for path in files:
            out.write(path,path.relative_to(folder.parent),compress_type=ZIP_STORED if path.suffix=='.png' else ZIP_DEFLATED)
    temp.replace(archive)
    return archive


def run(drive, selection, stage='h4'):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Chọn runtime GPU trên Colab.')
    plan, cfgs, historical = load_protocol(selection)
    root = Path(drive)/'routed_sd15_v1'/digest(plan)[:16]
    donor_holdout.freeze(root/'protocol.json',plan)
    folder = root/stage
    if stage == 'paper':
        h4_sha = confirmed_h4(root, plan['policy'])
        paths = paper_dense_inputs.paper_scenes(plan['paper'])
    elif stage == 'h4':
        paths = study.pilot_scenes(4)
    else:
        raise ValueError('Unknown study stage')
    print(f'{stage} · {folder}',flush=True)
    if not (folder/'choices.json').exists():
        donor_holdout.render(folder,paths,cfgs)
    choices = donor_holdout.select_from_outputs(folder,paths)
    donor_holdout.freeze(folder/'choices.json',choices)
    receipts = route(folder,paths,choices,cfgs[study.ALTERNATE],plan['policy'])
    donor_holdout.freeze(folder/'decisions.json',receipts)
    lock = file_hash(folder/'decisions.json')
    data = evaluate(folder,paths,receipts,lock)
    data.to_csv(folder/'per_image.csv',index=False)
    result = summarize(data,plan['policy'])
    if stage == 'paper':
        result['benchmark'] = study.compare(data[data.method==CANDIDATE],historical,plan['paper'])
        result['passed'] = result['benchmark']['achieved']
        result['h4_report_sha256'] = h4_sha
    audits = [audit for r in receipts for audit in r['audits'].values()]
    render_seconds = sum(c['two_render_seconds'] for c in choices)
    framed_seconds = render_seconds + sum(a['stage1']['seconds'] for a in audits)
    routed_seconds = framed_seconds + sum(a['stage2_seconds'] for a in audits)
    shared_path = {BASE: framed_seconds, BEFORE_REDRAW: routed_seconds}
    if plan['policy']['budget'] == 2:
        shared_path[TWO] = routed_seconds
    shared_path[AFTER_REDRAW] = routed_seconds + sum(a['redraw_seconds'] for a in audits)
    shared_path[CANDIDATE] = shared_path[AFTER_REDRAW] + sum(a['align_seconds'] for a in audits)
    result['shared_path_seconds_excluding_shared_M2_M3'] = shared_path
    report_file = folder/'report.json'
    gpu = read(report_file)['gpu'] if report_file.is_file() else torch.cuda.get_device_name()
    result.update(stage=stage,protocol_sha256=file_hash(root/'protocol.json'),decisions_sha256=lock,
                  scores_sha256=file_hash(folder/'per_image.csv'),choices_sha256=file_hash(folder/'choices.json'),
                  gpu=gpu,
                  total_route_seconds=sum(r['route_seconds'] for r in receipts),
                  two_arm_render_seconds_excluding_shared_M2_M3=render_seconds)
    donor_holdout.freeze(report_file,result)
    return package(folder)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drive-root',required=True,type=Path)
    parser.add_argument('--selection',required=True,type=Path)
    parser.add_argument('--stage',choices=['h4','paper'],default='h4')
    parser.add_argument('--receipt',type=Path)
    args=parser.parse_args()
    archive=run(args.drive_root,args.selection,args.stage)
    print(archive,flush=True)
    if args.receipt:
        args.receipt.write_text(str(archive))
