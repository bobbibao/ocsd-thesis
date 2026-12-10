"""Score frozen refinements of exact Colab-16 full images on H6 and then the original paper layouts."""
import argparse
from io import BytesIO
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ocsd import dense_study as study
from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.provenance import digest, file_hash
from tools import confirmation_holdout as old, donor_holdout, paper_dense_inputs

BASE, FINAL = 'colab16_rank', study.FINAL
AUDIT = study.ROOT / 'reports/m5_rank_confirmation'
AUDIT_SHA = '48a8fbe90063eca7f6d5ee34209ecd576ba28856cc93d1b21ac198468ff5c61e'
CPU_SHA = '1cb9b74f75e0c8d2f4ed1e2530935cd0acbd7455820efe09fe0fdb109ec9cac3'
OWL_SHA = 'e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7'


def read(path):
    return json.loads(Path(path).read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verified_image(path, sha):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == sha, f'Sealed PNG changed: {path}')
    with Image.open(BytesIO(raw)) as im:
        check(im.format == 'PNG' and im.mode == 'RGB' and im.size == (512,512), f'Expected whole RGB scene: {path}')
        return np.array(im)


def key_rows(rows, keys, expected):
    result = {tuple(r[k] for k in keys): r for r in rows}
    check(len(result) == len(rows) and set(result) == set(expected), 'Missing, duplicate or unregistered scene/seed')
    return result


def stage_inputs(stage, cache, manifest, method_lock):
    audit_file, cpu_file = AUDIT/'audit.json', AUDIT/'independent_cpu.json'
    check(file_hash(audit_file) == AUDIT_SHA and file_hash(cpu_file) == CPU_SHA, 'Historical verification changed')
    audit, independent = read(audit_file), read(cpu_file)
    check(audit['packet_sha256'] == independent['packet_sha256'] and independent['owl_sha256'] == OWL_SHA,
          'Colab-16 verifier and archived scorer disagree')
    report_file = AUDIT/stage/'report.json'
    check(file_hash(report_file) == audit['stages'][stage]['report_sha256'], 'Historical report changed')
    csv = AUDIT/stage/'per_image.csv'
    check(file_hash(csv) == read(report_file)['scores_sha256'], 'Historical score CSV changed')
    history = pd.read_csv(csv,float_precision='round_trip')
    method_sha = file_hash(method_lock)
    doc = read(manifest)
    check(doc['stage'] == stage and doc['lock_sha256'] == method_sha, 'Wrong stage or method lock')
    if stage == 'h6':
        paths = old.h6_inputs()
    else:
        p,_ = study.references()
        paths = paper_dense_inputs.paper_scenes(p)
    scenes = {p.name:load_scene(str(p)) for p in paths}
    expected = {(sid,k) for sid in scenes for k in study.SEEDS}
    finals = key_rows(doc['rows'],('sid','seed'),expected)
    index = read(cache/stage/'index.json')
    check(index['stage'] == stage, 'Wrong Colab cache')
    inputs = key_rows(index['rows'],('sid','seed'),expected)
    study.check_panel(history,scenes,(old.REFERENCE,old.CANDIDATE))
    records = history[history.method == old.CANDIDATE].set_index(['sid','seed'])
    cpu = independent['stages'][stage]
    check(not cpu['discrepancies'], 'Archived CPU slot identity discrepancy')
    by_proposal = key_rows(cpu['rows'],('sid','seed'),{(sid,k) for sid in scenes for k in range(4)})
    ordered = []
    for sid,k in sorted(expected):
        scene = scenes[sid]
        r, idx = finals[sid,k], inputs[sid,k]
        check(type(r['seed']) is int and idx['selected'] in ('peer','auxiliary'), 'Invalid seed or selection')
        n = scene.n
        rec = records.loc[(sid,k)]
        chosen = idx['proposals'][idx['selected']]
        actual_seed = k if idx['selected']=='peer' else k+2
        prev = by_proposal[sid,actual_seed]
        check(chosen['seed'] == actual_seed and prev['selected'] and prev['proposal'] == idx['selected']
              and r['source_sha256'] == chosen['sha256'] == prev['png_sha256']
              and prev['slots'] == json.loads(rec.matched_slots) and n == prev['n'] == idx['n_obj'] == rec.n_obj
              and math.isclose(len(prev['slots'])/n,rec.opr,abs_tol=1e-12),
              'Source differs from verified Colab-16 selection or its scores')
        check(file_hash(Path(chosen['path'])) == chosen['sha256'], 'Cached winner PNG changed')
        source, final = (manifest.parent / r[field] for field in ('source_file','final_file'))
        for path, sha in [(source,r['source_sha256']),(final,r['final_sha256'])]:
            verified_image(path,sha)
        ordered.append((scene,k,r,source,final,prev))
    return ordered,history


def slot_values(model,scene,img):
    c = consistency(scene,model(img,[o.cls for o in scene.objects],thr=.30),.10)
    slots = [i for i,(j,_) in enumerate(c['matched']) if j>=0]
    return {**{m:c[m] for m in study.METRICS},'matched_slots':json.dumps(slots),'n_preserved':len(slots)}


def score_rows(inputs, directory, frozen, weights, cached_only=False):
    model = None
    rows = []
    for scene,k,r,src,dst,prev in inputs:
        path = directory/'observations'/f'{scene.sid}_s{k}.json'
        if not path.is_file():
            check(not cached_only, 'Missing H6 verification receipt')
            if model is None:
                from ocsd.vision import OWLv2
                model = OWLv2('cpu',str(weights))
            pair = []
            seen = {}
            for arm,file,sha in [(BASE,src,r['source_sha256']),(FINAL,dst,r['final_sha256'])]:
                if sha not in seen:
                    seen[sha] = slot_values(model,scene,verified_image(file,sha))
                pair.append(dict(sid=scene.sid,seed=k,n_obj=scene.n,method=arm,png_sha256=sha,**seen[sha]))
            donor_holdout.freeze(path,dict(lock=frozen,rows=pair,rows_sha256=digest(pair)))
            print(scene.sid,k,flush=True)
        rec = read(path)
        pair = rec['rows']
        check(rec['lock']==frozen and digest(pair)==rec['rows_sha256'] and len(pair)==2,'Score receipt mismatch')
        for row,arm,sha in zip(pair,(BASE,FINAL),(r['source_sha256'],r['final_sha256'])):
            slots = json.loads(row['matched_slots'])
            check((row['sid'],row['seed'],row['n_obj'],row['method'],row['png_sha256']) ==
                  (scene.sid,k,scene.n,arm,sha) and isinstance(slots,list) and len(set(slots))==len(slots)
                  and all(type(v) is int and 0<=v<scene.n for v in slots)
                  and len(slots)==row['n_preserved'] and math.isclose(len(slots)/scene.n,row['opr'],abs_tol=1e-12),
                  'Incomplete or inconsistent OWLv2 per-image row')
        check(json.loads(pair[0]['matched_slots']) == prev['slots'] and all(
            math.isclose(pair[0][m],prev[m],abs_tol=2e-6,rel_tol=0) for m in study.METRICS),
            f'Fresh source OWLv2 disagrees with independent Colab-16 CPU scores: {scene.sid}, {k}')
        rows.extend(pair)
    return pd.DataFrame(rows)


def summary(frame,history,stage):
    scenes = list(history.sid.unique())
    study.check_panel(frame,scenes,(BASE,FINAL))
    pairs = frame.groupby(['sid','method']).opr.mean().unstack()
    effect = study.paired_slot_effect(frame,BASE,FINAL)
    opr,lo,hi = study.m4_study.boot(pairs[FINAL].to_numpy())
    changes = []
    for (sid,k),group in frame.groupby(['sid','seed']):
        table=group.set_index('method')
        before,after = (set(json.loads(table.loc[arm,'matched_slots'])) for arm in (BASE,FINAL))
        changes.append(dict(sid=sid,seed=int(k),gained=sorted(after-before),lost=sorted(before-after)))
    result = dict(stage=stage,reference=BASE,opr=opr,opr_ci95=[lo,hi],effect=effect,
                  structural_means=study.scene_means(frame).to_dict('index'),
                  counts=frame.groupby('method')[['n_preserved','n_obj']].sum().astype(int).to_dict('index'),
                  per_scene=pairs.to_dict('index'),slot_changes=changes,
                  gained=sum(len(c['gained']) for c in changes),lost=sum(len(c['lost']) for c in changes),
                  passed=study.above_opr(opr,.80) and study.above_opr(effect['delta'],0.))
    if stage=='paper':
        ref,historical=study.references()
        compare=study.compare(frame[frame.method==FINAL],historical,ref)
        old_peer=float(study.scene_means(history).loc[old.REFERENCE,'opr'])
        compare.update(colab16_opr=float(pairs[BASE].mean()),colab15_peer_opr=old_peer,
                       first_including_recent=bool(compare['first_by_mean'] and study.above_opr(effect['delta'],0.)
                                                  and study.above_opr(opr,old_peer)))
        result['benchmark']=compare
        result['passed']=bool(compare['first_including_recent'] and compare['exceeds_target'])
    return result


def process(stage, cache, manifest, method_lock, output_root, weights, cached_only=False):
    check(stage in ('h6','paper'),'Unknown stage')
    directory=output_root/stage
    run_meta=directory/'run.json'
    provenance=dict(stage=stage,manifest_sha256=file_hash(manifest),method_sha256=file_hash(method_lock),
                    runner_sha256=file_hash(__file__),source_cpu_sha256=CPU_SHA,source_audit_sha256=AUDIT_SHA,
                    owl_sha256=file_hash(weights/'model.safetensors'),manifest_path=str(manifest.resolve()))
    check(provenance['owl_sha256']==OWL_SHA,'Wrong scorer checkpoint')
    if stage=='paper':
        registration=read(output_root/'h6/run.json')
        gate=process('h6',cache,Path(registration['manifest_path']),method_lock,output_root,weights,cached_only=True)
        check(gate['passed'],'Paper stage requires an H6 scene mean above .80 and positive paired gain over Colab 16')
        provenance['h6_report_sha256']=file_hash(output_root/'h6/report.json')
    inputs,history=stage_inputs(stage,cache,manifest,method_lock)
    if cached_only:
        check(read(run_meta)==provenance,'H6 registration differs')
    else:
        donor_holdout.freeze(run_meta,provenance)
    frame=score_rows(inputs,directory,digest(provenance),weights,cached_only)
    check(file_hash(manifest)==provenance['manifest_sha256'] and file_hash(method_lock)==provenance['method_sha256'],
          'Frozen manifest or method changed while scores were collected')
    result=summary(frame,history,stage)
    csv=directory/'per_image.csv'
    contents=frame.to_csv(index=False).encode()
    if csv.exists() or cached_only:
        check(csv.read_bytes()==contents,'Sealed per-image score CSV changed')
    else:
        tmp=csv.with_suffix('.partial')
        tmp.write_bytes(contents)
        tmp.replace(csv)
    result.update(registration_sha256=file_hash(run_meta),scores_sha256=file_hash(csv))
    report=directory/'report.json'
    if cached_only:
        check(digest(read(report))==digest(result),'H6 gate does not reproduce')
    else:
        donor_holdout.freeze(report,result)
    return result


if __name__=='__main__':
    import torch
    import cv2
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('h6','paper'),required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--lock',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=Path.home()/'.cache/ocsd/colab16')
    p.add_argument('--weights',type=Path,default=Path.home()/'.cache/ocsd/ocsd_owl_cfd3195')
    a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    result=process(a.stage,a.cache,a.manifest,a.lock,a.output_root,a.weights)
    print(f"{a.stage} {result['opr']:.4%}  passed={result['passed']}",flush=True)
