"""Audit the returned Colab 16 packet and recover byte-identical whole-scene proposals."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from ocsd.data import load_scene
from ocsd.provenance import atomic_json, digest, file_hash
from reports.m5_peer_h5.verify import equal_statistic, require
from tools import confirmation_holdout as run, grounded_rank, ranking_budget


def index_archive(stage, inner, paths, cache):
    """Keep both source images per pair; the reported selected image is content-addressed."""
    cache = (cache/stage).resolve()
    decisions = json.loads(inner.read(stage+'/candidate_decisions.json'))
    rows = []
    require([r['sid'] for r in decisions]==[p.name for p in paths],stage+'/scene identities')
    for scene_path, rec in zip(paths,decisions,strict=True):
        if stage=='paper':
            dst = cache/'scenes'/scene_path.name
            shutil.copytree(scene_path,dst,dirs_exist_ok=True)
            scene_path = dst
        n = run.read(scene_path/'scene.json')['n_obj']
        sid = rec['sid']
        for seed in run.study.SEEDS:
            r=rec['rows'][str(seed)]
            sources={}
            for key,actual_seed,dir_name in [('peer',seed,'peer_finals'),('auxiliary',seed+2,'auxiliary/finals')]:
                member=f'{stage}/{dir_name}/{sid}_s{actual_seed}.png'
                payload=inner.read(member)
                expected=r['sample_hashes'][key]
                require(sha256(payload).hexdigest()==expected,member)
                with Image.open(BytesIO(payload)) as im:
                    require(im.size==(512,512) and im.mode=='RGB' and im.format=='PNG',member+'/format')
                    pix=im.tobytes()
                    rgbsha=sha256(pix).hexdigest()
                    budget_key=sha256(str(im.size).encode()+pix).hexdigest()
                dest=cache/dir_name/f'{sid}_s{actual_seed}.png'
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists() or file_hash(dest)!=expected:
                    dest.write_bytes(payload)
                sources[key]=dict(path=str(dest),sha256=expected,rgb_sha256=rgbsha,budget_key=budget_key,seed=actual_seed)
            chosen=r['selected']
            require(r['reference']==sources['peer']['sha256'] and r['candidate']==sources[chosen]['sha256'] and
                    r['auxiliary_seed']==seed+2, sid+'/winner image')
            rows.append(dict(sid=sid,seed=seed,n_obj=n,scene_path=str(scene_path.resolve()),
                        selected=chosen,proposals=sources))
    info=dict(stage=stage,rows=rows)
    atomic_json(cache/'index.json',info)
    return info


def indices(packet,cache):
    plan,_,_=run.load_plan()
    with ZipFile(packet) as outer:
        for stage,paths in [('h6',run.h6_inputs()),('paper',run.paper_dense_inputs.paper_scenes(plan['paper']))]:
            with ZipFile(BytesIO(outer.read(stage+'_results.zip'))) as inner:
                idx=index_archive(stage,inner,paths,cache)
                print(stage,len(idx['rows']),flush=True)


def validate_stage(inner, stage, paths, plan, historical, idx, cache, out):
    folder=cache/stage
    report_name=stage+'/report.json'
    read=lambda member: json.loads(inner.read(member))
    report=read(report_name)
    canonical=read('protocol.json')
    for key in plan:
        if key!='libraries':
            require(digest(canonical[key])==digest(plan[key]),'protocol/'+key)
    require(set(canonical)==set(plan), 'extra protocol settings')
    required={f'{stage}/{name}' for name in ('choices.json','baseline_decisions.json','decisions.json',
              'candidate_decisions.json','report.json','per_image.csv','ranking_budget/summary.json')} | {'protocol.json'}
    for p in paths:
        sid=p.name
        for prefix in ('evaluation','auxiliary/decisions','ranking_budget'):
            required.add(f'{stage}/{prefix}/{sid}.json')
        for seed in run.study.SEEDS:
            required.update({f'{stage}/peer_finals/{sid}_s{seed}.png', f'{stage}/auxiliary/finals/{sid}_s{seed+2}.png'})
    require(set(inner.namelist())==required and len(inner.namelist())==len(required) and inner.testzip() is None,stage+'/members')
    # Materialize only the frozen whitelist. The canonical budget evaluator replays the persisted scores.
    for member in sorted(required):
        if member.endswith('.png'):
            continue
        dest=cache/member
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(inner.read(member))
    code_sha=file_hash(cache/'protocol.json')
    for field,member in [('protocol_sha256','protocol.json'),('scores_sha256',stage+'/per_image.csv'),
                         ('decisions_sha256',stage+'/candidate_decisions.json')]:
        require(file_hash(cache/member)==report[field], member+'/receipt')
    choices=read(stage+'/choices.json')
    baselines=read(stage+'/baseline_decisions.json')
    before=read(stage+'/decisions.json')
    recs=read(stage+'/candidate_decisions.json')
    n_sources={p.name:run.read(p/'scene.json')['n_obj'] for p in paths}
    sids=list(n_sources)
    require(len(choices)==2*len(sids) and {(s['sid'],s['seed']) for s in choices}==
            {(s,k) for s in sids for k in run.study.SEEDS}, 'missing source choice')
    for phase in (baselines,before,recs):
        require([r['sid'] for r in phase]==sids,'pre-score panel order')
    rows={ (r['sid'],r['seed']):r for r in idx['rows']}
    selected_counts={'peer':0,'auxiliary':0}
    for p,base,prior,rec in zip(paths,baselines,before,recs,strict=True):
        sid=p.name
        scene=load_scene(str(p))
        n=scene.n
        selected=[r for r in choices if r['sid']==sid]
        require(base['choice_id']==digest(selected) and prior['source_receipt']==digest(base) and rec['source']==digest(prior),sid+'/generation seals')
        auxiliary=f'{stage}/auxiliary/decisions/{sid}.json'
        source=read(auxiliary)
        require(source['receipt_sha256']==digest({k:v for k,v in source.items() if k!='receipt_sha256'}),auxiliary+'/contents')
        require(source['n_obj']==n and source['sid']==sid and source['seeds']==[2,3]
                and source['inputs']==run.auxiliary_render._receipt_inputs(folder,scene),auxiliary+'/input identity')
        for seed in run.study.SEEDS:
            row=rows[sid,seed]
            k,kaux=str(seed),str(seed+2)
            sr=rec['rows'][k]
            c=next(c for c in selected if c['seed']==seed)
            require(c['n_obj']==n and base['audits'][k]['source_png_sha256']==c['image_sha256']
                    and base['audits'][k]['selected_arm']==c['selected'],sid+'/base source')
            require(base['images'][k][run.routed_holdout.CANDIDATE]==prior['images'][k][run.peer.BASE],sid+'/routed SHA')
            au,ac=source['audits'][kaux],source['choices'][kaux]
            require(ac['seed']==au['seed']==seed+2 and ac['selected']==au['selected_arm']
                    and au['source_png_sha256']==ac['sources'][ac['selected']]['image_sha256'],sid+'/aux seed')
            for ch in (c,ac):
                rank=ch['internal_scores']
                primary,alternate=run.donor_holdout.ARMS
                require(set(rank)=={primary,alternate} and ch['selected']==(alternate if rank[alternate]>rank[primary] else primary),sid+'/donor rank')
            require(sr['sample_hashes']=={key:val['sha256'] for key,val in row['proposals'].items()} and
                    row['proposals']['auxiliary']['sha256']==source['images'][kaux] and
                    row['proposals']['peer']['sha256']==prior['images'][k][run.peer.CANDIDATE],sid+'/paired source')
            for ev in sr['internal'].values():
                v=np.asarray(ev['views'],dtype=float)
                require(v.shape==(2,n,2) and np.isfinite(v).all() and (v>=0).all() and (v<=1+1e-9).all(),sid+'/view scores')
                robust=int((v[:,:,0]>=.35).all(axis=0).sum())
                quality=float(np.sqrt(v[:,:,0]*v[:,:,1]).min(axis=0).mean())
                require(robust==ev['robust_count'] and abs(quality-ev['quality'])<1e-12,sid+'/rank aggregate')
            chosen=grounded_rank.choose({name:sr['internal'][name] for name in ('peer','auxiliary')})
            require(chosen==row['selected'],sid+'/winner')
            selected_counts[chosen]+=1
            dst=run.image_path(folder,sid,seed,run.CANDIDATE)
            dst.parent.mkdir(parents=True,exist_ok=True)
            src=Path(row['proposals'][chosen]['path'])
            if dst.is_symlink() and dst.resolve()!=src:
                dst.unlink()
            if not dst.exists():
                dst.symlink_to(src)
            require(file_hash(dst)==row['proposals'][chosen]['sha256'],str(dst))
        candidate_meta=folder/'candidate_decisions'/f'{sid}.json'
        atomic_json(candidate_meta,rec)
        require(run.verify_images(folder,sid,prior)==rec,sid+'/full verified image and scene chain')
    panel=run.evaluate(folder,paths,recs,report['decisions_sha256'],cached_only=True)
    orig=pd.read_csv(folder/'per_image.csv',float_precision='round_trip')
    require(panel.equals(orig),stage+'/CSV and per-scene OWLv2 slot receipts')
    summary=run.summarize(panel,paths)
    budget=ranking_budget.evaluate(folder,paths,panel)
    require(equal_statistic(report['equal_compute'],budget) and
            equal_statistic(read(stage+'/ranking_budget/summary.json'),budget),stage+'/equal compute')
    if stage=='paper':
        compare=run.study.compare(panel[panel.method==run.CANDIDATE],historical,plan['paper'])
        compare['first_including_peer']=compare['first_by_mean'] and run.study.above_opr(summary['effect']['delta'],0.)
        summary.update(benchmark=compare,passed=compare['exceeds_target'] and compare['first_including_peer'])
    for k,v in summary.items():
        require(equal_statistic(v,report[k]),stage+'/statistic '+k)
    target=out/stage
    target.mkdir(parents=True,exist_ok=True)
    for fname in ('report.json','per_image.csv'):
        (target/fname).write_bytes(inner.read(stage+'/'+fname))
    return dict(archive_members=len(required),matched_decision_rows=len(rows),full_images_verified=2*len(rows),
                source_donor_choice_rows=len(choices),per_image_owl_receipts=len(panel),selected_counts=selected_counts,
                correct_true_seed_pairs=[[0,2],[1,3]],protocol_sha256=code_sha,runner_sha256=canonical['h6_runner_sha256'],
                archive_code_files=len(canonical['code']),pinned_models=canonical['models'],libraries=canonical['libraries'],
                report_sha256=file_hash(target/'report.json'),counts=report['counts'],opr=report['opr'],
                paired_delta=summary['effect']['delta'],gained=summary['gained'],lost=summary['lost'],
                gain_vs_uniform=budget['delta'],exceeds_80=run.study.above_opr(report['opr'],.80),passed=summary['passed'])


def verify(packet, cache, out):
    plan,_,historical=run.load_plan()
    stats={}
    with ZipFile(packet) as outer:
        expected={f'{s}_results.zip' for s in ('h6','paper')} | {f'{s}/{f}' for s in ('h6','paper') for f in ('report.json','per_image.csv')}
        require(set(outer.namelist())==expected and len(outer.namelist())==len(expected) and outer.testzip() is None,'outer packet')
        for stage,paths in [('h6',run.h6_inputs()),('paper',run.paper_dense_inputs.paper_scenes(plan['paper']))]:
            raw=outer.read(stage+'_results.zip')
            with ZipFile(BytesIO(raw)) as inner:
                for f in ('report.json','per_image.csv'):
                    name=stage+'/'+f
                    require(inner.read(name)==outer.read(name),name+'/two copies')
                idx=index_archive(stage,inner,paths,cache)
                result=validate_stage(inner,stage,paths,plan,historical,idx,cache,out)
                result['inner_sha256']=sha256(raw).hexdigest()
                stats[stage]=result
    h6,paper=stats['h6'],stats['paper']
    pr=run.read(out/'paper/report.json')
    require(h6['protocol_sha256']==paper['protocol_sha256'] and h6['passed']
            and pr['h6_report_sha256']==h6['report_sha256'],'H6 gate and original paper linkage')
    paper['first_including_peer']=pr['benchmark']['first_including_peer']
    paper['archived_comparison_oprs']={arm:values['opr'] for arm,values in pr['benchmark']['means'].items()}
    return dict(packet_sha256=file_hash(packet),stages=stats,
                limits='The packet includes every scored proposal and sealed generation receipts. Raw intermediate donor PNGs and their detailed logs were retained on Colab Drive.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('packet',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    atomic_json(a.out/'audit.json',verify(a.packet,a.cache,a.out))
