"""Check the Colab 15 H5 packet against its published protocol and reconstruct its comparison."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from PIL import Image
from scipy.stats import binomtest

from ocsd.provenance import atomic_json, digest, file_hash
from tools import build_heldout_v5 as source
from tools import donor_holdout, donor_replay, peer_holdout as run, routed_holdout


def require(condition, context):
    if not condition:
        raise ValueError(context)


def equal_statistic(left, right):
    """Pandas aggregate reductions may vary by an ulp between the Colab and replay versions."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys()==right.keys() and all(equal_statistic(left[k],right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left)==len(right) and all(equal_statistic(a,b) for a,b in zip(left,right))
    if isinstance(left, float) and isinstance(right,(float,int)):
        return math.isclose(left,right,abs_tol=1e-12,rel_tol=0.)
    return type(left)==type(right) and left==right


def verify(packet, out):
    paths = run.h5_paths()
    scenes = {p.name:run.read(p/'scene.json') for p in paths}
    keys = [k for scene in scenes.values() for k in source.scene_keys(scene['objects'])]
    overlap = {k:len(set(keys) & v) for k,v in source.reference_inventory().items()}
    require(len(keys) == len(set(keys)) == 104 and not any(overlap.values()), 'H5 drawing identities')
    return_files = ['h5/report.json','h5/per_image.csv']
    with ZipFile(packet) as outer:
        require(set(outer.namelist()) == set(return_files+['h5_results.zip']) and len(outer.namelist())==3 and outer.testzip() is None, 'packet/CRC')
        raw = outer.read('h5_results.zip')
        with ZipFile(BytesIO(raw)) as archive:
            require(archive.testzip() is None, 'inner CRC')
            files = set(return_files+['protocol.json','h5/choices.json','h5/baseline_decisions.json','h5/decisions.json'])
            def read(name):
                files.add(name)
                return json.loads(archive.read(name))
            for f in return_files:
                require(outer.read(f) == archive.read(f), f)
            report = read('h5/report.json')
            for key,name in [('protocol','protocol.json'),('choices','h5/choices.json'),('baseline_decisions','h5/baseline_decisions.json'),('decisions','h5/decisions.json'),('scores','h5/per_image.csv')]:
                require(sha256(archive.read(name)).hexdigest() == report[key+'_sha256'], name)
            protocol = read('protocol.json')
            registered,_,_ = run.load_protocol(run.H5/'selection.json')
            for k in ('policy','selection_sha256','paper','models','arms','code','runner_sha256'):
                require(digest(protocol[k]) == digest(registered[k]), k)
            choices = read('h5/choices.json')
            baselines = read('h5/baseline_decisions.json')
            peers = read('h5/decisions.json')
            require([r['sid'] for r in baselines]==list(scenes)==[r['sid'] for r in peers], 'global receipts')
            require(len(choices)==24 and {(r['sid'],r['seed']) for r in choices}=={(s,i) for s in scenes for i in run.study.SEEDS}, 'choice pairs')
            score_rows = []
            wins,accepted = 0,0
            identical = 0
            for baseline,peer in zip(baselines,peers,strict=True):
                sid = baseline['sid']
                selected = [c for c in choices if c['sid']==sid]
                require(read('h5/decisions/'+sid+'.json')==baseline and read('h5/peer_decisions/'+sid+'.json')==peer, sid)
                require(baseline['choice_id']==digest(selected) and peer['source_receipt']==digest(baseline), sid+'/decision chain')
                score = read('h5/scores/'+sid+'.json')
                require(score['lock']==report['decisions_sha256'] and score['rows_sha256']==digest(score['rows']), sid+'/score')
                require(all(r['sid']==sid for r in score['rows']), sid+'/score scope')
                score_rows.extend(score['rows'])
                for choice in selected:
                    seed = choice['seed']
                    i = str(seed)
                    logs = [read(f'h5/outputs/quickdraw/{arm}/{sid}_s{seed}.json') for arm in donor_holdout.ARMS]
                    for arm,log in zip(donor_holdout.ARMS,logs,strict=True):
                        require(log['sid']==sid and log['seed']==seed and log['method']==arm and log['n_obj']==scenes[sid]['n_obj'] and log['cfg']==protocol['arms'][arm], sid+'/generation')
                    arm,scores = donor_replay.select_donor(*logs)
                    require(arm==choice['selected'] and scores==choice['internal_scores'] and logs[donor_holdout.ARMS.index(arm)]['sha256']==choice['image_sha256'], sid+'/donor')
                    require(choice['two_render_seconds']==sum(x['scene_time'] for x in logs), sid+'/render times')
                    prev=baseline['audits'][i]
                    require(prev['sid']==sid and prev['seed']==seed and prev['source_png_sha256']==choice['image_sha256'] and prev['selected_arm']==arm, sid+'/baseline seed')
                    pair=peer['images'][i]
                    require(pair[run.BASE]==baseline['images'][i][routed_holdout.CANDIDATE] and set(pair)==set(run.ARMS),sid+'/images')
                    for method,sha in pair.items():
                        name=run.image_path(Path('h5'),sid,seed,method).as_posix()
                        image=archive.read(name)
                        files.add(name)
                        require(sha256(image).hexdigest()==sha, name)
                        with Image.open(BytesIO(image)) as im:
                            require(im.mode=='RGB' and im.format=='PNG' and im.size==(512,512),name+'/frame')
                            im.verify()
                    audit=peer['audits'][i]
                    require(len(audit['routes'])==len(audit['steps'])<=2,sid+'/repair budget')
                    for route,step in zip(audit['routes'],audit['steps'],strict=True):
                        require(route['target']==step['target'] and route['donor']==step['donor'],sid+'/repair target')
                        if step['accepted']:
                            require(step['retained_all'] and (step['target_recovered'] or step['margin_after']>step['margin_before']),sid+'/accepted proposal')
                    identical+=int(pair[run.BASE]==pair[run.CANDIDATE])
                    wins+=len(audit['steps'])
                    accepted+=sum(t['accepted'] for t in audit['steps'])
            require(len(archive.namelist())==len(files) and set(archive.namelist())==files,'archive scope')
            panel=pd.read_csv(BytesIO(archive.read(return_files[1])),float_precision='round_trip')
            require(panel.equals(pd.DataFrame(score_rows)), 'CSV / cached OWLv2 scores')
            recomputed=run.summarize(panel,paths)
            for k,v in recomputed.items():
                require(equal_statistic(v, report[k]), 'reported statistic '+k)
            t=report['costs']
            require(t['peer_accepted']==accepted and t['peer_proposals']==wins,'acceptance count')
            require(report['stage']=='h5' and not recomputed['passed'], 'H5 gate')
            out.mkdir(parents=True,exist_ok=True)
            for name in return_files:
                (out/Path(name).name).write_bytes(archive.read(name))
    different = [v['delta'] for v in recomputed['per_scene'].values()]
    npos=sum(v>1e-12 for v in different); nneg=sum(v < -1e-12 for v in different)
    return dict(packet_sha256=file_hash(packet),inner_sha256=sha256(raw).hexdigest(),
                published_notebook_commit='ce6f91540e6e867489ee59c188b0122c203d130a',
                published_runtime_commit='27bde8a9df2f8f8d8c41feb634b7f8c702a009a6',
                protocol_sha256=report['protocol_sha256'],selection_sha256=protocol['selection_sha256'],
                model_pins=len(protocol['models']),code_sha256_entries=len(protocol['code']),
                manifest_sha256=file_hash(run.H5/'manifest.json'),input_file_count=len(run.read(run.H5/'manifest.json')),
                scene_source_overlap=overlap,unique_source_drawings=len(set(keys)),
                decoded_rgb_pngs=48,byte_identical_pairs=identical,outer_members=3,inner_members=len(files),
                donor_choices_reproduced=len(choices),paired_scene_seed_observations=24,score_rows=len(panel),
                candidate_opr=report['opr'],reference_opr=report['effect']['baseline_opr'],
                counts=report['counts'],gained=report['gained'],lost=report['lost'],
                macro_paired_gain=report['effect']['delta'],paired_scene_bootstrap_ci95=report['effect']['scene_bootstrap_ci95'],
                scene_wins=npos,scene_losses=nneg,scene_ties=len(different)-npos-nneg,
                exact_two_sided_scene_sign_p=binomtest(npos,npos+nneg).pvalue if npos+nneg else 1.,
                gap_to_80pp=(.8-report['opr'])*100,status='failed_registered_H5_gate',paper_runs_in_packet=0,
                limitations='Unscored donor and intermediate PNGs are retained on the Colab Drive. Their logged identities were linked to the archived receipts. Both final full frames in every pair are present.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('packet',type=Path)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    atomic_json(args.output_dir/'audit.json',verify(args.packet,args.output_dir))
