"""Single-result paired mask development evaluation on H2 before access to prospective outputs."""
import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from ocsd.data import load_scene
from ocsd.dense_study import pilot_scenes
from ocsd.provenance import file_hash
from reports.m5_peer_dev import run as prior
from reports.m5_routing_dev import repair as metrics
from tools import pairmask, grounded_rank, peer_instance, routed_placement

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'reports/m5_peer_dev'
RANK=ROOT/'reports/m5_rank_dev'
CACHE=Path.home()/'.cache/ocsd'
MODELS=dict(gdino=CACHE/'ocsd_gdino_12bdfa',sam=CACHE/'ocsd_sam_87aecf',owl=CACHE/'ocsd_owl_cfd3195')

def run(stage):
    scenes={p.name:load_scene(str(p)) for p in pilot_scenes(2)}
    refs={(r['sid'],r['seed']):r for r in prior.read(BASE/'repair.json')['rows']}
    inputs={f'{s}/{k}':r['final_sha256'] for (s,k),r in refs.items()}
    if len(scenes)!=6 or len(refs)!=12 or any(file_hash(BASE/r['final'])!=r['final_sha256'] for r in refs.values()):
        raise ValueError('H2 peer input mismatch')
    lock=dict(source=inputs,code={str(Path(p).relative_to(ROOT)):file_hash(p) for p in
              (__file__,pairmask.__file__,grounded_rank.__file__,peer_instance.__file__,routed_placement.__file__)},
              ranking_receipt=file_hash(RANK/'decisions.json'),checkpoints={k:prior.WEIGHTS[k] for k in MODELS},
              hypothesis='Select one peer render using two-view internal grounding, then recover complementary requested slots from the other immutable whole image with SAM-only native-coordinate foreground. Context pixels stay in the selected scene. Previous rectangle and within-scene repairs provided motivation; independent evaluation is required.',
              rule='Rank original and mirrored Grounding DINO .20 detections in original coordinates as in locked rank experiment. Donor target must be .35-confident and IoU >= .30 in both views and have stronger minimum sqrt(score * IoU). Receiver must have confidence below .50 or IoU below .30 in at least one view. Route at most two, prioritize lost two-view support, then largest gain. Native donor SAM box uses original view; intersect with target box and protect other .35-matched boxes/silhouettes across both renders and both views. Fixed one-pixel edge feather, no registration warp. Accept if target is .35-detected in both views and all other previously .35-matched slots are retained separately in each view. If target already robust, require improvement of its score times IoU in both views.',
              endpoint='One selected image per each of six H2 layouts, using seeds 0 and 1 as paired proposals. Compare directly to frozen best-of-two on those same inputs. External original-view OWLv2 .30 / Hungarian IoU .10 evaluated only after all choices and images are sealed. Require strict scene-macro increase over rank-only and >.80 for promotion. H6/paper and H5 not used.')
    prior.bind(HERE/'lock.json',lock)
    if stage=='lock':return
    known=prior.read(RANK/'decisions.json')['pairs']
    rows=[]
    if stage=='repair':
        gdino=prior.model(MODELS,'gdino','cpu')
        class V:
            def __init__(self):self.gdino=gdino;self._sam=None
            @property
            def sam(self):
                if self._sam is None:self._sam=prior.model(MODELS,'sam','mps')
                return self._sam
        vis=V()
        for sid,scene in scenes.items():
            originals={s:prior.image(BASE/refs[sid,s]['final']) for s in (0,1)}
            out,trace=pairmask.run_pair(vis,scene,originals)
            if trace['selected']!=known[sid]:
                raise ValueError('Locked two-view rank winner differs')
            fn=f'finals/{sid}.png'
            rows.append(dict(sid=sid,reference_seed=known[sid],reference_sha256=refs[sid,known[sid]]['final_sha256'],
                             final=fn,final_sha256=metrics.write_image(HERE/fn,out),audit=trace))
            print(sid,len(trace['steps']),sum(t['accepted'] for t in trace['steps']),flush=True)
            torch.mps.empty_cache()
        prior.bind(HERE/'decisions.json',json.loads(json.dumps(dict(lock=file_hash(HERE/'lock.json'),rows=rows))))
        return
    rec=prior.read(HERE/'decisions.json')
    if rec['lock']!=file_hash(HERE/'lock.json') or {r['sid'] for r in rec['rows']}!=set(scenes) or len(rec['rows'])!=6:
        raise ValueError('Incomplete decisions')
    assert all(file_hash(HERE/r['final'])==r['final_sha256'] for r in rec['rows'])
    ext=prior.model(MODELS,'owl','cpu')
    expected={(r['sid'],r['seed']):r['peer'] for r in prior.read(BASE/'independent_cpu.json')['rows']}
    for row in rec['rows']:
        sid=row['sid'];scene=scenes[sid];k=row['reference_seed']
        before=metrics.matches(metrics.infer(ext,scene,prior.image(BASE/refs[sid,k]['final']),.30)[1])
        if before!=expected[sid,k]:raise ValueError('Original OWL slots changed')
        after=metrics.matches(metrics.infer(ext,scene,prior.image(HERE/row['final']),.30)[1])
        rows.append(dict(sid=sid,seed=k,n=scene.n,baseline=before,pairmask=after,gained=sorted(set(after)-set(before)),
                         lost=sorted(set(before)-set(after))))
    summary=metrics.summarize(rows,'pairmask')
    deltas=[r['delta'] for r in summary['per_scene'].values()]
    means=np.mean(list(itertools.product(deltas,repeat=len(deltas))),axis=1)
    summary['exact_paired_bootstrap_ci95']=np.percentile(means,[2.5,97.5]).tolist()
    prior.bind(HERE/'score.json',dict(lock=file_hash(HERE/'lock.json'),decisions=file_hash(HERE/'decisions.json'),rows=rows,summary=summary))
    print(summary,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('lock','repair','score'))
    opt=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    if opt.stage=='repair':torch.mps.set_per_process_memory_fraction(.46)
    run(opt.stage)
