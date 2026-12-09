"""Independently rescore both full OCSD proposals from both verified stages with pinned CPU OWLv2."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.provenance import atomic_json, file_hash
from ocsd.vision import OWLv2
from tools import confirmation_holdout as run
from reports.m5_peer_h5.verify import require


def rescore(packet, cache, weights):
    key = file_hash(weights/'model.safetensors')
    expected = run.read(run.ROOT/'reports/m5_peer_dev/lock.json')['checkpoints']['owl']
    require(key==expected, 'OWLv2 checkpoint')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model=OWLv2('cpu',str(weights))
    checks={}
    with ZipFile(packet) as outer:
        for stage in ('h6','paper'):
            errors=[]
            all_rows=[]
            largest_error=dict.fromkeys(run.study.METRICS,0.)
            with ZipFile(BytesIO(outer.read(stage+'_results.zip'))) as inner:
                for row in run.read(cache/stage/'index.json')['rows']:
                    sid,seed=row['sid'],row['seed']
                    scene=load_scene(row['scene_path'])
                    expected=json.loads(inner.read(f'{stage}/ranking_budget/{sid}.json'))['slots']
                    reported=json.loads(inner.read(f'{stage}/evaluation/{sid}.json'))['rows']
                    for name,proposal in row['proposals'].items():
                        path=Path(proposal['path'])
                        require(file_hash(path)==proposal['sha256'],str(path))
                        with Image.open(path) as im:
                            dets=model(np.asarray(im),[o.cls for o in scene.objects],thr=.30)
                        obs=consistency(scene,dets,.10)
                        slots=[i for i,(j,_) in enumerate(obs['matched']) if j>=0]
                        if slots!=expected[proposal['budget_key']]:
                            errors.append(dict(sid=sid,seed=proposal['seed'],cpu=slots,colab=expected[proposal['budget_key']]))
                        comp=[m for m,k in [(run.REFERENCE,'peer'),(run.CANDIDATE,row['selected'])] if k==name]
                        for record in reported:
                            if record['seed']==seed and record['method'] in comp:
                                for m in largest_error:
                                    largest_error[m]=max(largest_error[m],abs(obs[m]-record[m]))
                        all_rows.append(dict(sid=sid,seed=proposal['seed'],proposal=name,selected=name==row['selected'],
                                             png_sha256=proposal['sha256'],n=scene.n,slots=slots,**{m:obs[m] for m in largest_error}))
                    print(stage,sid,seed,flush=True)
            checks[stage]=dict(pngs=len(all_rows),discrepancies=errors,max_abs_metric_differences=largest_error,rows=all_rows)
    return dict(packet_sha256=file_hash(packet),owl_sha256=key,device='cpu',torch=str(torch.__version__),stages=checks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('packet',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('weights',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    atomic_json(a.out,rescore(a.packet,a.cache,a.weights))
