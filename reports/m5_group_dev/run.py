"""H2 development on six best-of-two outputs with all decisions sealed before OWLv2."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch

from ocsd import m4_study
from ocsd.data import load_scene
from ocsd.provenance import file_hash
from reports.m5_peer_dev import run as ref
from reports.m5_routing_dev.repair import infer, matches, write_image
from reports.m5_studio_dev.run import PATHS
from tools import group_composite

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RANK = ROOT/'reports/m5_rank_dev'
PEER = ROOT/'reports/m5_peer_dev'
SOURCE = Path.home()/'Downloads/ocsd_m5_h2_results.zip'


def sources():
    records = ref.read(RANK/'decisions.json')
    lock = ref.read(RANK/'lock.json')
    with ZipFile(SOURCE) as z:
        for sid,k in sorted(records['pairs'].items()):
            if not sid.startswith('h2_'):
                continue
            inputs,evidence = {},{}
            for seed in (0,1):
                fn = f'{sid}_s{seed}.png'
                images = dict(peer=ref.image(PEER/'finals'/fn),four=ref.image(ROOT/'reports/m5_routing_dev/redraw/four/finals'/fn))
                for arm in ('primary','alternate'):
                    data = z.read(f'h2/outputs/quickdraw/ocsd_{arm}_donor/{fn}')
                    with Image.open(BytesIO(data)) as im:
                        images[arm] = np.array(im.convert('RGB'))
                tag = f'{sid}/{seed}'
                for name,image in images.items():
                    if sha256(image.tobytes()).hexdigest()!=lock['inputs'][tag][name]:
                        raise ValueError('Input does not match registered H2 source')
                    key = f'{seed}/{name}'
                    inputs[key] = image
                    evidence[key] = records['rows'][tag]['evidence'][name]
            yield load_scene(str(ROOT/'assets/heldout_v2/quickdraw'/sid)),f'{k}/peer',inputs,evidence


def main(stage):
    protocol = dict(algorithm=file_hash(group_composite.__file__),driver=file_hash(__file__),
        rank_lock=file_hash(RANK/'lock.json'),rank_decisions=file_hash(RANK/'decisions.json'),
        method='Baseline B on six H2 layouts, one best-of-two per layout. All eight already available stages for the two renders contribute observed two-view GDINO slot quality. Group adjacent requested boxes with 4px padding. For eligible spatial groups rank donors (new stable slots, group mean quality improvement); preserve all previously stable slots and require a .08 mean advantage and prior weak evidence <.60 unless a slot gains stability. Top three groups. Optimize closed 4px-grid graph cuts on both images with pinned box cores and a 24px outer band. Re-evaluate complete proposed frame with original + reflected GDINO and accept only if previous stable IDs all retained and the (stability count, mean quality) increases. No OWL during image selection. Hash decisions before OWLv2; compare six scene-balanced paired OPRs, raw gains and losses.',
        citation='https://doi.org/10.1145/882262.882264',restart='H2 development only; always publish the outcome. No H5, H6 or original benchmark images or scores.',
        endpoint='Strict positive delta from the six genuine best-of-two reference selections and candidate scene mean above .80.')
    ref.bind(HERE/'lock.json',protocol)
    if stage=='lock':return
    if stage=='render':
        m=ref.model(PATHS,'gdino','cpu')
        rows=[]
        for scene,name,images,evidence in sources():
            result,steps=group_composite.compose(scene,images,evidence,name,m)
            final=f'finals/{scene.sid}.png'
            rows.append(dict(sid=scene.sid,baseline=name,final=final,png_sha256=write_image(HERE/final,result),steps=steps))
            print(scene.sid,len(steps),sum(s['accepted'] for s in steps),flush=True)
        ref.bind(HERE/'decisions.json',dict(lock=file_hash(HERE/'lock.json'),rows=rows))
        return
    recs=ref.read(HERE/'decisions.json')
    assert recs['lock']==file_hash(HERE/'lock.json')
    panel={r['sid']:r for r in recs['rows']}
    assert len(panel)==len(recs['rows'])==6
    m=ref.model(PATHS,'owl','cpu')
    rows=[]
    for scene,name,images,_ in sources():
        r=panel[scene.sid]
        assert file_hash(HERE/r['final'])==r['png_sha256'] and name==r['baseline']
        before=matches(infer(m,scene,images[name],.30)[1]); final=ref.image(HERE/r['final'])
        after=before if np.array_equal(final,images[name]) else matches(infer(m,scene,final,.30)[1])
        rows.append(dict(sid=scene.sid,n=scene.n,baseline=before,group=after,gained=sorted(set(after)-set(before)),lost=sorted(set(before)-set(after))))
    old=np.array([len(r['baseline'])/r['n'] for r in rows])
    assert abs(old.mean()-ref.read(RANK/'score.json')['summary']['H2']['sampled_opr'])<1e-12
    new=np.array([len(r['group'])/r['n'] for r in rows])
    delta,lo,hi=m4_study.boot(new-old)
    result=dict(decisions=file_hash(HERE/'decisions.json'),rows=rows,baseline=float(old.mean()),candidate=float(new.mean()),delta=delta,paired_ci95=[lo,hi],gained=sum(len(r['gained']) for r in rows),lost=sum(len(r['lost']) for r in rows))
    ref.bind(HERE/'score.json',result)
    print(result['baseline'],result['candidate'],delta,result['gained'],result['lost'],flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    main(sys.argv[1])
