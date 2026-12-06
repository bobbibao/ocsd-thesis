"""Validate the full Colab 14 H4 archive against the compact packet before pixel-based replay."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from ocsd import dense_study as study
from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.provenance import atomic_json, digest, file_hash
from tools import routed_holdout
from tools.verify_m2_replay import WEIGHTS


def verify(full, compact, detector=None):
    paths = study.pilot_scenes(4)
    scenes = {p.name: load_scene(str(p)) for p in paths}
    seeds = {str(s) for s in study.SEEDS}
    expected_ids = {(sid, s) for sid in scenes for s in study.SEEDS}
    with ZipFile(compact) as brief, ZipFile(full) as archive, TemporaryDirectory() as tmp:
        for key in ('h4/report.json','h4/per_image.csv'):
            if archive.read(key) != brief.read(key):
                raise ValueError('Not the same H4 execution as the supplied compact report')
        report = json.loads(brief.read('h4/report.json'))
        sensitive = {'protocol_sha256':'protocol.json', 'choices_sha256':'h4/choices.json',
                     'decisions_sha256':'h4/decisions.json', 'scores_sha256':'h4/per_image.csv'}
        evidence = {name:archive.read(name) for name in sensitive.values()}
        for key,name in sensitive.items():
            if hashlib.sha256(evidence[name]).hexdigest() != report[key]:
                raise ValueError(f'Archive disagrees with compact result: {name}')
        protocol = json.loads(evidence['protocol.json'])
        registered = json.loads((study.ROOT/'assets/heldout_v4/selection.json').read_bytes())
        if (protocol['policy'] != registered or protocol['h4_manifest'] != routed_holdout.H4_MANIFEST
                or protocol['h4_protocol'] != file_hash(study.ROOT/'assets/heldout_v4/protocol.json')
                or tuple(protocol['seeds']) != study.SEEDS):
            raise ValueError('Archive did not run the frozen H4 procedure')
        panel = pd.read_csv(io.BytesIO(evidence['h4/per_image.csv']),float_precision='round_trip')
        routed_holdout.validate_scores(panel,{s:sc.n for s,sc in scenes.items()})
        for k,v in routed_holdout.summarize(panel,registered).items():
            if digest(v) != digest(report[k]):
                raise ValueError(f'H4 aggregate mismatch: {k}')
        choices = json.loads(evidence['h4/choices.json'])
        if len(choices)!=len(expected_ids) or {(c['sid'], c['seed']) for c in choices}!=expected_ids:
            raise ValueError('Incomplete image selection panel')
        expected = set(evidence) | {'h4/report.json'}
        image_files = {f'h4/finals/{arm}/{sid}_s{s}.png' for arm in routed_holdout.LABELS.values()
                       for sid,s in expected_ids}
        expected |= image_files | {f'h4/decisions/{sid}.json' for sid in scenes}
        if len(archive.namelist())!=len(expected) or set(archive.namelist())!=expected:
            raise ValueError('Unexpected or missing archive members')
        root = Path(tmp)
        for name in expected:
            dest = root/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(archive.read(name))
        receipts = []
        by_image = panel.set_index(['sid','seed','method'])
        seen, scored = {}, []
        for sid,scene in scenes.items():
            cid = digest([c for c in choices if c['sid']==sid])
            rec = routed_holdout.checked_files(root/'h4',root/'h4/decisions'/(sid+'.json'),cid,seeds)
            receipts.append(rec)
            for s in study.SEEDS:
                for arm,sha in rec['images'][str(s)].items():
                    path = root/'h4/finals'/arm/f'{sid}_s{s}.png'
                    with Image.open(path) as im:
                        if im.format != 'PNG' or im.mode != 'RGB' or im.size != (512,512):
                            raise ValueError(f'Invalid full frame for {sid}/{s}/{arm}')
                        if detector is None:
                            im.verify()
                        elif (sid,sha) not in seen:
                            dets = detector(np.array(im), [o.cls for o in scene.objects], thr=.30)
                            check = consistency(scene,dets,.10)
                            seen[sid,sha] = [i for i,(j,_) in enumerate(check['matched']) if j>=0]
                    if detector is not None:
                        recorded = json.loads(by_image.loc[(sid,s,arm),'matched_slots'])
                        found = seen[sid,sha]
                        scored.append(dict(sid=sid,seed=s,method=arm,recorded=recorded,
                                           rescored=found,agree=recorded==found))
        if digest(receipts) != digest(json.loads(evidence['h4/decisions.json'])):
            raise ValueError('Scene receipts differ from the pre-evaluation decision lock')
    return dict(stage='h4',archive_sha256=file_hash(full),compact_sha256=file_hash(compact),
                image_count=len(image_files),published_opr=report['opr'],passed=report['passed'],
                freshly_scored=detector is not None,per_image_check=scored,
                disagreements=sum(not r['agree'] for r in scored) if detector is not None else None)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--compact',type=Path,default=study.ROOT/'reports/m5_routing_h4/ocsd_routed_scores.zip')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--owl',type=Path,help='Optional local pinned OWLv2 checkpoint for independent scoring')
    parser.add_argument('--device',choices=('mps','cuda','cpu'),default='cpu')
    args=parser.parse_args()
    model=None
    if args.owl:
        import torch
        from ocsd.vision import OWLv2
        if file_hash(args.owl/'model.safetensors')!=WEIGHTS['owlv2']:
            raise ValueError('Unexpected OWLv2 checkpoint')
        torch.set_num_threads(1)
        model=OWLv2(args.device,str(args.owl))
    atomic_json(args.output,verify(args.archive,args.compact,model))
