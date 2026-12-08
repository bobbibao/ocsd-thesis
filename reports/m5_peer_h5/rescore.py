"""Replay the frozen H5 whole-image OWLv2 evaluation on CPU from the returned Colab packet."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
import torch

from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.provenance import file_hash, atomic_json
from ocsd.vision import OWLv2
from tools import peer_holdout as run


def rescore(packet, weights):
    sha = file_hash(weights/'model.safetensors')
    expected_weights = run.read(run.ROOT/'reports/m5_peer_dev/lock.json')['checkpoints']['owl']
    if sha != expected_weights:
        raise ValueError('Unexpected checkpoint')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    detector = OWLv2('cpu', str(weights))
    paths = run.h5_paths()
    with ZipFile(packet) as outer, ZipFile(BytesIO(outer.read('h5_results.zip'))) as data:
        original = pd.read_csv(BytesIO(data.read('h5/per_image.csv')), float_precision='round_trip')
        run.validate_scores(original, {p.name:run.read(p/'scene.json')['n_obj'] for p in paths})
        expected = original.set_index(['sid','seed','method'])
        decisions = {r['sid']:r for r in json.loads(data.read('h5/decisions.json'))}
        scores, discrepancies = [], []
        max_error = {m:0. for m in run.study.METRICS}
        for path in paths:
            scene = load_scene(str(path))
            sid = scene.sid
            for seed in run.study.SEEDS:
                for arm in run.ARMS:
                    image_path = run.image_path(Path('h5'),sid,seed,arm)
                    raw = data.read(image_path.as_posix())
                    if sha256(raw).hexdigest() != decisions[sid]['images'][str(seed)][arm]:
                        raise ValueError('Scored PNG differs from the locked decision')
                    with Image.open(BytesIO(raw)) as image:
                        if image.format != 'PNG' or image.size != (512,512) or image.mode != 'RGB':
                            raise ValueError('Expected a full RGB frame')
                        dets = detector(np.array(image), [o.cls for o in scene.objects], thr=.3)
                    scored = consistency(scene, dets, .10)
                    slots = [i for i,(j,_) in enumerate(scored['matched']) if j >= 0]
                    row = expected.loc[(sid,seed,arm)]
                    if slots != json.loads(row.matched_slots):
                        discrepancies.append(dict(sid=sid,seed=seed,arm=arm,reported=json.loads(row.matched_slots),cpu=slots))
                    for m in max_error:
                        max_error[m] = max(max_error[m], abs(float(row[m])-scored[m]))
                    scores.append(dict(sid=sid,seed=seed,method=arm,matched_slots=json.dumps(slots),
                                       n_preserved=len(slots),n_obj=scene.n,**{m:scored[m] for m in max_error}))
                print(sid,seed,flush=True)
    frame = pd.DataFrame(scores)
    return dict(checkpoint_sha256=sha,packet_sha256=file_hash(packet),
                device='cpu',torch=str(torch.__version__),method='Fresh full-frame OWLv2 CPU inference for every PNG, including identical pairs.',
                matched_slot_discrepancies=discrepancies,max_abs_metric_differences=max_error,
                recomputed=run.summarize(frame,paths),per_image=scores)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('packet',type=Path)
    p.add_argument('weights',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    atomic_json(args.output,rescore(args.packet,args.weights))
