"""Phrase-conditioned SD1.5 exemplars, with one pinned draw pair per exact user phrase."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from ocsd import method
from ocsd.provenance import atomic_json, digest, file_hash
from tools import peer_instance


POLICY = dict(steps=20, width=512, height=512, guidance=7.5, seed_prefix='ocsd-canonical17-v1',
              prompt='Product catalog photograph of {phrase}. One single complete subject centered in the frame, all parts fully visible, distinctive natural silhouette, clear detail, plain light gray studio background, soft daylight.',
              negative='multiple subjects, cropped, cut off, clutter, partial subject, occlusion, border, watermark, text, illustration, drawing, blurry, distorted',
              sources=[0,1], detector_threshold=.25, minimum_mask_pixels=50,
              gdino='12bdfa3120f3e7ec7b434d90674b3396eccf88eb',
              sam='87aecf0df4ce6b30cd7de76e87673c49644bdf67')
LOCK = digest(POLICY)


def seed_for(phrase, index):
    if not isinstance(phrase,str) or not phrase.strip() or type(index) is not int or index not in POLICY['sources']:
        raise ValueError('Expected an exact nonempty phrase and index 0 or 1')
    return int.from_bytes(sha256(json.dumps([POLICY['seed_prefix'],phrase,index],
                          ensure_ascii=False,separators=(',',':')).encode()).digest()[:4],'big')


def draw(engine,cfg,phrase,index):
    """Render a 512-square object proposal; the rest of OCSD retains its normal sketch pathway."""
    prompt = POLICY['prompt'].format(phrase=phrase)
    engine.lora(False)
    image = method.sample(engine,[prompt],[seed_for(phrase,index)],cfg.replace(guidance=POLICY['guidance']),
                          size=(512,512),steps=POLICY['steps'],neg=POLICY['negative'])[0]
    if image.shape!=(512,512,3) or image.dtype!=np.uint8 or np.std(image)<1:
        raise ValueError('Invalid canonical generation')
    return image


def object_box(gdino,rgb,cls):
    detections = gdino(rgb,[cls],thr=POLICY['detector_threshold'])
    if not detections:
        return None,None
    best = max(detections,key=lambda d:d['score'])
    return list(best['box']),float(best['score'])


def rgba_for_box(sam,rgb,box):
    if box is None:
        return None,0
    mask = peer_instance.segment(sam,rgb,box)
    area = int(mask.sum())
    if area<POLICY['minimum_mask_pixels']:
        return None,area
    return np.dstack([rgb,np.uint8(mask)*255]),area


def segment(gdino,sam,rgb,cls):
    box,score = object_box(gdino,rgb,cls)
    rgba,area = rgba_for_box(sam,rgb,box)
    return rgba,dict(box=box,score=score,mask_pixels=area)


def _write(path,image):
    path.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(suffix='.png',dir=path.parent,delete=False) as f:
        temp = Path(f.name)
    try:
        Image.fromarray(image).save(temp)
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)
    return file_hash(path)


def _entries(cache,requests):
    for cls,phrase in sorted({(r['cls'],r['phrase']) for r in requests}):
        if not isinstance(cls,str) or not cls.strip():
            raise ValueError('Empty class')
        for index in POLICY['sources']:
            seed = seed_for(phrase,index)
            key = digest([LOCK,cls,phrase,index])
            yield Path(cache)/'items'/key,dict(cls=cls,phrase=phrase,index=index,seed=seed,policy=LOCK)


def _read(path):
    return json.loads(path.read_bytes())


def _check(path,expected):
    value = _read(path)
    if any(value.get(k)!=v for k,v in expected.items()):
        raise ValueError(f'Stale provenance in {path}')
    return value


def _rgb(cache,base,meta):
    record = _check(base.with_suffix('.draw.json'),meta)
    path = Path(cache)/record['rgb']
    if file_hash(path)!=record['rgb_sha256']:
        raise ValueError('Canonical image changed')
    with Image.open(path) as im:
        return np.array(im.convert('RGB')),record


def _generate(cache,requests,engine,cfg):
    for base,meta in _entries(cache,requests):
        path = base.with_suffix('.draw.json')
        if not path.exists():
            rgb = draw(engine,cfg,meta['phrase'],meta['index'])
            out = base.with_suffix('.rgb.png')
            atomic_json(path,dict(**meta,rgb=str(out.relative_to(cache)),rgb_sha256=_write(out,rgb)))
        _rgb(cache,base,meta)
        print('draw',meta['phrase'],meta['index'],flush=True)


def _locate(cache,requests,gdino):
    for base,meta in _entries(cache,requests):
        rgb,source = _rgb(cache,base,meta)
        path = base.with_suffix('.detect.json')
        if not path.exists():
            box,score = object_box(gdino,rgb,meta['cls'])
            atomic_json(path,dict(**source,box=box,score=score))
        _check(path,source)


def _segment(cache,requests,sam):
    rows = []
    for base,meta in _entries(cache,requests):
        rgb,source = _rgb(cache,base,meta)
        detected = _check(base.with_suffix('.detect.json'),source)
        path = base.with_suffix('.json')
        if not path.exists():
            rgba,area = rgba_for_box(sam,rgb,detected['box'])
            dest = base.with_suffix('.rgba.png')
            atomic_json(path,dict(**detected,mask_pixels=area,
                file=str(dest.relative_to(cache)) if rgba is not None else None,
                sha256=_write(dest,rgba) if rgba is not None else None))
        rows.append(_checked_entry(cache,path,detected))
        print('segment',meta['phrase'],meta['index'],rows[-1]['mask_pixels'],flush=True)
    return rows


def _checked_entry(cache,path,expected):
    item = _check(path,expected)
    if item['file'] is not None and file_hash(Path(cache)/item['file'])!=item['sha256']:
        raise ValueError(f'Changed canonical cutout: {item["file"]}')
    return item


def read_entries(cache,cls,phrase):
    rows = [_checked_entry(cache,base.with_suffix('.json'),meta) for base,meta in
            _entries(cache,[dict(cls=cls,phrase=phrase)])]
    return [r for r in rows if r['file'] is not None]


def build(cache,requests,engine,cfg,gdino,sam):
    """Build requested phrases with already pinned production models, returning all accept/reject receipts."""
    cache = Path(cache)
    requests = list(requests)
    _generate(cache,requests,engine,cfg)
    _locate(cache,requests,gdino)
    return _segment(cache,requests,sam)


def main():
    import gc
    import cv2
    import torch
    from ocsd import dense_study as ds
    from reports.m2_framing_preflight import pilot
    from reports.m5_peer_dev import run as h2
    from reports.m5_studio_dev.run import PATHS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('generate','segment'))
    parser.add_argument('--requests',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--weights',type=Path,default=Path.home()/'.cache/ocsd/pinned_sd15')
    args = parser.parse_args()
    req = _read(args.requests)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.mps.set_per_process_memory_fraction(.46)
    spec = dict(policy=POLICY,code=file_hash(__file__),sam_sha256=h2.WEIGHTS['sam'],gdino_sha256=h2.WEIGHTS['gdino'],
                sd_protocol=file_hash(ds.ROOT/'reports/m2_h2_replay/generation_protocol.json'))
    h2.bind(args.cache/'protocol.json',spec)
    if args.stage=='generate':
        for filename,expected in _read(ds.ROOT/'reports/m2_h2_replay/generation_protocol.json')['files'].items():
            if file_hash(args.weights/filename)!=expected:
                raise ValueError(f'Unregistered SD1.5 weights: {filename}')
        engine = pilot.load_engine(args.weights)
        cfg = ds.configurations(ds.references()[0],fixed=True)[ds.ALTERNATE]
        _generate(args.cache,req,engine,cfg)
    else:
        gdino = h2.model(PATHS,'gdino','cpu')
        _locate(args.cache,req,gdino)
        del gdino
        gc.collect()
        sam = h2.model(PATHS,'sam','mps')
        rows = _segment(args.cache,req,sam)
        atomic_json(args.cache/('library_'+file_hash(args.requests)[:12]+'.json'),
                    dict(protocol=file_hash(args.cache/'protocol.json'),requests_sha256=file_hash(args.requests),rows=rows))


if __name__=='__main__':
    main()
