"""Rank full OCSD proposals by the stability of their requested object boxes under reflection."""
import numpy as np
from ocsd.matching import consistency


def evidence(detector,scene,pixels):
    """Mirrored boxes are returned to original input coordinates before assignment."""
    classes = [obj.cls for obj in scene.objects]
    width = pixels.shape[1]
    per_view = []
    for flip in (False,True):
        view = np.ascontiguousarray(pixels[:,::-1]) if flip else pixels
        dets = detector(view,classes,thr=.20)
        if flip:
            dets = [dict(d,box=[width-d['box'][2],d['box'][1],width-d['box'][0],d['box'][3]]) for d in dets]
        matches = consistency(scene,dets,.10)['matched']
        per_view.append([(float(dets[j]['score']),float(iou)) if j>=0 else (0.,0.) for j,iou in matches])
    values = np.array(per_view)
    # Every requested instance contributes once, including unmatched requests.
    robust = (values[:,:,0]>=.35).all(axis=0)
    quality = np.sqrt(values[:,:,0]*values[:,:,1]).min(axis=0)
    return dict(robust_count=int(robust.sum()),quality=float(quality.mean()),views=per_view)


def choose(entries):
    # Stable on ties: the caller provides the deployed or primary image first.
    return max(entries,key=lambda k:(entries[k]['robust_count'],entries[k]['quality']))
