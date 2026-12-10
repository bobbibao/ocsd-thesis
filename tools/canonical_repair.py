"""Validate qualified, object-centric foreground alternatives inside the existing M5."""
import math
import cv2
import numpy as np

from tools import grounded_rank, routed_generation as core
from tools.routed_placement import fit_donor


def strengths(evidence):
    views=np.asarray(evidence['views'],dtype=float)
    return (views[:,:,0]>=.35).all(axis=0), np.sqrt(views[:,:,0]*views[:,:,1]).min(axis=0)


def route(vis,scene,source):
    detection=grounded_rank.evidence(vis.gdino,scene,source)
    robust,quality=strengths(detection)
    margins=core._Margins(vis.clip,scene)
    scores=[margins.score(source,o) for o in scene.objects]
    # Inspect unconfirmed instances first, then ambiguous or poorly localized ones.
    order=sorted(range(scene.n),key=lambda i:(bool(robust[i]),scores[i]+.25*float(quality[i]),i))
    return dict(slots=order[:4],detection=detection,clip=scores)


def allowed(scene,slot):
    obj=scene.objects[slot]
    area=np.ones_like(obj.mask,dtype=bool)
    for j,other in enumerate(scene.objects):
        if j != slot:
            area &= ~other.mask.astype(bool)
    return area


def geometry(candidate_mask,box,target):
    """Compare the candidate's predicted silhouette to the input after box placement."""
    h,w=target.shape
    x0,y0,x1,y1=map(int,box)
    contour=np.zeros((h,w),dtype=np.uint8)
    ys,xs=np.nonzero(candidate_mask)
    if not len(xs) or x1<=x0 or y1<=y0:
        return 0.
    silhouette=candidate_mask[ys.min():ys.max()+1,xs.min():xs.max()+1].astype(np.uint8)
    s=min((x1-x0)/silhouette.shape[1],(y1-y0)/silhouette.shape[0])
    width=max(1,min(x1-x0,round(s*silhouette.shape[1])));height=max(1,min(y1-y0,round(s*silhouette.shape[0])))
    x=x0+(x1-x0-width)//2;y=y0+(y1-y0-height)//2
    contour[y:y+height,x:x+width]=cv2.resize(silhouette,(width,height),interpolation=cv2.INTER_NEAREST)
    return float(np.logical_and(contour,target).sum()/max(1,np.logical_or(contour,target).sum()))


def render(vis,scene,source,plan,library):
    current=source
    evidence=plan['detection']
    margins=core._Margins(vis.clip,scene)
    steps=[]
    for slot in plan['slots']:
        obj=scene.objects[slot]
        before,quality=strengths(evidence)
        base=margins.score(current,obj)
        # Guarantee a valid in-bounds box. No rescaling of the full frame.
        h,w=current.shape[:2]
        x0,y0,x1,y1=obj.box
        box=(max(0,math.floor(x0)),max(0,math.floor(y0)),min(w,math.ceil(x1)),min(h,math.ceil(y1)))
        opts=[]
        area=allowed(scene,slot)
        step=dict(slot=slot,phrase=obj.phrase,accepted=False,margin=base,options=[])
        for info,rgba in library(obj):
            mask=rgba[:,:,3]>127
            poses=[(geometry(m,box,obj.mask),flip) for flip,m in [(False,mask),(True,mask[:,::-1])]]
            shape,flip=max(poses,key=lambda pair:pair[0])
            im=rgba[:,::-1] if flip else rgba
            trial,details=fit_donor(current,im[:,:,:3],im[:,:,3]>127,box,area)
            val=margins.score(trial,obj)
            record=dict(index=info['index'],sha256=info['sha256'],flip=flip,shape=shape,
                        margin=val,changed=details['changed_pixels'])
            step['options'].append(record)
            if details['changed_pixels'] and val>base:
                opts.append((val+.05*shape,trial,record))
        steps.append(step)
        if not opts:
            continue
        _,trial,chosen=max(opts,key=lambda option:option[0])
        after_evidence=grounded_rank.evidence(vis.gdino,scene,trial)
        after,updated=strengths(after_evidence)
        keep=bool(after[before].all())
        gain=chosen['margin']-base
        # With ambiguous class evidence require two independent signals to improve.
        # For geometrically stable targets require a larger CLIP improvement.
        accepted=keep and (not before[slot] and after[slot] or
                           updated[slot]>=quality[slot] and gain>(.025 if before[slot] else .01))
        step.update(chosen=chosen['index'],before_quality=float(quality[slot]),
                    after_quality=float(updated[slot]),retained=keep,after_robust=bool(after[slot]),accepted=bool(accepted))
        if accepted:
            current,evidence=trial,after_evidence
    return current,steps
