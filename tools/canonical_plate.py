"""Joint clean-background and qualified foreground proposals within M5 for the fixed uncertain slots."""
import cv2
import numpy as np
from tools import canonical_repair as canonical, grounded_rank, routed_generation as core
from tools.routed_placement import fit_donor


def box_mask(obj, shape):
    h,w=shape
    x0,y0,x1,y1=obj.box
    x0,y0=max(0,int(np.floor(x0))),max(0,int(np.floor(y0)))
    x1,y1=min(w,int(np.ceil(x1))),min(h,int(np.ceil(y1)))
    mask=np.zeros(shape,np.uint8)
    mask[y0:y1,x0:x1]=1
    return mask.astype(bool)


def clean_background(source, scene, slots):
    """Remove existing appearance inside edited requests, preserving every other requested box."""
    region=np.zeros(source.shape[:2],bool)
    protect=np.zeros_like(region)
    for i,obj in enumerate(scene.objects):
        box=box_mask(obj,region.shape)
        if i in slots:
            region|=box
        else:
            protect|=box
    region&=~protect
    if not region.any():return source.copy(),region
    # Telea uses surrounding scene texture; every proposal starts from the same unmodified image.
    clean=cv2.inpaint(source,region.astype(np.uint8),5,cv2.INPAINT_TELEA)
    clean[~region]=source[~region]
    return clean,region


def choose_exemplar(margins, scene, source, slot, library):
    """Class and phrase are fixed. Select pose by sketch silhouette, exemplar by local image evidence."""
    obj=scene.objects[slot]
    plate,region=clean_background(source,scene,{slot})
    best=None
    for info,rgba in library(obj):
        mask=rgba[:,:,3]>127
        geometry,flip=max([(canonical.geometry(data,obj.box,obj.mask),flip)
                           for flip,data in ((False,mask),(True,mask[:,::-1]))],key=lambda r:r[0])
        im=rgba[:,::-1] if flip else rgba
        single,trace=fit_donor(plate,im[:,:,:3],im[:,:,3]>127,obj.box,region)
        if not trace['changed_pixels']:continue
        margin=margins.score(single,obj)
        value=margin+.05*geometry
        if best is None or value>best[0]:
            best=(value,im,dict(slot=slot,phrase=obj.phrase,index=info['index'],sha256=info['sha256'],
                                flip=flip,silhouette_iou=geometry,margin=margin))
    return best


def objective(evidence, clip):
    robust,q=canonical.strengths(evidence)
    # First maximize the number of independently grounded AND locally distinctive slots.
    # A weak tail can dominate errors in dense scenes; use the lowest quarter as the tiebreak.
    combined=q+.25*np.asarray(clip)
    size=max(1,int(np.ceil(len(q)/4)))
    return int(np.count_nonzero(robust & (np.asarray(clip)>0))),int(robust.sum()),float(np.sort(combined)[:size].mean())


def render(vis,scene,source,plan,library):
    margins=core._Margins(vis.clip,scene)
    base_dino=plan['detection']
    initial=objective(base_dino,plan['clip'])
    stable,_=canonical.strengths(base_dino)
    candidates=[]
    for slot in plan['slots']:
        best=choose_exemplar(margins,scene,source,slot,library)
        if best is not None:
            candidates.append((slot,best[1],best[2]))
    kept=source
    best=initial
    chosen=0
    trials=[]
    for n in range(1,len(candidates)+1):
        # Jointly inpaint the union; preserve non-edited boxes under all circumstances.
        slots={slot for slot,_,_ in candidates[:n]}
        canvas,region=clean_background(source,scene,slots)
        # Draw back-to-front by the lower edge of the requested bounding box.
        for slot,im,_ in sorted(candidates[:n],key=lambda c:(scene.objects[c[0]].box[3],c[0])):
            obj=scene.objects[slot]
            canvas,_=fit_donor(canvas,im[:,:,:3],im[:,:,3]>127,obj.box,region)
        evidence=grounded_rank.evidence(vis.gdino,scene,canvas)
        current,_=canonical.strengths(evidence)
        scores=[margins.score(canvas,obj) for obj in scene.objects]
        key=objective(evidence,scores)
        retains=bool(current[stable].all())
        protects=bool(np.all(np.asarray(scores)[list(slots)]>=np.asarray(plan['clip'])[list(slots)]))
        trials.append(dict(prefix=n,slots=sorted(slots),objective=list(key),retains=retains,
                           nondecreasing_edited_margins=protects,local_margins=scores,evidence=evidence))
        if retains and protects and key>best:
            best=key;chosen=n;kept=canvas
    return kept,dict(baseline_objective=list(initial),chosen_prefix=chosen,final_objective=list(best),
                     proposals=[meta for _,_,meta in candidates],trials=trials)
