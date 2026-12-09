"""After best-of-two scene selection, transfer native-coordinate SAM foreground for uncertain slots."""
import math
import cv2
import numpy as np

from ocsd.matching import consistency
from tools import grounded_rank, peer_instance
from tools.routed_placement import allowed_region


def inspect(detector, scene, rgb):
    detections = []
    def capture(im, classes, thr):
        found = detector(im, classes, thr=thr)
        detections.append(found)
        return found
    evidence = grounded_rank.evidence(capture, scene, rgb)
    full, mirror = detections
    w = rgb.shape[1]
    mirror = [dict(d,box=(w-d['box'][2],d['box'][1],w-d['box'][0],d['box'][3])) for d in mirror]
    states = [(dets, consistency(scene,dets,.10)) for dets in (full,mirror)]
    return evidence,states


def quality(slot_views):
    return [math.sqrt(conf*iou) for conf,iou in slot_views]


def plans(base, other):
    candidates=[]
    for slot,(own,donor) in enumerate(zip(zip(*base['views']),zip(*other['views']))):
        score = min(row[0] for row in own)
        iou = min(row[1] for row in own)
        advantage = min(quality(donor)) - min(quality(own))
        if (min(row[0] for row in donor) >= .35 and min(row[1] for row in donor) >= .30
                and (score < .50 or iou < .30) and advantage > 0):
            candidates.append(dict(slot=slot, missing=score < .35, advantage=advantage))
    return sorted(candidates,key=lambda p:(not p['missing'],-p['advantage'],p['slot']))[:2]


def native_foreground(scene, slot, current, donor, mask, current_states, donor_states):
    h,w=mask.shape
    x0,y0,x1,y1=scene.objects[slot].box
    support=np.zeros_like(mask)
    support[max(0,math.floor(y0)):min(h,math.ceil(y1)),max(0,math.floor(x0)):min(w,math.ceil(x1))]=True
    for detections, matches in [*current_states,*donor_states]:
        keep = dict(matches)
        keep['matched']=[(j,iou) if j>=0 and detections[j]['score']>=.35 else (-1,0.) for j,iou in matches['matched']]
        support &= allowed_region(scene,slot,(detections,keep))
    alpha=cv2.GaussianBlur((mask & support).astype(np.float32),(3,3),.6)
    alpha[~(support & mask)]=0.
    a=alpha[:,:,None]
    return np.rint(current*(1.-a)+donor*a).clip(0,255).astype(np.uint8)


def accept(before, after, slot):
    prev=np.asarray(before['views'])
    new=np.asarray(after['views'])
    prev_match=prev[:,:,0]>=.35
    new_match=new[:,:,0]>=.35
    protected=prev_match.copy()
    protected[:,slot]=False
    if np.any(protected & ~new_match) or not np.all(new_match[:,slot]):
        return False
    if not np.all(prev_match[:,slot]):
        return True
    oldq=prev[:,slot,0] * prev[:,slot,1]
    newq=new[:,slot,0] * new[:,slot,1]
    return bool(np.all(newq>oldq))


def run_pair(vis,scene,originals):
    """Return one complete image and the trace. First mapping entry is the primary on exact ties."""
    keys=list(originals)
    if len(keys)!=2 or originals[keys[0]].shape!=originals[keys[1]].shape:
        raise ValueError('Expected two aligned whole-scene images')
    infos={k:inspect(vis.gdino,scene,img) for k,img in originals.items()}
    evidence={k:info[0] for k,info in infos.items()}
    winner=grounded_rank.choose(evidence)
    secondary=next(k for k in keys if k!=winner)
    current,donor=originals[winner],originals[secondary]
    state,states=infos[winner]
    other,other_states=infos[secondary]
    steps=[]
    selected=plans(state,other)
    for plan in selected:
        slot=plan['slot']
        dets,matches=other_states[0]
        box=dets[matches['matched'][slot][0]]['box']
        mask=peer_instance.segment(vis.sam,donor,box)
        step=dict(**plan,mask_pixels=int(mask.sum()),donor_box=list(box),accepted=False)
        steps.append(step)
        if step['mask_pixels']<50:continue
        candidate=native_foreground(scene,slot,current,donor,mask,states,other_states)
        step['changed_pixels']=int(np.any(candidate!=current,axis=2).sum())
        if step['changed_pixels']==0:continue
        proposed,proposed_states=inspect(vis.gdino,scene,candidate)
        step['proposed']=proposed
        step['accepted']=accept(state,proposed,slot)
        if step['accepted']:
            current,state,states=candidate,proposed,proposed_states
    return current,dict(selected=winner,secondary=secondary,initial=evidence,plans=selected,steps=steps)
