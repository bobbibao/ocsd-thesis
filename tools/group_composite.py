"""M5 spatial group recombination of completed OCSD renders on a shared sketch."""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from tools import grounded_rank


def profiles(entry):
    views = np.asarray(entry['views'])
    stable = np.all(views[:,:,0] >= .35, axis=0)
    quality = np.sqrt(views[:,:,0] * views[:,:,1]).min(axis=0)
    return stable, quality


def geometry(scene, size):
    """Keep intersecting or immediately adjacent requested boxes together."""
    h,w = size
    labels = np.zeros((h,w), np.uint8)
    masks = []
    points = []
    for obj in scene.objects:
        x0,y0,x1,y1 = obj.box
        x0,y0 = max(0,int(np.floor(x0))),max(0,int(np.floor(y0)))
        x1,y1 = min(w,int(np.ceil(x1))),min(h,int(np.ceil(y1)))
        mask = np.zeros_like(labels)
        mask[y0:y1,x0:x1]=1
        masks.append(mask)
        points.append((y0,x0))
        labels[max(0,y0-4):min(h,y1+4),max(0,x0-4):min(w,x1+4)] = 1
    _,regions = cv2.connectedComponents(labels)
    groups = {}
    for idx,(y,x) in enumerate(points):
        groups.setdefault(int(regions[y,x]),[]).append(idx)
    return list(groups.values()),masks


def routes(groups, baseline, evidence):
    source_stable,source_quality = profiles(evidence[baseline])
    available = {name:profiles(entry) for name,entry in evidence.items() if name!=baseline}
    result = []
    for slots in groups:
        best = None
        for name,(stable,quality) in available.items():
            gained = int((stable[slots] & ~source_stable[slots]).sum())
            improvement = float((quality[slots]-source_quality[slots]).mean())
            if (source_stable[slots] & ~stable[slots]).any():
                continue
            if gained==0 and (improvement < .08 or min(source_quality[slots])>=.60):
                continue
            score = gained,improvement
            if best is None or score>best[0]:
                best = score,name
        if best is not None:
            (gain,delta),name = best
            result.append(dict(slots=slots,donor=name,stable_gain=gain,quality_delta=delta))
    return sorted(result,key=lambda r:(-r['stable_gain'],-r['quality_delta'],r['slots']))[:3]


def mincut_alpha(base,donor,inside,outside):
    """Optimize a closed seam in a 24-pixel band, with all object interiors pinned."""
    h,w = inside.shape
    shape = ((w+3)//4,(h+3)//4)
    def down(a):
        return cv2.resize(a,shape,interpolation=cv2.INTER_AREA)
    anchor = down(inside.astype(np.float32)) > .01
    forbid = down(outside.astype(np.float32)) > .01
    domain = cv2.dilate(anchor.astype(np.uint8),np.ones((13,13),np.uint8)).astype(bool)
    forbid |= ~domain
    forbid &= ~anchor
    delta = np.abs(down(base).astype(np.float32) - down(donor).astype(np.float32)).mean(axis=2)
    ids = np.arange(anchor.size).reshape(anchor.shape)
    a = np.r_[ids[:,:-1].ravel(),ids[:-1,:].ravel()]
    b = np.r_[ids[:,1:].ravel(),ids[1:,:].ravel()]
    weights = 1 + (delta.ravel()[a]+delta.ravel()[b]).astype(np.int64)
    src,sink = ids.size,ids.size+1
    take = ids[anchor]
    stay = ids[forbid]
    rows = np.r_[a,b,np.full(len(take),src),stay]
    cols = np.r_[b,a,take,np.full(len(stay),sink)]
    caps = np.r_[weights,weights,np.full(len(take)+len(stay),2**24)]
    graph = coo_matrix((caps,(rows,cols)),shape=(sink+1,sink+1)).tocsr()
    residual = graph - maximum_flow(graph,src,sink).flow
    residual.eliminate_zeros()
    reach = breadth_first_order(residual,src,return_predecessors=False)
    interior = np.zeros(ids.size,bool)
    interior[reach[reach<ids.size]]=True
    up = cv2.resize(interior.reshape(ids.shape).astype(np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(up,(5,5),1.)
    alpha[inside] = 1.
    alpha[outside] = 0.
    return alpha[:,:,None]


def compose(scene, images, evidence, baseline, detector):
    """Freeze routes on untouched sources, then verify each accepted whole-scene composite."""
    current = images[baseline]
    groups,masks = geometry(scene,current.shape[:2])
    plans = routes(groups,baseline,evidence)
    entry = evidence[baseline]
    steps = []
    for plan in plans:
        slots = plan['slots']
        inside = np.any([masks[i] for i in slots],axis=0)
        others = [m for i,m in enumerate(masks) if i not in slots]
        outside = np.any(others,axis=0) if others else np.zeros_like(inside)
        donor = images[plan['donor']]
        alpha = mincut_alpha(current,donor,inside,outside)
        proposed = np.rint((1-alpha)*current+alpha*donor).astype(np.uint8)
        after = grounded_rank.evidence(detector,scene,proposed)
        old,_ = profiles(entry)
        new,_ = profiles(after)
        accepted = not np.any(old & ~new) and (after['robust_count'],after['quality'])>(entry['robust_count'],entry['quality'])
        steps.append(dict(**plan,accepted=bool(accepted),proposed=after))
        if accepted:
            current,entry = proposed,after
    return current,steps
