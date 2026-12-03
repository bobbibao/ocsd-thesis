"""Development screen for one additional M5 suspect per H2 image.

Freeze one rule before inspecting coverage. Rank slots internally accepted on the
archived image by the product of same-class GDINO confidence and IoU with the
requested box. Use the original highest-risk slot once, keeping the 11 prior
routing decisions separate. This script measures reach alone, never a new OPR.
"""
from playback import ARCHIVE, HERE, case, file_hash, GroundingDINO, consistency, json, torch, cv2, ZipFile, Path
import argparse
import numpy as np

RULE = "one additional originally matched slot per image with lowest GDINO confidence times matched IoU; tie by slot; score external coverage only after freezing the list"

def rank(z, model):
    selected=[]
    for choice in json.loads(z.read("h2/choices.json")):
        scene,log,bg=case(z,choice)
        dets=model(bg,[o.cls for o in scene.objects],thr=log["cfg"]["verify_thr"])
        check=consistency(scene,dets,.10)
        candidates=[(dets[j]["score"]*iou, i) for i,(j,iou) in enumerate(check["matched"]) if j>=0]
        missing=[i for i,(j,_) in enumerate(check["matched"]) if j<0]
        assert missing==sorted(log["donor_repair"]["final_missing_ids"])
        score,i=min(candidates)
        selected.append(dict(sid=scene.sid,seed=choice["seed"],slot=i,cls=scene.objects[i].cls,internal_support=score))
    return selected

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("weights",type=Path);args=p.parse_args()
    assert file_hash(args.archive)==ARCHIVE
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    with ZipFile(args.archive) as z: rows=rank(z,GroundingDINO("mps",str(args.weights)))
    (HERE/"weak_slot_choices.json").write_text(json.dumps(dict(rule=RULE,rows=rows),indent=2)+"\n")
    observed={(r['sid'],r['seed']):r for r in json.loads((HERE/"playback_result.json").read_text())['rows']}
    missed=0; best=[]
    for r in rows:
        image=observed[r["sid"],r["seed"]]; found=set(image["framed"])
        missed+=r["slot"] not in found
        best.append(len(found|{r["slot"]})/image["n"])
    print("Extra chosen slots",len(rows),"still missed",missed,"optimistic single-target upper bound",np.mean(best))
