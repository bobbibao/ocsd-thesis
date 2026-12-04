"""Evaluate already locked router choices against external full-frame detections."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import hashlib

HERE = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(choice_file, score_file):
    choices = json.loads(choice_file.read_text())
    scores = json.loads(score_file.read_text())
    index = {(r["sid"], r["seed"]):r for r in scores["rows"]}
    matched_selected = missed_selected = eligible_misses = misses = 0
    raw, attainable, rate = 0, defaultdict(list), defaultdict(list)
    details = []
    for case in choices["cases"]:
        key = case["sid"], case["seed"]
        evaluated = index[key]
        found = set(evaluated["framed"])
        selected = set(case["selected"])
        n = evaluated["n"]
        assert len(case["scores"]) == n and selected <= set(case["eligible"])
        raw += len(found)
        missed_selected += len(selected-found)
        matched_selected += len(selected&found)
        eligible_misses += len(set(case["eligible"])-found)
        misses += n - len(found)
        rate[key[0]].append(len(found)/n)
        attainable[key[0]].append(len(found|selected)/n)
        details.append(dict(sid=key[0],seed=key[1],selected=sorted(selected),
                            already_matched=sorted(selected&found),missed_selected=sorted(selected-found)))
    return dict(selection_sha256=sha(choice_file), external_sha256=sha(score_file),
                images=len(details), raw_before=raw, remaining_misses=misses,
                remaining_eligible_misses=eligible_misses,
                newly_targeted_misses=missed_selected, previously_matched_at_risk=matched_selected,
                precision=missed_selected/(missed_selected+matched_selected),
                eligible_recall=missed_selected/eligible_misses,
                remaining_recall=missed_selected/misses, starting_opr=mean(map(mean,rate.values())),
                perfect_repair_without_losses_if_only_selected_slots_change=mean(map(mean,attainable.values())),
                details=details)

if __name__=="__main__":
    CHOICES=HERE/"choices.json"
    SCORES=HERE.parent/"m2_h2_replay/independent_verification.json"
    result=evaluate(CHOICES, SCORES)
    with (HERE/"coverage.json").open("w") as out:json.dump(result,out,indent=2);out.write("\n")
    print({k:v for k,v in result.items() if k != 'details'})
