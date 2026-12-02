"""Replay M5's internal donor selection on the completed six-scene H3 diagnostic ZIP."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, quantiles
from zipfile import ZipFile

PRIMARY = "ocsd_primary_donor"
ALTERNATE = "ocsd_alternate_donor"
REFERENCE = "ocsd_final"
DONORS = (PRIMARY, ALTERNATE)
ARMS = (REFERENCE, *DONORS)
H3_CONTRACT = "a4b64a6a4314d1d46d1e2fc9b274f2504bd176903158ee4a2135315264d40817"
H3_SCENES = tuple(f"h3_qd_8p_{level}_{i:03}" for level in ("complex", "medium", "simple") for i in range(2))
METRICS = ("opr", "miou", "ra", "count_acc")


def _last_accepted_score(attempts):
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("Missing M5 verification history")
    for index, attempt in enumerate(attempts):
        if not isinstance(attempt, dict):
            raise ValueError("Invalid M5 verification entry")
        score = attempt.get("score")
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError("Invalid M5 verification score")
        if index == 0:
            if attempt.get("kind") != "full" or "accepted" in attempt:
                raise ValueError("Expected an initial full-scene verification")
            current = score
            continue
        if attempt.get("kind") != "repair" or type(attempt.get("accepted")) is not bool:
            raise ValueError("Expected a repair and its acceptance decision")
        if attempt["accepted"]:
            if score <= current:
                raise ValueError("Accepted M5 score did not increase")
            current = score
    return current


def select_donor(primary_log, alternate_log):
    """Return the selected arm name and both final internal scores; exact ties favor primary."""
    settings = []
    scores = {}
    identities = []
    for log, arm, mode in zip((primary_log, alternate_log), DONORS, ("primary", "alternate")):
        if not isinstance(log, dict) or log.get("method") != arm or not isinstance(log.get("cfg"), dict):
            raise ValueError(f"Expected the {arm} generation record")
        cfg = log["cfg"].copy()
        if cfg.pop("m5_repair_donor", None) != mode:
            raise ValueError(f"Wrong M5 donor in {arm}")
        sid, seed, n = (log.get(key) for key in ("sid", "seed", "n_obj"))
        if not isinstance(sid, str) or not sid or type(seed) is not int or type(n) is not int or n < 8:
            raise ValueError(f"Invalid scene identity in {arm}")
        settings.append(cfg)
        identities.append((sid, seed, n))
        scores[arm] = _last_accepted_score(log.get("verify"))
    if settings[0] != settings[1] or identities[0] != identities[1]:
        raise ValueError("The two donor renders must use the same scene, seed and settings")
    winner = ALTERNATE if scores[ALTERNATE] > scores[PRIMARY] else PRIMARY
    return winner, scores


def _h3_interval(per_scene):
    """Percentile interval over all 6**6 scene bootstrap samples, preserving seed pairs."""
    bootstrap = [sum(sample) / 6 for sample in itertools.product(per_scene, repeat=6)]
    percentiles = quantiles(bootstrap, n=40, method="inclusive")
    return [percentiles[0], percentiles[-1]]


def replay(archive_path):
    """Lock all 12 choices from generation records before reading any OWLv2 score."""
    keys = list(itertools.product(H3_SCENES, (0, 1)))
    choices, panels = {}, {}
    with ZipFile(archive_path) as archive:
        if len(set(archive.namelist())) != len(archive.namelist()):
            raise ValueError("Duplicate file name in the H3 diagnostic ZIP")
        protocol = json.loads(archive.read("protocol.json"))
        selection = json.loads(archive.read("selection.json"))
        if (protocol["contract"] != H3_CONTRACT or selection["contract"] != H3_CONTRACT
                or protocol["development"] != list(H3_SCENES) or protocol["seeds"] != [0, 1]
                or set(protocol["arms"]) != set(ARMS) or protocol["candidate"] != ALTERNATE
                or selection["chosen"] != ALTERNATE or selection["config"] != protocol["arms"][ALTERNATE]
                or (protocol["evaluator"], protocol["det_thr"], protocol["iou_thr"]) != ("owlv2", .3, .1)):
            raise ValueError("This archive does not match the H3 donor protocol")
        for sid, seed in keys:
            logs = []
            for arm in DONORS:
                stem = f"dev/outputs/quickdraw/{arm}/{sid}_s{seed}"
                log = json.loads(archive.read(stem + ".json"))
                if (log["sid"], log["seed"], log["cfg"]) != (sid, seed, protocol["arms"][arm]):
                    raise ValueError(f"Log does not match its registered scene and settings: {stem}")
                if not re.fullmatch("[0-9a-f]{64}", str(log.get("sha256", ""))):
                    raise ValueError(f"Missing or invalid output image checksum: {stem}")
                if stem + ".png" in archive.namelist():
                    actual = hashlib.sha256(archive.read(stem + ".png")).hexdigest()
                    if actual != log["sha256"]:
                        raise ValueError(f"Image checksum differs from its generation log: {stem}")
                logs.append(log)
            arm, scores = select_donor(*logs)
            choices[sid, seed] = dict(sid=sid, seed=seed, n_obj=logs[0]["n_obj"], selected=arm,
                                       internal_scores=scores, image_sha256=logs[DONORS.index(arm)]["sha256"])

        for arm in ARMS:
            path = f"dev/scores/quickdraw/per_image_{arm}.csv"
            rows = list(csv.DictReader(io.StringIO(archive.read(path).decode())))
            panel = {(r["sid"], int(r["seed"])): r for r in rows}
            if len(rows) != len(keys) or set(panel) != set(keys):
                raise ValueError(f"Incomplete or duplicate H3 pairs: {arm}")
            for key, row in panel.items():
                n = choices[key]["n_obj"]
                slots = json.loads(row["matched_slots"])
                if (row["method"] != arm or n != int(row["n_obj"]) or not isinstance(slots, list)
                        or not all(type(i) is int and 0 <= i < n for i in slots)
                        or len(slots) != len(set(slots)) or len(slots) != int(row["n_preserved"])
                        or not math.isclose(len(slots) / n, float(row["opr"]))
                        or not all(0 <= float(row[m]) <= 1 for m in METRICS)):
                    raise ValueError(f"Inconsistent evaluation record for {arm}, {key}")
            for metric in METRICS:
                archived_mean = selection["development"][arm][metric]
                if not math.isclose(mean(float(row[metric]) for row in rows), archived_mean, abs_tol=1e-12,
                                    rel_tol=0):
                    raise ValueError(f"Per-image {metric} disagrees with the H3 decision for {arm}")
            panels[arm] = panel

    rows = []
    for key, choice in choices.items():
        row = panels[choice["selected"]][key]
        rows.append(dict(**choice, **{m: float(row[m]) for m in METRICS}, n_preserved=int(row["n_preserved"])))
    per_scene = [mean(r["opr"] for r in rows if r["sid"] == sid) for sid in H3_SCENES]
    differences = [value - mean(float(panels[ALTERNATE][sid, k]["opr"]) for k in (0, 1))
                   for sid, value in zip(H3_SCENES, per_scene)]
    return dict(analysis="post-hoc H3 replay", contract=H3_CONTRACT, tie_break=PRIMARY,
                means={m: mean(r[m] for r in rows) for m in METRICS},
                raw_matched=sum(r["n_preserved"] for r in rows), raw_requested=sum(r["n_obj"] for r in rows),
                selected_counts=dict(Counter(r["selected"] for r in rows)), opr_ci95=_h3_interval(per_scene),
                delta_vs_alternate=mean(differences), delta_ci95=_h3_interval(differences), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic_zip", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.diagnostic_zip), indent=2, allow_nan=False))
