"""Historical 8+ OPR audit using only the Python standard library."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/dense_sd15_v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def audit(archive_path):
    prov = json.loads((ASSETS / "provenance.json").read_text())
    ref_bytes = (ASSETS / "reference.csv").read_bytes()
    if sha(ref_bytes) != prov["reference_csv_sha256"] or sha(archive_path.read_bytes()) != prov["source_archive_sha256"]:
        raise ValueError("Source hash does not match locked dense M4 provenance.")
    methods = tuple(prov["method_labels"])
    expected = set(itertools.product(methods, prov["scenes"], prov["seeds"]))
    def key(r):
        return r["method"], r["sid"], int(r["seed"])
    ref = {key(r): r for r in csv.DictReader(io.StringIO(ref_bytes.decode()))}
    assert set(ref) == expected
    with ZipFile(archive_path) as z:
        orig = z.read("tables/per_image.csv")
        assert sha(orig) == prov["source_member_sha256"]["tables/per_image.csv"]
        rows = {}
        for r in csv.DictReader(io.StringIO(orig.decode())):
            k = key(r)
            if k in expected:
                assert k not in rows
                rows[k] = r
        assert set(rows) == expected
        verifier, final, ceiling, single, double = [], [], [], [], []
        counts = Counter()
        for k in sorted(expected):
            r = rows[k]
            method, sid, seed = k
            n = int(r["n_obj"])
            m = int(r["n_preserved"])
            ratio = m / n
            assert n >= 8 and int(ref[k]["n_obj"]) == n
            assert math.isclose(ratio, float(ref[k]["opr"])) and math.isclose(ratio, float(r["opr"]))
            meta = json.loads(z.read(f"outputs/{method}/{sid}_s{seed}.json"))
            assert meta["sha256"] == ref[k]["png_sha256"]
            if method != "ocsd_final":
                continue
            # If d_c = input count minus detected count, D = sum(max(d_c,0)).
            # 2D = sum(|d_c|) + sum(d_c) = OCE_c + n_input - n_generated.
            twice_deficit = int(r["oce_c"]) + n - int(r["n_gen"])
            assert twice_deficit % 2 == 0
            d = twice_deficit // 2
            assert 0 <= d <= n-m
            counts.update(dict(targets=n, matched=m, unmatched=n-m,
                               forced_by_class_count=d, unmatched_above_count_deficit=n-m-d))
            ceiling.append((n-d)/n)
            final.append(ratio)
            single.append(min(n,m+1)/n)
            double.append(min(n,m+2)/n)
            # Historical (non-dense) M5(d) accepts only strictly larger verify_score.
            best = max(meta["verify"], key=lambda attempt: attempt["score"])
            verifier.append(best["opr"])
            if best["opr"] > .8:
                counts["internal_gt80_outputs"] += 1
                counts["both_gt80_outputs"] += int(ratio > .8)
    macro = {method: mean(float(r["opr"]) for k,r in rows.items() if k[0]==method) for method in methods}
    base = mean(final)
    # Historical logs have marginal counts for each detector, but no paired slot identities.
    # The overlap of two miss sets cannot exceed the smaller set for that image.
    routed_miss_upper = mean(min(1-g, 1-o) for g, o in zip(verifier, final))
    oracle = mean(max(float(rows[(method,sid,seed)]["opr"]) for method in methods)
                  for sid,seed in itertools.product(prov["scenes"],prov["seeds"]))
    return dict(source_archive_sha256=prov["source_archive_sha256"], source_csv_sha256=sha(orig),
                scenes=len(prov["scenes"]), seeds=prov["seeds"], outputs_per_arm=len(final),
                aggregation="Mean OPR over scene-seed rows; balanced two seeds per scene.",
                metric="OPR (Object Preservation Rate)",
                macro_opr=macro, ocsd_final_counts=dict(counts),
                fixed_external_detection_counts_ceiling=mean(ceiling),
                selected_gdino_macro_opr=mean(verifier), evaluator_owl_macro_opr=base,
                strict_gt80_external_outputs=sum(x > .8 for x in final),
                oracle_whole_image_four_existing_arms=oracle,
                perfect_rescue_up_to_one_slot_per_output=mean(single),
                perfect_rescue_up_to_two_slots_per_output=mean(double),
                internal_routing_marginal_bounds=dict(
                    max_simultaneous_miss_mass=routed_miss_upper,
                    min_external_only_miss_mass=1-base-routed_miss_upper,
                    min_recovery_of_max_routed_mass_for_80=(.8-base)/routed_miss_upper),
                break_even_recovery_of_old_miss_mass={
                    "no_lost_matches": (.8-base)/(1-base),
                    "5pct_of_matched_mass_lost": (.8-.95*base)/(1-base),
                })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive.expanduser()), indent=2))
