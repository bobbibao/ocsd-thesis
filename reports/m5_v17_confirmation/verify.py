"""Audit the returned Colab 17 packet (ocsd_h7_results.zip) against the frozen H7/paper protocol."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest

from ocsd.data import load_scene
from ocsd.provenance import atomic_json, digest, file_hash
from reports.m5_peer_h5.verify import equal_statistic, require
from tools import build_heldout_v7 as source_v7
from tools import v17_holdout as vh


def _scene_sign_test(frame: pd.DataFrame, ref_name: str, cand_name: str) -> dict:
    piv = frame.groupby(['sid', 'method']).opr.mean().unstack()
    diff = piv[cand_name] - piv[ref_name]
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = int((diff.abs() <= 1e-12).sum())
    n_active = wins + losses
    p_sign = float(binomtest(wins, n_active, 0.5, alternative='two-sided').pvalue) if n_active > 0 else 1.0
    return dict(wins=wins, losses=losses, ties=ties, p_sign_two_sided=p_sign)


def index_and_validate_stage(stage: str, inner: ZipFile, paths, plan: dict, historical: pd.DataFrame,
                             plate_v1_df: pd.DataFrame, cache: Path, out: Path) -> dict:
    stage_cache = (cache / stage).resolve()
    stage_cache.mkdir(parents=True, exist_ok=True)
    read_member = lambda m: json.loads(inner.read(m))

    required = {
        'protocol.json',
        f'{stage}/candidate_decisions.json',
        f'{stage}/report.json',
        f'{stage}/per_image.csv',
    }
    for p in paths:
        sid = p.name
        required.add(f'{stage}/evaluation/{sid}.json')
        required.add(f'{stage}/candidate_decisions/{sid}.json')
        for seed in vh.study.SEEDS:
            required.add(f'{stage}/single_finals/{sid}_s{seed}.png')
            required.add(f'{stage}/auxiliary_finals/{sid}_s{seed + 2}.png')
            required.add(f'{stage}/candidate_finals/{sid}_s{seed}.png')

    names = inner.namelist()
    require(set(names) == required and len(names) == len(required) and inner.testzip() is None,
            f'{stage}: archive member whitelist or CRC mismatch')

    protocol = read_member('protocol.json')
    require(set(protocol) == set(plan), f'{stage}: unexpected protocol keys')
    for k in plan:
        require(digest(protocol[k]) == digest(plan[k]), f'{stage}: protocol mismatch on {k}')

    # Materialize protocol and metadata into stage_cache
    (cache / 'protocol.json').write_bytes(inner.read('protocol.json'))
    for rel in sorted(required):
        if rel == 'protocol.json':
            continue
        dst = cache / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(inner.read(rel))

    report = read_member(f'{stage}/report.json')
    require(file_hash(cache / 'protocol.json') == report['protocol_sha256'], f'{stage}: protocol_sha256')
    require(file_hash(stage_cache / 'per_image.csv') == report['scores_sha256'], f'{stage}: scores_sha256')
    require(file_hash(stage_cache / 'candidate_decisions.json') == report['decisions_sha256'],
            f'{stage}: decisions_sha256')

    decisions = read_member(f'{stage}/candidate_decisions.json')
    require([r['sid'] for r in decisions] == [p.name for p in paths], f'{stage}: scene order')

    out_stage = out / stage
    (out_stage / 'finals').mkdir(parents=True, exist_ok=True)
    for fname in ('report.json', 'per_image.csv', 'candidate_decisions.json'):
        (out_stage / fname).write_bytes(inner.read(f'{stage}/{fname}'))

    index_rows = []
    selected_counts = {'primary': 0, 'auxiliary': 0}
    total_swaps = 0

    for scene_path, rec in zip(paths, decisions, strict=True):
        sid = scene_path.name
        if stage == 'paper':
            local_scene_dir = stage_cache / 'scenes' / sid
            shutil.copytree(scene_path, local_scene_dir, dirs_exist_ok=True)
            scene_path_resolved = local_scene_dir
        else:
            scene_path_resolved = scene_path
        sc = load_scene(str(scene_path_resolved))
        verified_rec = vh.verify_scene_decisions(stage_cache, sid)
        require(verified_rec == rec, f'{stage}/{sid}: scene decision mismatch')

        for seed in vh.study.SEEDS:
            row = rec['rows'][str(seed)]
            proposals = {}
            for label, p_seed, dir_name in [
                ('primary', seed, 'single_finals'),
                ('auxiliary', seed + 2, 'auxiliary_finals'),
            ]:
                png_path = stage_cache / dir_name / f'{sid}_s{p_seed}.png'
                expected_sha = row['sample_hashes'][label]
                require(file_hash(png_path) == expected_sha, f'{stage}/{sid}: {label} PNG hash')
                with Image.open(png_path) as im:
                    require(im.size == (512, 512) and im.mode == 'RGB' and im.format == 'PNG',
                            f'{stage}/{sid}: {label} PNG format')
                proposals[label] = dict(path=str(png_path), sha256=expected_sha, seed=p_seed)

            chosen = row['selected']
            selected_counts[chosen] += 1
            sw = row['internal'][chosen]['swaps']
            total_swaps += len(sw) if isinstance(sw, list) else int(sw)

            cand_png = stage_cache / 'candidate_finals' / f'{sid}_s{seed}.png'
            require(file_hash(cand_png) == proposals[chosen]['sha256'], f'{stage}/{sid}: candidate PNG hash')
            archived_final = out_stage / 'finals' / f'{sid}_s{seed}.png'
            shutil.copyfile(cand_png, archived_final)
            require(file_hash(archived_final) == row['candidate'], f'{stage}/{sid}: archived final PNG hash')

            index_rows.append(dict(
                sid=sid,
                seed=seed,
                n_obj=sc.n,
                scene_path=str(scene_path_resolved.resolve()),
                selected=chosen,
                proposals=proposals,
            ))

    atomic_json(stage_cache / 'index.json', dict(stage=stage, rows=index_rows))

    # Replay evaluation & summary from sealed evaluation JSON receipts
    panel, eq_summary = vh.evaluate_stage(stage_cache, paths, decisions, report['decisions_sha256'], cached_only=True)
    csv_df = pd.read_csv(stage_cache / 'per_image.csv')
    require(len(panel) == len(csv_df) == 4 * len(paths), f'{stage}: panel row count')
    for col in ('sid', 'method', 'seed', 'n_obj', 'n_preserved', 'matched_slots', 'png_sha256'):
        require(panel[col].tolist() == csv_df[col].tolist(), f'{stage}: CSV column {col}')
    for m in vh.study.METRICS:
        require(np.allclose(panel[m].to_numpy(), csv_df[m].to_numpy(), atol=1e-12, rtol=0.0),
                f'{stage}: CSV metric {m}')

    recomputed = vh.summarize_stage(panel, paths, decisions, eq_summary, stage)
    extra_comparisons = {}
    if stage == 'paper':
        cand_df = panel[panel.method == vh.CANDIDATE].copy()
        comparison = vh.study.compare(cand_df, historical, plan['paper'])
        plate_cand = plate_v1_df[plate_v1_df.method == vh.study.FINAL].copy()
        plate_cand['method'] = 'clean_plate_v1'
        paired_plate = pd.concat([plate_cand, cand_df], ignore_index=True)
        vs_plate_v1 = vh.study.paired_slot_effect(paired_plate, 'clean_plate_v1', vh.CANDIDATE)
        comparison['vs_clean_plate_v1'] = vs_plate_v1
        comparison['clean_plate_v1_opr'] = float(vs_plate_v1['baseline_opr'])
        comparison['exceeds_85'] = bool(vh.study.above_opr(recomputed['opr'], 0.85))
        comparison['exceeds_90'] = bool(vh.study.above_opr(recomputed['opr'], 0.90))
        comparison['first_including_plate_v1'] = bool(
            comparison['first_by_mean'] and vh.study.above_opr(vs_plate_v1['delta'], 0.0)
        )
        recomputed.update(
            benchmark=comparison,
            passed=bool(comparison['exceeds_target'] and comparison['first_including_plate_v1']),
        )
        extra_comparisons['vs_clean_plate_v1_sign'] = _scene_sign_test(paired_plate, 'clean_plate_v1', vh.CANDIDATE)
        colab16_csv = vh.ROOT / 'reports/m5_rank_confirmation/paper/per_image.csv'
        if colab16_csv.exists():
            c16_df = pd.read_csv(colab16_csv)
            c16_cand = c16_df[c16_df.method == vh.study.FINAL].copy()
            c16_cand['method'] = 'colab16_rank'
            paired_c16 = pd.concat([c16_cand, cand_df], ignore_index=True)
            extra_comparisons['vs_colab16'] = dict(
                **vh.study.paired_slot_effect(paired_c16, 'colab16_rank', vh.CANDIDATE),
                **_scene_sign_test(paired_c16, 'colab16_rank', vh.CANDIDATE),
            )

    for k, v in recomputed.items():
        require(equal_statistic(v, report[k]), f'{stage}: summary statistic mismatch on {k}')

    return dict(
        archive_members=len(required),
        scenes=len(paths),
        output_images=2 * len(paths),
        unique_proposal_pngs=4 * len(paths),
        selected_counts=selected_counts,
        total_m5_clean_layer_swaps=total_swaps,
        protocol_sha256=report['protocol_sha256'],
        decisions_sha256=report['decisions_sha256'],
        scores_sha256=report['scores_sha256'],
        report_sha256=file_hash(out_stage / 'report.json'),
        opr=report['opr'],
        opr_ci95=report['opr_ci95'],
        single_proposal_opr=report['structural_means'][vh.REFERENCE]['opr'],
        paired_delta_vs_single=report['effect']['delta'],
        equal_compute_delta=report['equal_compute']['delta'],
        structural_means=report['structural_means'][vh.CANDIDATE],
        counts=report['counts'],
        sketch_fidelity=report['sketch_fidelity'],
        passed=report['passed'],
        extra_comparisons=extra_comparisons,
    )


def verify(packet: Path, cache: Path, out: Path) -> dict:
    # 1. Confirm zero historical overlap for H7 drawings across H1..H6, direct_dev/canary, and all 72 original paper layouts
    h5 = source_v7.h5
    h7_paths = vh.h7_inputs()
    h7_scenes = {p.name: vh.read(p / 'scene.json') for p in h7_paths}
    h7_keys = [k for sc in h7_scenes.values() for k in h5.scene_keys(sc['objects'])]
    known = h5.reference_inventory()
    for tag, folder in (('H5', h5.FROZEN), ('H6', source_v7.H6_DIR)):
        known[tag] = {
            k for path in sorted((folder / 'quickdraw').glob('*/scene.json'))
            for k in h5.scene_keys(h5.read(path)['objects'])
        }
    with ZipFile(vh.H7 / 'paper_metadata.zip') as z:
        known['original_paper_all_72'] = {
            k for name in z.namelist() if name.endswith('/scene.json')
            for k in h5.scene_keys(json.loads(z.read(name))['objects'])
        }
    excluded = set().union(*known.values())
    counts = {k: len(v) for k, v in sorted(known.items())}
    overlap = len(set(h7_keys) & excluded)
    source_lock = vh.read(vh.H7 / 'source_lock.json')
    require(len(h7_keys) == len(set(h7_keys)) == 109 and overlap == 0
            and source_lock['historical_overlap'] == {k: 0 for k in source_lock['historical_overlap']},
            f'H7 historical drawing overlap detected: {overlap}')

    plan, _, historical, plate_v1_df = vh.load_plan()
    stages = {}
    with ZipFile(packet) as outer:
        expected_outer = {
            'h7_results.zip', 'paper_results.zip',
            'h7/report.json', 'h7/per_image.csv',
            'paper/report.json', 'paper/per_image.csv',
        }
        require(set(outer.namelist()) == expected_outer and len(outer.namelist()) == 6 and outer.testzip() is None,
                'Outer ocsd_h7_results.zip structure or CRC mismatch')

        for stage, paths in [
            ('h7', h7_paths),
            ('paper', vh.paper_dense_inputs.paper_scenes(plan['paper'])),
        ]:
            raw_inner = outer.read(f'{stage}_results.zip')
            with ZipFile(BytesIO(raw_inner)) as inner:
                for f in ('report.json', 'per_image.csv'):
                    require(inner.read(f'{stage}/{f}') == outer.read(f'{stage}/{f}'),
                            f'{stage}/{f} outer vs inner mismatch')
                res = index_and_validate_stage(stage, inner, paths, plan, historical, plate_v1_df, cache, out)
                res['inner_zip_sha256'] = sha256(raw_inner).hexdigest()
                stages[stage] = res

    paper_report = vh.read(out / 'paper/report.json')
    require(
        stages['h7']['protocol_sha256'] == stages['paper']['protocol_sha256']
        and stages['h7']['passed']
        and paper_report['h7_report_sha256'] == stages['h7']['report_sha256'],
        'H7 prospective gate and 18-scene paper linkage failed',
    )
    return dict(
        packet_sha256=file_hash(packet),
        h7_unique_quickdraw_objects=len(h7_keys),
        h7_historical_overlap=overlap,
        h7_excluded_inventory_size=len(excluded),
        h7_excluded_sources=counts,
        policy_lock=plan['policy_lock'],
        runner_sha256=plan['runner_sha256'],
        models=plan['models'],
        stages=stages,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('packet', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = verify(a.packet, a.cache, a.out)
    atomic_json(a.out / 'audit.json', result)
    print('AUDIT PASSED:', json.dumps({
        'h7_opr': result['stages']['h7']['opr'],
        'paper_opr': result['stages']['paper']['opr'],
        'h7_overlap': result['h7_historical_overlap'],
    }, indent=2))
