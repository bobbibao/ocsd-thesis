"""Confirm frozen OCSD v18 (Horizon-Grounded Natural, Zero-Clone M2-M5) on H8, then compare on the 18 original paper scenes."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from ocsd import dense_study as study
from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.metrics import _crop
from ocsd.provenance import MODEL_REVISIONS, atomic_json, digest, file_hash
from tools import donor_holdout, grounded_natural as gn, paper_dense_inputs

ROOT = study.ROOT
H8 = ROOT / 'assets/heldout_v8'
REFERENCE = 'v18_single'
CANDIDATE = study.FINAL
ARMS = (REFERENCE, CANDIDATE)
H8_TARGET_OPR = 0.88
EXTENDED_METRICS = (*study.METRICS, 'opr_iou30', 'opr_iou50', 'global_clip', 'obj_clip')
read = lambda p: json.loads(Path(p).read_bytes())
freeze = donor_holdout.freeze


def load_plan():
    selection = read(H8 / 'selection.json')
    if selection['policy'] != 'stochastic_pair' or selection['seed_pairs'] != [[0, 2], [1, 3]]:
        raise ValueError('Unexpected registered H8 seed pairs or selection policy')
    for name, expected_sha in selection['files'].items():
        if file_hash(ROOT / name) != expected_sha:
            raise ValueError(f'Frozen H8 dependency changed: {name}')
    dev_score = read(ROOT / 'reports/m5_v18_dev/score.json')
    if not dev_score.get('passed'):
        raise ValueError('H2 v18 development gate did not pass')
    paper_prov, historical = study.references()
    cfgs = study.configurations(paper_prov, fixed=True)
    plate_v1_csv = ROOT / 'reports/m5_plate_confirmation/paper/per_image.csv'
    v17_csv = ROOT / 'reports/m5_v17_confirmation/paper/per_image.csv'
    plan = dict(
        study='OCSD v18 grounded-natural zero-clone H8 -> paper confirmation',
        policy=gn.POLICY,
        policy_lock=gn.POLICY_LOCK,
        models=MODEL_REVISIONS,
        h8_selection=selection,
        h8_selection_sha256=file_hash(H8 / 'selection.json'),
        runner_sha256=file_hash(__file__),
        paper=paper_prov,
    )
    return plan, cfgs[study.ALTERNATE], historical, pd.read_csv(plate_v1_csv), pd.read_csv(v17_csv)


def h8_inputs():
    expected = read(H8 / 'manifest.json')
    actual = {p.relative_to(H8).as_posix(): file_hash(p) for p in (H8 / 'quickdraw').rglob('*') if p.is_file()}
    if expected != actual:
        raise ValueError('Changed H8 input files')
    paths = sorted(p.parent for p in (H8 / 'quickdraw').glob('*/scene.json'))
    expected_names = {f'h8_qd_8p_{level}_{i:03d}' for level in ('simple', 'medium', 'complex') for i in range(4)}
    if {p.name for p in paths} != expected_names:
        raise ValueError('Expected the twelve registered H8 layouts')
    return paths


def image_path(folder: Path, sid: str, seed: int, kind: str) -> Path:
    if kind == REFERENCE:
        return folder / 'single_finals' / f'{sid}_s{seed}.png'
    if kind == CANDIDATE:
        return folder / 'candidate_finals' / f'{sid}_s{seed}.png'
    if kind == 'auxiliary':
        return folder / 'auxiliary_finals' / f'{sid}_s{seed}.png'
    raise ValueError(f'Unknown image kind: {kind}')


def render_stage(folder: Path, shared_lib: Path, paths, cfg):
    import torch
    from ocsd.engine import Engine
    from ocsd.vision import Vision

    scenes = [load_scene(str(p)) for p in paths]
    requests = gn.phrase_requests_for_scenes(scenes)
    shared_lib.mkdir(parents=True, exist_ok=True)
    bg_dir = folder / 'cache/backdrops'
    sk_dir = folder / 'cache/sketch_m2'
    bg_dir.mkdir(parents=True, exist_ok=True)
    sk_dir.mkdir(parents=True, exist_ok=True)

    need_sd_v0 = any(
        not gn.exemplar_key_path(shared_lib, r['cls'], r['norm_phrase'], r['index'])[0].with_suffix('.draw.json').exists()
        for r in requests
    ) or any(
        not (bg_dir / f'{sc.sid}_s{p_seed}.png').exists()
        for sc in scenes for p_seed in (0, 1, 2, 3)
    ) or any(
        not (sk_dir / f'{sc.sid}_v0_slot{i}.rgb.png').exists()
        for sc in scenes for i in range(sc.n)
    )

    cache_home = os.environ.get('HF_HOME')
    if need_sd_v0:
        eng = Engine.from_pretrained('sd15', 'cuda', True, load_adapter=False, cache_dir=cache_home)
        try:
            gn.generate_exemplars(shared_lib, requests, eng, cfg)
            for sc in scenes:
                for p_seed in (0, 1, 2, 3):
                    bg_p = bg_dir / f'{sc.sid}_s{p_seed}.png'
                    if not bg_p.exists():
                        gn._atomic_png(bg_p, gn.draw_backdrop(eng, cfg, sc, p_seed))
                miss_v0 = [i for i in range(sc.n) if not (sk_dir / f'{sc.sid}_v0_slot{i}.rgb.png').exists()]
                if miss_v0:
                    imgs = gn.draw_sketch_candidates(eng, cfg, sc, variant=0, slots=miss_v0, batch_size=4)
                    for sl, rgb in imgs.items():
                        gn._atomic_png(sk_dir / f'{sc.sid}_v0_slot{sl}.rgb.png', rgb)
                print('SD_V0', sc.sid, flush=True)
        finally:
            del eng
            gc.collect()
            torch.cuda.empty_cache()

    need_seg_v0 = any(
        not gn.exemplar_key_path(shared_lib, r['cls'], r['norm_phrase'], r['index'])[0].with_suffix('.seg.json').exists()
        for r in requests
    ) or any(
        not (sk_dir / f'{sc.sid}_v0_slot{i}.json').exists()
        for sc in scenes for i in range(sc.n)
    )

    vis = Vision('cuda', cache_dir=cache_home)
    try:
        if need_seg_v0:
            gn.segment_exemplars(shared_lib, requests, vis.gdino, vis.sam)
            for sc in scenes:
                for slot, obj in enumerate(sc.objects):
                    meta_p = sk_dir / f'{sc.sid}_v0_slot{slot}.json'
                    rgba_p = sk_dir / f'{sc.sid}_v0_slot{slot}.rgba.png'
                    if not meta_p.exists():
                        rgb = np.array(Image.open(sk_dir / f'{sc.sid}_v0_slot{slot}.rgb.png').convert('RGB'))
                        rgba, info = gn.extract_foreground(vis.gdino, vis.sam, rgb, obj.cls)
                        sha = gn._atomic_png(rgba_p, rgba) if rgba is not None else None
                        atomic_json(meta_p, dict(sid=sc.sid, variant=0, slot=slot, rgba_sha256=sha, **info))
                print('SEG_V0', sc.sid, flush=True)

        # Determine wide-margin v1 retry slots for truncated/weak v0 candidates
        retry_plan = {}
        for sc in scenes:
            r_slots = []
            for slot in range(sc.n):
                rec = read(sk_dir / f'{sc.sid}_v0_slot{slot}.json')
                if rec.get('truncated', True) or float(rec.get('score') or 0.0) < 0.42:
                    r_slots.append(slot)
            if r_slots:
                retry_plan[sc.sid] = r_slots

        need_v1_draw = {
            sid: [sl for sl in sls if not (sk_dir / f'{sid}_v1_slot{sl}.rgb.png').exists()]
            for sid, sls in retry_plan.items()
        }
        need_v1_draw = {k: v for k, v in need_v1_draw.items() if v}
        if need_v1_draw:
            vis.unload()
            gc.collect()
            torch.cuda.empty_cache()
            eng = Engine.from_pretrained('sd15', 'cuda', True, load_adapter=False, cache_dir=cache_home)
            try:
                sc_map = {sc.sid: sc for sc in scenes}
                for sid, sls in need_v1_draw.items():
                    imgs = gn.draw_sketch_candidates(eng, cfg, sc_map[sid], variant=1, slots=sls, batch_size=4)
                    for sl, rgb in imgs.items():
                        gn._atomic_png(sk_dir / f'{sid}_v1_slot{sl}.rgb.png', rgb)
                    print('SD_V1_RETRY', sid, sls, flush=True)
            finally:
                del eng
                gc.collect()
                torch.cuda.empty_cache()
            vis = Vision('cuda', cache_dir=cache_home)

        need_v1_seg = any(
            not (sk_dir / f'{sid}_v1_slot{sl}.json').exists()
            for sid, sls in retry_plan.items() for sl in sls
        )
        if need_v1_seg:
            sc_map = {sc.sid: sc for sc in scenes}
            for sid, sls in retry_plan.items():
                sc = sc_map[sid]
                for sl in sls:
                    meta_p = sk_dir / f'{sid}_v1_slot{sl}.json'
                    rgba_p = sk_dir / f'{sid}_v1_slot{sl}.rgba.png'
                    if not meta_p.exists():
                        rgb = np.array(Image.open(sk_dir / f'{sid}_v1_slot{sl}.rgb.png').convert('RGB'))
                        rgba, info = gn.extract_foreground(vis.gdino, vis.sam, rgb, sc.objects[sl].cls)
                        sha = gn._atomic_png(rgba_p, rgba) if rgba is not None else None
                        atomic_json(meta_p, dict(sid=sid, variant=1, slot=sl, rgba_sha256=sha, **info))
                print('SEG_V1_RETRY', sid, sls, flush=True)

        vis.unload('sam')
        gc.collect()
        torch.cuda.empty_cache()

        receipts = []
        for sc in scenes:
            dec_p = folder / 'candidate_decisions' / f'{sc.sid}.json'
            if not dec_p.exists():
                phrase_counts = {}
                for o in sc.objects:
                    key = (o.cls, gn.normalize_subject_phrase(o.cls, o.phrase))
                    phrase_counts[key] = phrase_counts.get(key, 0) + 1

                slot_cutouts = []
                for slot, obj in enumerate(sc.objects):
                    cands = []
                    for variant in (0, 1):
                        meta_p = sk_dir / f'{sc.sid}_v{variant}_slot{slot}.json'
                        rgba_p = sk_dir / f'{sc.sid}_v{variant}_slot{slot}.rgba.png'
                        if meta_p.exists() and rgba_p.exists():
                            meta = read(meta_p)
                            if meta.get('rgba_sha256'):
                                if file_hash(rgba_p) != meta['rgba_sha256']:
                                    raise ValueError(f'Tampered sketch cutout: {rgba_p}')
                                cands.append(('sketch', variant, np.array(Image.open(rgba_p).convert('RGBA')), meta))
                    key = (obj.cls, gn.normalize_subject_phrase(obj.cls, obj.phrase))
                    for rgba, c_meta in gn.load_exemplar_cutouts(shared_lib, obj.cls, obj.phrase, phrase_counts[key]):
                        cands.append(('canonical', int(c_meta['index']), rgba, c_meta))
                    slot_cutouts.append(cands)

                rows = {}
                for seed in study.SEEDS:
                    proposals = {}
                    hashes = {}
                    internal = {}
                    for label, p_seed, kind in [('primary', seed, REFERENCE), ('auxiliary', seed + 2, 'auxiliary')]:
                        backdrop = np.array(Image.open(bg_dir / f'{sc.sid}_s{p_seed}.png').convert('RGB'))
                        img, trace = gn.compose_and_verify(vis.gdino, vis.clip, sc, backdrop, slot_cutouts)
                        out_p = image_path(folder, sc.sid, p_seed, kind)
                        sha = gn._atomic_png(out_p, img)
                        proposals[p_seed] = (img, trace)
                        hashes[label] = sha
                        internal[label] = dict(
                            objective=trace['objective'],
                            global_clip_score=trace['global_clip_score'],
                            clean_non_truncated_count=trace['clean_non_truncated_count'],
                            clone_count=trace['clone_count'],
                            sketch_guided_count=trace['sketch_guided_count'],
                            mean_sketch_iou=trace['mean_sketch_iou'],
                            swaps=trace['swaps'],
                        )
                    winner_seed = gn.choose_proposal(proposals, seed)
                    chosen_label = 'primary' if winner_seed == seed else 'auxiliary'
                    src_p = image_path(folder, sc.sid, winner_seed, REFERENCE if chosen_label == 'primary' else 'auxiliary')
                    dst_p = image_path(folder, sc.sid, seed, CANDIDATE)
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    copyfile(src_p, dst_p)
                    if file_hash(dst_p) != hashes[chosen_label]:
                        raise ValueError('Copied candidate image hash mismatch')
                    rows[str(seed)] = dict(
                        reference=hashes['primary'],
                        candidate=hashes[chosen_label],
                        selected=chosen_label,
                        auxiliary_seed=seed + 2,
                        sample_hashes=hashes,
                        internal=internal,
                    )
                atomic_json(dec_p, dict(sid=sc.sid, policy_lock=gn.POLICY_LOCK, rows=rows))
            receipts.append(verify_scene_decisions(folder, sc.sid))
            print('M5', sc.sid, flush=True)
    finally:
        vis.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    freeze(folder / 'candidate_decisions.json', receipts)
    return receipts


def verify_scene_decisions(folder: Path, sid: str) -> dict:
    rec = read(folder / 'candidate_decisions' / f'{sid}.json')
    if rec['sid'] != sid or rec['policy_lock'] != gn.POLICY_LOCK or set(rec['rows']) != {str(s) for s in study.SEEDS}:
        raise ValueError(f'Invalid decision record for {sid}')
    for seed in study.SEEDS:
        row = rec['rows'][str(seed)]
        hashes, internal = row['sample_hashes'], row['internal']
        expected_choice = 'primary' if tuple(internal['primary']['objective']) >= tuple(internal['auxiliary']['objective']) else 'auxiliary'
        if (row['auxiliary_seed'] != seed + 2
                or set(hashes) != {'primary', 'auxiliary'}
                or row['selected'] != expected_choice
                or row['reference'] != hashes['primary']
                or row['candidate'] != hashes[expected_choice]
                or file_hash(image_path(folder, sid, seed, REFERENCE)) != hashes['primary']
                or file_hash(image_path(folder, sid, seed + 2, 'auxiliary')) != hashes['auxiliary']
                or file_hash(image_path(folder, sid, seed, CANDIDATE)) != row['candidate']):
            raise ValueError(f'Sealed PNG or selection mismatch for {sid} seed {seed}')
    return rec


def evaluate_stage(folder: Path, paths, receipts, lock_sha: str, *, cached_only: bool = False) -> tuple[pd.DataFrame, dict]:
    from ocsd.vision import Vision
    vis = None
    panel = []
    equal_rows = []
    try:
        for path, rec in zip(paths, receipts, strict=True):
            cache_p = folder / 'evaluation' / f'{path.name}.json'
            if not cache_p.exists():
                if cached_only:
                    raise ValueError(f'Missing sealed OWLv2 receipt: {cache_p}')
                if vis is None:
                    vis = Vision('cuda', cache_dir=os.environ.get('HF_HOME'))
                scene = load_scene(str(path))
                classes = [o.cls for o in scene.objects]
                obj_prompts = [f'a photo of a {o.phrase}' for o in scene.objects]
                rows = []
                eq = []
                for seed in study.SEEDS:
                    r = rec['rows'][str(seed)]
                    observed = {}
                    for kind, p_seed, sha in [
                        (REFERENCE, seed, r['sample_hashes']['primary']),
                        ('auxiliary', seed + 2, r['sample_hashes']['auxiliary']),
                        (CANDIDATE, seed, r['candidate']),
                    ]:
                        img_p = image_path(folder, scene.sid, p_seed, kind)
                        if file_hash(img_p) != sha:
                            raise ValueError(f'Sealed PNG changed before scoring: {img_p}')
                        if sha not in observed:
                            with Image.open(img_p) as im:
                                rgb = np.array(im.convert('RGB'))
                            dets = vis.owlv2(rgb, classes, thr=0.30)
                            c = consistency(scene, dets, 0.10)
                            opr30 = float(consistency(scene, dets, 0.30)['opr'])
                            opr50 = float(consistency(scene, dets, 0.50)['opr'])
                            g_clip = float(vis.clip.score([rgb], [scene.caption])[0])
                            crops = [_crop(rgb, o.box) for o in scene.objects]
                            o_clip = float(np.mean(vis.clip.score(crops, obj_prompts)))
                            slots = [i for i, (j, _) in enumerate(c['matched']) if j >= 0]
                            observed[sha] = dict(
                                n_preserved=len(slots),
                                matched_slots=json.dumps(slots),
                                **{m: float(c[m]) for m in study.METRICS},
                                opr_iou30=opr30,
                                opr_iou50=opr50,
                                global_clip=g_clip,
                                obj_clip=o_clip,
                            )
                        if kind in ARMS:
                            rows.append(dict(
                                sid=scene.sid, method=kind, seed=seed, n_obj=scene.n,
                                png_sha256=sha, **observed[sha],
                            ))
                    u_opr = 0.5 * (observed[r['sample_hashes']['primary']]['opr'] + observed[r['sample_hashes']['auxiliary']]['opr'])
                    eq.append(dict(sid=scene.sid, seed=seed, uniform_opr=u_opr, selected_opr=observed[r['candidate']]['opr']))
                atomic_json(cache_p, dict(lock=lock_sha, rows=rows, equal=eq, rows_sha256=digest(rows)))
            saved = read(cache_p)
            if saved['lock'] != lock_sha or saved['rows_sha256'] != digest(saved['rows']):
                raise ValueError(f'Stale evaluation receipt: {cache_p}')
            panel.extend(saved['rows'])
            equal_rows.extend(saved['equal'])
    finally:
        if vis is not None:
            vis.unload()

    eq_df = pd.DataFrame(equal_rows).groupby('sid')[['uniform_opr', 'selected_opr']].mean()
    u_mean = float(eq_df['uniform_opr'].mean())
    s_mean = float(eq_df['selected_opr'].mean())
    eq_delta, eq_lo, eq_hi = study.m4_study.boot((eq_df['selected_opr'] - eq_df['uniform_opr']).to_numpy())
    equal_summary = dict(uniform_pair_opr=u_mean, selected_opr=s_mean, delta=eq_delta, ci95=[eq_lo, eq_hi])
    return pd.DataFrame(panel), equal_summary


def summarize_stage(frame: pd.DataFrame, paths, receipts, equal_summary: dict, stage: str) -> dict:
    sids = [p.name for p in paths]
    study.check_panel(frame, sids, ARMS)
    pairs = frame.groupby(['sid', 'method']).opr.mean().unstack()
    effect = study.paired_slot_effect(frame, REFERENCE, CANDIDATE)
    opr, lo, hi = study.m4_study.boot(pairs[CANDIDATE].to_numpy())

    sk_ious, sk_used, clean_used, clone_cnt = [], 0, 0, 0
    for rec in receipts:
        for r in rec['rows'].values():
            chosen = r['internal'][r['selected']]
            sk_ious.append(float(chosen['mean_sketch_iou']))
            sk_used += int(chosen['sketch_guided_count'])
            clean_used += int(chosen['clean_non_truncated_count'])
            clone_cnt += int(chosen['clone_count'])
    tot_slots = int(frame[frame.method == CANDIDATE]['n_obj'].sum())

    cand_scene_means = frame[frame.method == CANDIDATE].groupby('sid')[list(EXTENDED_METRICS)].mean().mean().to_dict()
    ref_scene_means = frame[frame.method == REFERENCE].groupby('sid')[list(EXTENDED_METRICS)].mean().mean().to_dict()

    passed = bool(
        study.above_opr(opr, H8_TARGET_OPR)
        and effect['delta'] >= -study.TIE_TOLERANCE
        and clone_cnt == 0
    )
    return dict(
        stage=stage,
        reference=REFERENCE,
        target_opr=H8_TARGET_OPR,
        opr=opr,
        opr_ci95=[lo, hi],
        effect=effect,
        equal_compute=equal_summary,
        structural_means=study.scene_means(frame).to_dict('index'),
        extended_means={CANDIDATE: cand_scene_means, REFERENCE: ref_scene_means},
        counts=frame.groupby('method')[['n_preserved', 'n_obj']].sum().astype(int).to_dict('index'),
        per_scene=pairs.to_dict('index'),
        naturalness=dict(
            global_clip=float(cand_scene_means['global_clip']),
            obj_clip=float(cand_scene_means['obj_clip']),
            opr_iou30=float(cand_scene_means['opr_iou30']),
            opr_iou50=float(cand_scene_means['opr_iou50']),
            clean_non_truncated_slots=clean_used,
            clean_non_truncated_fraction=clean_used / max(1, tot_slots),
            clone_slots=clone_cnt,
            clone_rate=clone_cnt / max(1, tot_slots),
        ),
        sketch_fidelity=dict(
            mean_sketch_silhouette_iou=float(np.mean(sk_ious)) if sk_ious else 0.0,
            sketch_guided_slots=sk_used,
            total_slots=tot_slots,
            sketch_guided_fraction=sk_used / max(1, tot_slots),
        ),
        passed=passed,
    )


def confirm_h8(root: Path) -> str:
    folder = root / 'h8'
    report = read(folder / 'report.json')
    for key, path in [
        ('protocol_sha256', root / 'protocol.json'),
        ('scores_sha256', folder / 'per_image.csv'),
        ('decisions_sha256', folder / 'candidate_decisions.json'),
    ]:
        if report[key] != file_hash(path):
            raise ValueError('H8 evidence changed')
    paths = h8_inputs()
    recs = [verify_scene_decisions(folder, p.name) for p in paths]
    if recs != read(folder / 'candidate_decisions.json'):
        raise ValueError('Changed H8 decision panel')
    raw, eq = evaluate_stage(folder, paths, recs, report['decisions_sha256'], cached_only=True)
    actual = summarize_stage(raw, paths, recs, eq, 'h8')
    if not actual['passed'] or not np.isclose(report['opr'], actual['opr'], atol=1e-12):
        raise ValueError('Independent H8 gate did not pass')
    return file_hash(folder / 'report.json')


def package_stage(folder: Path, paths) -> Path:
    dest = folder / f'ocsd_{folder.name}_complete.zip'
    tmp = dest.with_suffix('.partial')
    include = [
        folder.parent / 'protocol.json',
        folder / 'candidate_decisions.json',
        folder / 'report.json',
        folder / 'per_image.csv',
    ]
    for path in paths:
        include.append(folder / 'evaluation' / f'{path.name}.json')
        include.append(folder / 'candidate_decisions' / f'{path.name}.json')
        for seed in study.SEEDS:
            include.append(image_path(folder, path.name, seed, REFERENCE))
            include.append(image_path(folder, path.name, seed + 2, 'auxiliary'))
            include.append(image_path(folder, path.name, seed, CANDIDATE))
    with ZipFile(tmp, 'w', compression=ZIP_DEFLATED) as z:
        for p in include:
            z.write(p, p.relative_to(folder.parent), compress_type=ZIP_STORED if p.suffix == '.png' else ZIP_DEFLATED)
    tmp.replace(dest)
    return dest


def run(drive: Path, stage: str) -> Path:
    import torch
    plan, cfg, historical, plate_v1_df, v17_df = load_plan()
    if stage not in ('h8', 'paper'):
        raise ValueError('Unknown stage')
    root = drive / 'ocsd_v18_h8' / digest(plan)[:16]
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / 'protocol.json', plan)
    h8_sha = confirm_h8(root) if stage == 'paper' else None
    paths = paper_dense_inputs.paper_scenes(plan['paper']) if stage == 'paper' else h8_inputs()
    if not torch.cuda.is_available():
        raise RuntimeError('Chọn GPU Colab (L4 hoặc A100) rồi chạy lại.')

    folder = root / stage
    folder.mkdir(parents=True, exist_ok=True)
    shared_lib = root / 'shared_library_v18'
    receipts = render_stage(folder, shared_lib, paths, cfg)
    lock_sha = file_hash(folder / 'candidate_decisions.json')
    frame, eq = evaluate_stage(folder, paths, receipts, lock_sha)
    result = summarize_stage(frame, paths, receipts, eq, stage)

    csv_p = folder / 'per_image.csv'
    with NamedTemporaryFile(dir=folder, mode='w', delete=False) as tmp:
        frame.to_csv(tmp, index=False)
    os.replace(tmp.name, csv_p)

    if stage == 'paper':
        cand_df = frame[frame.method == CANDIDATE].copy()
        comparison = study.compare(cand_df, historical, plan['paper'])

        plate_cand = plate_v1_df[plate_v1_df.method == study.FINAL].copy()
        plate_cand['method'] = 'clean_plate_v1'
        vs_plate_v1 = study.paired_slot_effect(pd.concat([plate_cand, cand_df], ignore_index=True), 'clean_plate_v1', CANDIDATE)

        v17_cand = v17_df[v17_df.method == study.FINAL].copy()
        v17_cand['method'] = 'ocsd_v17'
        vs_v17 = study.paired_slot_effect(pd.concat([v17_cand, cand_df], ignore_index=True), 'ocsd_v17', CANDIDATE)

        comparison['vs_clean_plate_v1'] = vs_plate_v1
        comparison['vs_ocsd_v17'] = vs_v17
        comparison['exceeds_90'] = bool(study.above_opr(result['opr'], 0.90))
        comparison['exceeds_v17'] = bool(result['opr'] >= float(vs_v17['baseline_opr']) - study.TIE_TOLERANCE)
        comparison['first_including_v17'] = bool(
            comparison['first_by_mean'] and study.above_opr(vs_plate_v1['delta'], 0.0)
        )
        result.update(
            benchmark=comparison,
            passed=bool(comparison['exceeds_target'] and comparison['first_including_v17']),
            h8_report_sha256=h8_sha,
        )

    result.update(
        protocol_sha256=file_hash(root / 'protocol.json'),
        scores_sha256=file_hash(csv_p),
        decisions_sha256=lock_sha,
    )
    freeze(folder / 'report.json', result)
    return package_stage(folder, paths)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--drive-root', required=True, type=Path)
    p.add_argument('--stage', required=True, choices=('h8', 'paper'))
    p.add_argument('--receipt', required=True, type=Path)
    a = p.parse_args()
    a.receipt.write_text(str(run(a.drive_root, a.stage)))
