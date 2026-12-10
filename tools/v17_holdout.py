"""Confirm frozen OCSD v17 (Sketch-Faithful Clean-Backdrop Harmonized M2-M5) on H7, then compare on the 18 original paper scenes."""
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
from ocsd.provenance import MODEL_REVISIONS, atomic_json, digest, file_hash
from tools import canonical_library as library, donor_holdout, paper_dense_inputs, sketch_harmonized as sh

ROOT = study.ROOT
H7 = ROOT / 'assets/heldout_v7'
REFERENCE = 'v17_single'
CANDIDATE = study.FINAL
ARMS = (REFERENCE, CANDIDATE)
H7_TARGET_OPR = 0.85
read = lambda p: json.loads(Path(p).read_bytes())
freeze = donor_holdout.freeze


def load_plan():
    selection = read(H7 / 'selection.json')
    if selection['policy'] != 'stochastic_pair' or selection['seed_pairs'] != [[0, 2], [1, 3]]:
        raise ValueError('Unexpected registered H7 seed pairs or selection policy')
    for name, expected_sha in selection['files'].items():
        if file_hash(ROOT / name) != expected_sha:
            raise ValueError(f'Frozen H7 dependency changed: {name}')
    dev_score = read(ROOT / 'reports/m5_v17_dev/score.json')
    if not dev_score.get('passed'):
        raise ValueError('H2 v17 development gate did not pass')
    paper_prov, historical = study.references()
    cfgs = study.configurations(paper_prov, fixed=True)
    plate_v1_csv = ROOT / 'reports/m5_plate_confirmation/paper/per_image.csv'
    if file_hash(plate_v1_csv) != selection['files']['reports/m5_plate_confirmation/paper/per_image.csv']:
        raise ValueError('Archived Clean-Plate v1 paper CSV changed')
    plan = dict(
        study='OCSD v17 sketch-harmonized H7 -> paper confirmation',
        policy=sh.POLICY,
        policy_lock=sh.POLICY_LOCK,
        models=MODEL_REVISIONS,
        h7_selection=selection,
        h7_selection_sha256=file_hash(H7 / 'selection.json'),
        runner_sha256=file_hash(__file__),
        paper=paper_prov,
    )
    return plan, cfgs[study.ALTERNATE], historical, pd.read_csv(plate_v1_csv)


def h7_inputs():
    expected = read(H7 / 'manifest.json')
    actual = {p.relative_to(H7).as_posix(): file_hash(p) for p in (H7 / 'quickdraw').rglob('*') if p.is_file()}
    if expected != actual:
        raise ValueError('Changed H7 input files')
    paths = sorted(p.parent for p in (H7 / 'quickdraw').glob('*/scene.json'))
    expected_names = {f'h7_qd_8p_{level}_{i:03d}' for level in ('simple', 'medium', 'complex') for i in range(4)}
    if {p.name for p in paths} != expected_names:
        raise ValueError('Expected the twelve registered H7 layouts')
    return paths


def image_path(folder: Path, sid: str, seed: int, kind: str) -> Path:
    if kind == REFERENCE:
        return folder / 'single_finals' / f'{sid}_s{seed}.png'
    if kind == CANDIDATE:
        return folder / 'candidate_finals' / f'{sid}_s{seed}.png'
    if kind == 'auxiliary':
        return folder / 'auxiliary_finals' / f'{sid}_s{seed}.png'
    raise ValueError(f'Unknown image kind: {kind}')


def _write_png(path: Path, rgb: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix='.png', dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        Image.fromarray(rgb).save(tmp_path)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return file_hash(path)


def render_stage(folder: Path, shared_cache: Path, paths, cfg):
    import torch
    from ocsd.engine import Engine
    from ocsd.vision import Vision

    scenes = [load_scene(str(p)) for p in paths]
    requests = [dict(cls=cls, phrase=phrase) for cls, phrase in sorted({(o.cls, o.phrase) for sc in scenes for o in sc.objects})]
    shared_cache.mkdir(parents=True, exist_ok=True)
    bg_dir = folder / 'cache/backdrops'
    sk_dir = folder / 'cache/sketch_m2'
    bg_dir.mkdir(parents=True, exist_ok=True)
    sk_dir.mkdir(parents=True, exist_ok=True)

    need_sd = any(
        not base.with_suffix('.draw.json').exists()
        for base, _ in library._entries(shared_cache, requests)
    ) or any(
        not (bg_dir / f'{sc.sid}_s{p_seed}.png').exists()
        for sc in scenes for s in study.SEEDS for p_seed in (s, s + 2)
    ) or any(
        not (sk_dir / f'{sc.sid}_v0_slot{i}.rgb.png').exists()
        for sc in scenes for i in range(sc.n)
    )

    cache_home = os.environ.get('HF_HOME')
    if need_sd:
        eng = Engine.from_pretrained('sd15', 'cuda', True, load_adapter=False, cache_dir=cache_home)
        try:
            library._generate(shared_cache, requests, eng, cfg)
            for sc in scenes:
                for p_seed in (0, 1, 2, 3):
                    bg_p = bg_dir / f'{sc.sid}_s{p_seed}.png'
                    if not bg_p.exists():
                        _write_png(bg_p, sh.draw_backdrop(eng, cfg, sc, p_seed))
                if any(not (sk_dir / f'{sc.sid}_v0_slot{i}.rgb.png').exists() for i in range(sc.n)):
                    imgs = sh.draw_sketch_candidates(eng, cfg, sc, 0, batch_size=4)
                    for i, rgb in enumerate(imgs):
                        _write_png(sk_dir / f'{sc.sid}_v0_slot{i}.rgb.png', rgb)
                print('SD', sc.sid, flush=True)
        finally:
            del eng
            gc.collect()
            torch.cuda.empty_cache()

    need_seg = any(
        not base.with_suffix('.json').exists()
        for base, _ in library._entries(shared_cache, requests)
    ) or any(
        not (sk_dir / f'{sc.sid}_v0_slot{i}.json').exists()
        for sc in scenes for i in range(sc.n)
    )

    vis = Vision('cuda', cache_dir=cache_home)
    try:
        if need_seg:
            library._locate(shared_cache, requests, vis.gdino)
            library._segment(shared_cache, requests, vis.sam)
            for sc in scenes:
                for slot, obj in enumerate(sc.objects):
                    meta_p = sk_dir / f'{sc.sid}_v0_slot{slot}.json'
                    rgba_p = sk_dir / f'{sc.sid}_v0_slot{slot}.rgba.png'
                    if not meta_p.exists():
                        rgb = np.array(Image.open(sk_dir / f'{sc.sid}_v0_slot{slot}.rgb.png').convert('RGB'))
                        rgba, info = sh.extract_foreground(vis.gdino, vis.sam, rgb, obj.cls)
                        sha = _write_png(rgba_p, rgba) if rgba is not None else None
                        atomic_json(meta_p, dict(sid=sc.sid, variant=0, slot=slot, rgba_sha256=sha, **info))
                print('SEG', sc.sid, flush=True)
            vis.unload('sam')
            gc.collect()
            torch.cuda.empty_cache()

        receipts = []
        for sc in scenes:
            dec_p = folder / 'candidate_decisions' / f'{sc.sid}.json'
            if not dec_p.exists():
                rows = {}
                for seed in study.SEEDS:
                    proposals = {}
                    hashes = {}
                    internal = {}
                    for label, p_seed, kind in [('primary', seed, REFERENCE), ('auxiliary', seed + 2, 'auxiliary')]:
                        backdrop = np.array(Image.open(bg_dir / f'{sc.sid}_s{p_seed}.png').convert('RGB'))
                        variant = sh.sketch_variant_for(p_seed)
                        slot_cutouts = []
                        for slot, obj in enumerate(sc.objects):
                            cands = []
                            meta_p = sk_dir / f'{sc.sid}_v{variant}_slot{slot}.json'
                            rgba_p = sk_dir / f'{sc.sid}_v{variant}_slot{slot}.rgba.png'
                            meta = read(meta_p)
                            if meta.get('rgba_sha256') and rgba_p.exists():
                                if file_hash(rgba_p) != meta['rgba_sha256']:
                                    raise ValueError(f'Tampered sketch cutout: {rgba_p}')
                                cands.append(('sketch', variant, np.array(Image.open(rgba_p).convert('RGBA')), meta))
                            for rgba, c_meta in sh.load_canonical_cutouts(shared_cache, obj.cls, obj.phrase):
                                cands.append(('canonical', int(c_meta['index']), rgba, c_meta))
                            slot_cutouts.append(cands)
                        img, trace = sh.compose_and_verify(vis.gdino, vis.clip, sc, backdrop, slot_cutouts)
                        out_p = image_path(folder, sc.sid, p_seed, kind)
                        sha = _write_png(out_p, img)
                        proposals[p_seed] = (img, trace)
                        hashes[label] = sha
                        internal[label] = dict(
                            objective=trace['objective'],
                            sketch_guided_count=trace['sketch_guided_count'],
                            mean_sketch_iou=trace['mean_sketch_iou'],
                            swaps=trace['swaps'],
                        )
                    winner_seed = sh.choose_proposal(proposals, seed)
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
                atomic_json(dec_p, dict(sid=sc.sid, policy_lock=sh.POLICY_LOCK, rows=rows))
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
    if rec['sid'] != sid or rec['policy_lock'] != sh.POLICY_LOCK or set(rec['rows']) != {str(s) for s in study.SEEDS}:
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


def evaluate_stage(folder: Path, paths, receipts, lock_sha: str, *, cached_only: bool = False) -> Tuple[pd.DataFrame, dict]:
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
                                dets = vis.owlv2(np.array(im.convert('RGB')), classes, thr=0.30)
                            c = consistency(scene, dets, 0.10)
                            slots = [i for i, (j, _) in enumerate(c['matched']) if j >= 0]
                            observed[sha] = dict(
                                n_preserved=len(slots),
                                matched_slots=json.dumps(slots),
                                **{m: float(c[m]) for m in study.METRICS},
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

    eq_df = pd.DataFrame(equal_rows).groupby('sid').mean()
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
    sk_ious, sk_used, tot_slots = [], 0, 0
    for rec in receipts:
        for r in rec['rows'].values():
            chosen = r['internal'][r['selected']]
            sk_ious.append(float(chosen['mean_sketch_iou']))
            sk_used += int(chosen['sketch_guided_count'])
    tot_slots = int(frame[frame.method == CANDIDATE]['n_obj'].sum())
    passed = bool(study.above_opr(opr, H7_TARGET_OPR) and effect['delta'] >= -study.TIE_TOLERANCE)
    return dict(
        stage=stage,
        reference=REFERENCE,
        target_opr=H7_TARGET_OPR,
        opr=opr,
        opr_ci95=[lo, hi],
        effect=effect,
        equal_compute=equal_summary,
        structural_means=study.scene_means(frame).to_dict('index'),
        counts=frame.groupby('method')[['n_preserved', 'n_obj']].sum().astype(int).to_dict('index'),
        per_scene=pairs.to_dict('index'),
        sketch_fidelity=dict(
            mean_sketch_silhouette_iou=float(np.mean(sk_ious)) if sk_ious else 0.0,
            sketch_guided_slots=sk_used,
            total_slots=tot_slots,
            sketch_guided_fraction=sk_used / max(1, tot_slots),
        ),
        passed=passed,
    )


def confirm_h7(root: Path) -> str:
    folder = root / 'h7'
    report = read(folder / 'report.json')
    for key, path in [
        ('protocol_sha256', root / 'protocol.json'),
        ('scores_sha256', folder / 'per_image.csv'),
        ('decisions_sha256', folder / 'candidate_decisions.json'),
    ]:
        if report[key] != file_hash(path):
            raise ValueError('H7 evidence changed')
    paths = h7_inputs()
    recs = [verify_scene_decisions(folder, p.name) for p in paths]
    if recs != read(folder / 'candidate_decisions.json'):
        raise ValueError('Changed H7 decision panel')
    raw, eq = evaluate_stage(folder, paths, recs, report['decisions_sha256'], cached_only=True)
    actual = summarize_stage(raw, paths, recs, eq, 'h7')
    if not actual['passed'] or not np.isclose(report['opr'], actual['opr'], atol=1e-12):
        raise ValueError('Independent H7 gate did not pass')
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
    plan, cfg, historical, plate_v1_df = load_plan()
    if stage not in ('h7', 'paper'):
        raise ValueError('Unknown stage')
    root = drive / 'ocsd_v17_h7' / digest(plan)[:16]
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / 'protocol.json', plan)
    h7_sha = confirm_h7(root) if stage == 'paper' else None
    paths = paper_dense_inputs.paper_scenes(plan['paper']) if stage == 'paper' else h7_inputs()
    if not torch.cuda.is_available():
        raise RuntimeError('Chọn GPU Colab (L4 hoặc A100) rồi chạy lại.')

    folder = root / stage
    folder.mkdir(parents=True, exist_ok=True)
    shared_cache = root / 'shared_canonical'
    receipts = render_stage(folder, shared_cache, paths, cfg)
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
        # Paired effect against previous record holder Clean-Plate v1 (81.01%)
        plate_cand = plate_v1_df[plate_v1_df.method == study.FINAL].copy()
        plate_cand['method'] = 'clean_plate_v1'
        paired_plate = pd.concat([plate_cand, cand_df], ignore_index=True)
        vs_plate_v1 = study.paired_slot_effect(paired_plate, 'clean_plate_v1', CANDIDATE)
        comparison['vs_clean_plate_v1'] = vs_plate_v1
        comparison['clean_plate_v1_opr'] = float(vs_plate_v1['baseline_opr'])
        comparison['exceeds_85'] = bool(study.above_opr(result['opr'], 0.85))
        comparison['exceeds_90'] = bool(study.above_opr(result['opr'], 0.90))
        comparison['first_including_plate_v1'] = bool(
            comparison['first_by_mean'] and study.above_opr(vs_plate_v1['delta'], 0.0)
        )
        result.update(
            benchmark=comparison,
            passed=bool(comparison['exceeds_target'] and comparison['first_including_plate_v1']),
            h7_report_sha256=h7_sha,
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
    p.add_argument('--stage', required=True, choices=('h7', 'paper'))
    p.add_argument('--receipt', required=True, type=Path)
    a = p.parse_args()
    a.receipt.write_text(str(run(a.drive_root, a.stage)))
