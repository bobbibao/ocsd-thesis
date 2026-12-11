"""Develop, freeze, and verify OCSD v18 (Horizon-Grounded Natural, Zero-Clone, De-Zoomed Full-Body M2-M5) on H2."""
import argparse
import gc
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from ocsd import dense_study as ds
from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.metrics import _crop
from ocsd.provenance import atomic_json, file_hash
from reports.m2_framing_preflight import pilot
from reports.m5_canonical_dev import run as canonical_run
from reports.m5_peer_dev import run as ref
from reports.m5_routing_dev import repair as metric
from reports.m5_studio_dev.run import PATHS
from tools import grounded_natural as gn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = Path.home() / '.cache/ocsd/v18_h2_clean'
LIB_CACHE = Path.home() / '.cache/ocsd/v18_library'
WEIGHTS = Path.home() / '.cache/ocsd/pinned_sd15'


def bind_lock():
    spec = dict(
        method=(
            'OCSD v18 (SD1.5 + ControlNet Scribble, two branches and five modules). '
            'M1 normalizes relative layout-scale prefixes for isolated 512x512 studio rendering and profiles '
            'the scene horizon height from ground-bound object boxes. '
            'M2 generates full-body early-ControlNet sketch-conditioned candidates (margin=0.42, cn_scale=0.48, cn_end=0.42; '
            'plus 1 wide-margin v1 retry on truncated v0) and a dynamic multi-instance exemplar pool (K>=phrase count), '
            'with spoke/branch studio-hole keying and strict 3.5% border-clip rejection. '
            'M4 renders a horizon-grounded elevated/wide SD1.5 environment backdrop with adaptive optical DoF, '
            'dual-layer AO + cast contact shadows, and local chromatic color-temperature + ambient luma harmony. '
            'M5 enforces zero-truncation and zero-clone assignment verified by two-view Grounding DINO + multi-class CLIP '
            'and selects one complete proposal from (seed, seed+2). External OWLv2 runs once on sealed PNGs.'
        ),
        policy=gn.POLICY,
        policy_lock=gn.POLICY_LOCK,
        checkpoints=ref.WEIGHTS,
        sd_protocol=file_hash(ROOT / 'reports/m2_h2_replay/generation_protocol.json'),
        code={
            str(Path(p).relative_to(ROOT)): file_hash(p)
            for p in (__file__, gn.__file__, gn.plate.__file__, gn.repair.__file__, gn.grounded_rank.__file__)
        },
        baseline_h2_v17_score=file_hash(ROOT / 'reports/m5_v17_dev/score.json'),
        baseline_h2_plate_score=file_hash(ROOT / 'reports/m5_plate_dev/score.json'),
    )
    ref.bind(HERE / 'lock.json', spec)
    return HERE / 'lock.json'


def _verify_sd_weights():
    for filename, expected in ref.read(ROOT / 'reports/m2_h2_replay/generation_protocol.json')['files'].items():
        if file_hash(WEIGHTS / filename) != expected:
            raise ValueError(f'Unregistered SD1.5 weight file: {filename}')


def stage_draw():
    bind_lock()
    _verify_sd_weights()
    (CACHE / 'backdrops').mkdir(parents=True, exist_ok=True)
    (CACHE / 'sketch_m2').mkdir(parents=True, exist_ok=True)
    LIB_CACHE.mkdir(parents=True, exist_ok=True)

    cases = canonical_run.inputs('h2')
    scenes = [load_scene(str(scene_path)) for _, _, scene_path, _, _ in cases]
    requests = gn.phrase_requests_for_scenes(scenes)

    eng = pilot.load_engine(WEIGHTS)
    cfg = ds.configurations(ds.references()[0], fixed=True)[ds.ALTERNATE]
    gn.generate_exemplars(LIB_CACHE, requests, eng, cfg)

    for (sid, primary_seed, _, _, _), scene in zip(cases, scenes):
        for p_seed in (primary_seed, primary_seed + 2):
            bg_path = CACHE / 'backdrops' / f'{sid}_s{p_seed}.png'
            if not bg_path.exists():
                rgb = gn.draw_backdrop(eng, cfg, scene, p_seed)
                gn._atomic_png(bg_path, rgb)
                print('backdrop', sid, p_seed, flush=True)
        missing_v0 = [
            i for i in range(scene.n)
            if not (CACHE / 'sketch_m2' / f'{sid}_v0_slot{i}.rgb.png').exists()
        ]
        if missing_v0:
            imgs = gn.draw_sketch_candidates(eng, cfg, scene, variant=0, slots=missing_v0)
            for sl, rgb in imgs.items():
                gn._atomic_png(CACHE / 'sketch_m2' / f'{sid}_v0_slot{sl}.rgb.png', rgb)
            print('sketch_m2_v0', sid, len(missing_v0), flush=True)


def stage_segment():
    bind_lock()
    cases = canonical_run.inputs('h2')
    scenes = [load_scene(str(scene_path)) for _, _, scene_path, _, _ in cases]
    requests = gn.phrase_requests_for_scenes(scenes)

    gdino = ref.model(PATHS, 'gdino', 'cpu')
    sam = ref.model(PATHS, 'sam', 'mps')
    gn.segment_exemplars(LIB_CACHE, requests, gdino, sam)

    retry_plan = {}
    for (sid, _, _, _, _), scene in zip(cases, scenes):
        retry_slots = []
        for slot, obj in enumerate(scene.objects):
            meta_p = CACHE / 'sketch_m2' / f'{sid}_v0_slot{slot}.json'
            rgba_p = CACHE / 'sketch_m2' / f'{sid}_v0_slot{slot}.rgba.png'
            if not meta_p.exists():
                rgb = np.array(Image.open(CACHE / 'sketch_m2' / f'{sid}_v0_slot{slot}.rgb.png').convert('RGB'))
                rgba, info = gn.extract_foreground(gdino, sam, rgb, obj.cls)
                sha = gn._atomic_png(rgba_p, rgba) if rgba is not None else None
                atomic_json(meta_p, dict(sid=sid, variant=0, slot=slot, rgba_sha256=sha, **info))
            rec = ref.read(meta_p)
            if rec.get('truncated', True) or float(rec.get('score') or 0.0) < 0.42:
                retry_slots.append(slot)
        if retry_slots:
            retry_plan[sid] = retry_slots
        print('sketch_seg_v0', sid, 'retry_slots=', retry_slots, flush=True)

    del sam
    gc.collect()
    torch.mps.empty_cache()

    # Wide-margin sketch retry (variant=1) only for truncated/weak v0 slots
    need_v1_draw = {
        sid: [sl for sl in sls if not (CACHE / 'sketch_m2' / f'{sid}_v1_slot{sl}.rgb.png').exists()]
        for sid, sls in retry_plan.items()
    }
    need_v1_draw = {k: v for k, v in need_v1_draw.items() if v}
    if need_v1_draw:
        _verify_sd_weights()
        eng = pilot.load_engine(WEIGHTS)
        cfg = ds.configurations(ds.references()[0], fixed=True)[ds.ALTERNATE]
        scene_map = {sc.sid: sc for sc in scenes}
        for sid, sls in need_v1_draw.items():
            imgs = gn.draw_sketch_candidates(eng, cfg, scene_map[sid], variant=1, slots=sls)
            for sl, rgb in imgs.items():
                gn._atomic_png(CACHE / 'sketch_m2' / f'{sid}_v1_slot{sl}.rgb.png', rgb)
            print('sketch_m2_v1_retry', sid, sls, flush=True)
        del eng
        gc.collect()
        torch.mps.empty_cache()

    if retry_plan:
        sam = ref.model(PATHS, 'sam', 'mps')
        scene_map = {sc.sid: sc for sc in scenes}
        for sid, sls in retry_plan.items():
            sc = scene_map[sid]
            for sl in sls:
                meta_p = CACHE / 'sketch_m2' / f'{sid}_v1_slot{sl}.json'
                rgba_p = CACHE / 'sketch_m2' / f'{sid}_v1_slot{sl}.rgba.png'
                if not meta_p.exists():
                    rgb = np.array(Image.open(CACHE / 'sketch_m2' / f'{sid}_v1_slot{sl}.rgb.png').convert('RGB'))
                    rgba, info = gn.extract_foreground(gdino, sam, rgb, sc.objects[sl].cls)
                    sha = gn._atomic_png(rgba_p, rgba) if rgba is not None else None
                    atomic_json(meta_p, dict(sid=sid, variant=1, slot=sl, rgba_sha256=sha, **info))
            print('sketch_seg_v1_retry', sid, sls, flush=True)


def stage_render():
    lock_path = bind_lock()
    lock_sha = file_hash(lock_path)
    cases = canonical_run.inputs('h2')
    gdino = ref.model(PATHS, 'gdino', 'cpu')
    clip = ref.model(PATHS, 'clip', 'cpu')

    rows = []
    for sid, primary_seed, scene_path, _, _ in cases:
        scene = load_scene(str(scene_path))
        phrase_counts = {}
        for o in scene.objects:
            key = (o.cls, gn.normalize_subject_phrase(o.cls, o.phrase))
            phrase_counts[key] = phrase_counts.get(key, 0) + 1

        slot_cutouts = []
        for slot, obj in enumerate(scene.objects):
            cands = []
            for variant in (0, 1):
                meta_p = CACHE / 'sketch_m2' / f'{sid}_v{variant}_slot{slot}.json'
                rgba_p = CACHE / 'sketch_m2' / f'{sid}_v{variant}_slot{slot}.rgba.png'
                if meta_p.exists() and rgba_p.exists():
                    meta = ref.read(meta_p)
                    if meta.get('rgba_sha256'):
                        if file_hash(rgba_p) != meta['rgba_sha256']:
                            raise ValueError(f'Tampered sketch cutout: {rgba_p}')
                        cands.append(('sketch', variant, np.array(Image.open(rgba_p).convert('RGBA')), meta))
            key = (obj.cls, gn.normalize_subject_phrase(obj.cls, obj.phrase))
            for rgba, c_meta in gn.load_exemplar_cutouts(LIB_CACHE, obj.cls, obj.phrase, phrase_counts[key]):
                cands.append(('canonical', int(c_meta['index']), rgba, c_meta))
            slot_cutouts.append(cands)

        proposals = {}
        proposal_traces = {}
        for p_seed in (primary_seed, primary_seed + 2):
            backdrop = np.array(Image.open(CACHE / 'backdrops' / f'{sid}_s{p_seed}.png').convert('RGB'))
            img, trace = gn.compose_and_verify(gdino, clip, scene, backdrop, slot_cutouts)
            proposals[p_seed] = (img, trace)
            proposal_traces[str(p_seed)] = trace

        winner_seed = gn.choose_proposal(proposals, primary_seed)
        winner_img, winner_trace = proposals[winner_seed]
        rel_out = f'finals/{sid}_s{primary_seed}.png'
        out_sha = metric.write_image(HERE / rel_out, winner_img)
        rows.append(dict(
            sid=sid,
            seed=primary_seed,
            selected_proposal_seed=winner_seed,
            final_file=rel_out,
            final_sha256=out_sha,
            winner_objective=winner_trace['objective'],
            global_clip_score=winner_trace['global_clip_score'],
            clean_non_truncated_count=winner_trace['clean_non_truncated_count'],
            clone_count=winner_trace['clone_count'],
            sketch_guided_count=winner_trace['sketch_guided_count'],
            mean_sketch_iou=winner_trace['mean_sketch_iou'],
            proposals=proposal_traces,
        ))
        print(
            'render', sid, 'picked_seed=', winner_seed,
            'obj=', winner_trace['objective'],
            f"clean={winner_trace['clean_non_truncated_count']}/{scene.n}",
            f"clones={winner_trace['clone_count']}",
            f"sketch={winner_trace['sketch_guided_count']}/{scene.n}",
            f"gCLIP={winner_trace['global_clip_score']:.2f}",
            flush=True,
        )
    ref.bind(HERE / 'manifest.json', dict(stage='h2', lock_sha256=lock_sha, rows=json.loads(json.dumps(rows))))


def stage_score():
    lock_sha = file_hash(HERE / 'lock.json')
    manifest = ref.read(HERE / 'manifest.json')
    if manifest['lock_sha256'] != lock_sha or len(manifest['rows']) != 6:
        raise ValueError('H2 v18 manifest lock mismatch')
    v17_prev = {r['sid']: r for r in ref.read(ROOT / 'reports/m5_v17_dev/score.json')['rows']}
    plate_prev = {r['sid']: r for r in ref.read(ROOT / 'reports/m5_plate_dev/score.json')['rows']}

    owl = ref.model(PATHS, 'owl', 'cpu')
    clip = ref.model(PATHS, 'clip', 'cpu')

    rows = []
    structural = []
    v17_gclips, v17_oclips = [], []
    v18_gclips, v18_oclips = [], []
    opr30_list, opr50_list = [], []
    tot_clean, tot_clones = 0, 0

    for r in manifest['rows']:
        sid, k = r['sid'], r['seed']
        out_path = HERE / r['final_file']
        if file_hash(out_path) != r['final_sha256']:
            raise ValueError(f'Sealed H2 v18 PNG changed: {out_path}')
        scene = load_scene(str(ROOT / 'assets/heldout_v2/quickdraw' / sid))
        rgb = ref.image(out_path)
        dets = owl(rgb, [o.cls for o in scene.objects], thr=0.30)
        c = consistency(scene, dets, 0.10)
        opr30_list.append(float(consistency(scene, dets, 0.30)['opr']))
        opr50_list.append(float(consistency(scene, dets, 0.50)['opr']))
        matched = [i for i, (j, _) in enumerate(c['matched']) if j >= 0]

        g_clip = float(clip.score([rgb], [scene.caption])[0])
        crops = [_crop(rgb, o.box) for o in scene.objects]
        o_clip = float(np.mean(clip.score(crops, [f'a photo of a {o.phrase}' for o in scene.objects])))
        v18_gclips.append(g_clip)
        v18_oclips.append(o_clip)

        v17_img = ref.image(ROOT / 'reports/m5_v17_dev/finals' / f'{sid}_s{k}.png')
        v17_gclips.append(float(clip.score([v17_img], [scene.caption])[0]))
        v17_crops = [_crop(v17_img, o.box) for o in scene.objects]
        v17_oclips.append(float(np.mean(clip.score(v17_crops, [f'a photo of a {o.phrase}' for o in scene.objects]))))

        tot_clean += int(r['clean_non_truncated_count'])
        tot_clones += int(r['clone_count'])

        rows.append(dict(
            sid=sid, seed=k, n=scene.n,
            colab16=plate_prev[sid]['baseline'],
            plate_v1=plate_prev[sid]['plate'],
            v17=v17_prev[sid]['v17'],
            baseline=v17_prev[sid]['v17'],
            v18=matched,
            miou=float(c['miou']),
            ra=float(c['ra']),
            count_acc=float(c['count_acc']),
            global_clip=g_clip,
            obj_clip=o_clip,
            clean_non_truncated_count=r['clean_non_truncated_count'],
            clone_count=r['clone_count'],
            sketch_guided_count=r['sketch_guided_count'],
            mean_sketch_iou=r['mean_sketch_iou'],
        ))
        structural.append((c['miou'], c['ra'], c['count_acc'], r['mean_sketch_iou'], r['sketch_guided_count'], scene.n))
        print(
            sid, f"{len(matched)}/{scene.n} ({c['opr']*100:.1f}%)",
            f"mIoU={c['miou']:.3f} RA={c['ra']:.3f} cnt={c['count_acc']:.0f}",
            f"gCLIP={g_clip:.2f} (v17={v17_gclips[-1]:.2f}) oCLIP={o_clip:.2f} (v17={v17_oclips[-1]:.2f})",
            f"clean={r['clean_non_truncated_count']}/{scene.n} clones={r['clone_count']}",
            flush=True,
        )

    vs_v17 = metric.summarize(rows, 'v18')
    vs_plate = metric.summarize(
        [dict(sid=r['sid'], seed=r['seed'], n=r['n'], baseline=r['plate_v1'], v18=r['v18']) for r in rows],
        'v18',
    )
    tot_n = sum(x[5] for x in structural)
    tot_sk = sum(x[4] for x in structural)
    doc = dict(
        lock_sha256=lock_sha,
        manifest_sha256=file_hash(HERE / 'manifest.json'),
        rows=rows,
        summary_vs_v17=vs_v17,
        summary_vs_plate_v1=vs_plate,
        structural=dict(
            opr=vs_v17['opr'],
            opr_iou30=float(np.mean(opr30_list)),
            opr_iou50=float(np.mean(opr50_list)),
            miou=float(np.mean([x[0] for x in structural])),
            ra=float(np.mean([x[1] for x in structural])),
            count_acc=float(np.mean([x[2] for x in structural])),
            mean_sketch_silhouette_iou=float(np.mean([x[3] for x in structural])),
            sketch_guided_slots=tot_sk,
            total_slots=tot_n,
            sketch_guided_fraction=tot_sk / tot_n,
        ),
        naturalness=dict(
            global_clip=float(np.mean(v18_gclips)),
            v17_global_clip=float(np.mean(v17_gclips)),
            global_clip_delta=float(np.mean(v18_gclips) - np.mean(v17_gclips)),
            obj_clip=float(np.mean(v18_oclips)),
            v17_obj_clip=float(np.mean(v17_oclips)),
            obj_clip_delta=float(np.mean(v18_oclips) - np.mean(v17_oclips)),
            clean_non_truncated_slots=tot_clean,
            truncated_slots=tot_n - tot_clean,
            clone_slots=tot_clones,
            clone_rate=tot_clones / tot_n,
        ),
        passed=bool(
            vs_v17['opr'] >= 0.9375 - 1e-12
            and tot_clones == 0
            and float(np.mean(v18_gclips)) > float(np.mean(v17_gclips))
        ),
    )
    ref.bind(HERE / 'score.json', doc)
    print('STRUCTURAL:', json.dumps(doc['structural'], indent=2), flush=True)
    print('NATURALNESS:', json.dumps(doc['naturalness'], indent=2), 'passed=', doc['passed'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('lock', 'draw', 'segment', 'render', 'score'))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    if args.action in ('draw', 'segment'):
        torch.mps.set_per_process_memory_fraction(0.46)
    {'lock': bind_lock, 'draw': stage_draw, 'segment': stage_segment, 'render': stage_render, 'score': stage_score}[args.action]()
