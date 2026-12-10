"""Develop, freeze, and verify OCSD v17 (Sketch-Faithful Clean-Backdrop Harmonized M2-M5) on H2."""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image
import torch

from ocsd import dense_study as ds
from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.provenance import atomic_json, file_hash
from reports.m2_framing_preflight import pilot
from reports.m5_canonical_dev import run as canonical_run
from reports.m5_peer_dev import run as ref
from reports.m5_routing_dev import repair as metric
from reports.m5_studio_dev.run import PATHS
from tools import canonical_library as library, sketch_harmonized as sh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = Path.home() / '.cache/ocsd/v17_h2_clean'
CANON_CACHE = canonical_run.CACHE
WEIGHTS = Path.home() / '.cache/ocsd/pinned_sd15'


def bind_lock():
    spec = dict(
        method=(
            'OCSD SD1.5 + ControlNet, two branches and five modules. '
            'M2 combines early-stage ControlNet Scribble complete-subject generation (cn_scale=0.50, cn_end=0.45, margin=0.35) '
            'with a shared exact-phrase canonical pair (tools/canonical_library.py), halo-eroded and truncation/box-fill checked '
            'with GDINO+SAM. M4 samples a clean open-space SD1.5 environment backdrop with optical depth-of-field, '
            'visibility-aware sketch-IoU placement, ground contact shadows, and gentle ambient luma harmony. '
            'M5 verifies all N slots with two-view Grounding DINO and multi-class CLIP clean-layer swaps, then selects one '
            'complete image from the two-proposal pair (seed, seed+2). External OWLv2 runs once on sealed PNGs.'
        ),
        policy=sh.POLICY,
        policy_lock=sh.POLICY_LOCK,
        canonical_policy_lock=library.LOCK,
        checkpoints=ref.WEIGHTS,
        sd_protocol=file_hash(ROOT / 'reports/m2_h2_replay/generation_protocol.json'),
        code={
            str(Path(p).relative_to(ROOT)): file_hash(p)
            for p in (__file__, sh.__file__, library.__file__, sh.plate.__file__, sh.repair.__file__, sh.grounded_rank.__file__)
        },
        baseline_h2_plate_score=file_hash(ROOT / 'reports/m5_plate_dev/score.json'),
    )
    ref.bind(HERE / 'lock.json', spec)
    return HERE / 'lock.json'


def stage_draw():
    bind_lock()
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / 'backdrops').mkdir(exist_ok=True)
    (CACHE / 'sketch_m2').mkdir(exist_ok=True)
    for filename, expected in ref.read(ROOT / 'reports/m2_h2_replay/generation_protocol.json')['files'].items():
        if file_hash(WEIGHTS / filename) != expected:
            raise ValueError(f'Unregistered SD1.5 weight file: {filename}')

    # Reuse identical-seed local caches when present so development runs stay fast and deterministic
    prev_bg = Path.home() / '.cache/ocsd/v17_h2_locked/backdrops'
    prev_sk0 = Path.home() / '.cache/ocsd/v17_h2_dev/sketch_m2'
    cases = canonical_run.inputs('h2')
    for sid, primary_seed, scene_path, _, _ in cases:
        scene = load_scene(str(scene_path))
        for p_seed in (primary_seed, primary_seed + 2):
            dst_bg = CACHE / 'backdrops' / f'{sid}_s{p_seed}.png'
            src_bg = prev_bg / f'{sid}_s{p_seed}.png'
            if not dst_bg.exists() and src_bg.exists():
                shutil.copy2(src_bg, dst_bg)
        for slot in range(scene.n):
            dst_v0 = CACHE / 'sketch_m2' / f'{sid}_v0_slot{slot}.rgb.png'
            src_v0 = prev_sk0 / f'{sid}_slot{slot}.rgb.png'
            if not dst_v0.exists() and src_v0.exists():
                shutil.copy2(src_v0, dst_v0)

    eng = pilot.load_engine(WEIGHTS)
    cfg = ds.configurations(ds.references()[0], fixed=True)[ds.ALTERNATE]
    requests = [
        dict(cls=cls, phrase=phrase)
        for cls, phrase in sorted({
            (o.cls, o.phrase)
            for _, _, scene_path, _, _ in cases
            for o in load_scene(str(scene_path)).objects
        })
    ]
    library._generate(CANON_CACHE, requests, eng, cfg)

    for sid, primary_seed, scene_path, _, _ in cases:
        scene = load_scene(str(scene_path))
        for p_seed in (primary_seed, primary_seed + 2):
            bg_path = CACHE / 'backdrops' / f'{sid}_s{p_seed}.png'
            if not bg_path.exists():
                rgb = sh.draw_backdrop(eng, cfg, scene, p_seed)
                Image.fromarray(rgb).save(bg_path)
                print('backdrop', sid, p_seed, flush=True)
            variant = sh.sketch_variant_for(p_seed)
            needed = [not (CACHE / 'sketch_m2' / f'{sid}_v{variant}_slot{i}.rgb.png').exists() for i in range(scene.n)]
            if any(needed):
                imgs = sh.draw_sketch_candidates(eng, cfg, scene, p_seed)
                for i, rgb in enumerate(imgs):
                    Image.fromarray(rgb).save(CACHE / 'sketch_m2' / f'{sid}_v{variant}_slot{i}.rgb.png')
                print('sketch_m2', sid, f'v{variant}', scene.n, flush=True)


def stage_segment():
    bind_lock()
    cases = canonical_run.inputs('h2')
    gdino = ref.model(PATHS, 'gdino', 'cpu')
    sam = ref.model(PATHS, 'sam', 'mps')
    requests = [
        dict(cls=cls, phrase=phrase)
        for cls, phrase in sorted({
            (o.cls, o.phrase)
            for _, _, scene_path, _, _ in cases
            for o in load_scene(str(scene_path)).objects
        })
    ]
    library._locate(CANON_CACHE, requests, gdino)
    library._segment(CANON_CACHE, requests, sam)

    for sid, primary_seed, scene_path, _, _ in cases:
        scene = load_scene(str(scene_path))
        for variant in sorted({sh.sketch_variant_for(primary_seed), sh.sketch_variant_for(primary_seed + 2)}):
            for slot, obj in enumerate(scene.objects):
                meta_p = CACHE / 'sketch_m2' / f'{sid}_v{variant}_slot{slot}.json'
                rgba_p = CACHE / 'sketch_m2' / f'{sid}_v{variant}_slot{slot}.rgba.png'
                if not meta_p.exists():
                    rgb = np.array(Image.open(CACHE / 'sketch_m2' / f'{sid}_v{variant}_slot{slot}.rgb.png').convert('RGB'))
                    rgba, info = sh.extract_foreground(gdino, sam, rgb, obj.cls)
                    sha = None
                    if rgba is not None:
                        Image.fromarray(rgba).save(rgba_p)
                        sha = file_hash(rgba_p)
                    atomic_json(meta_p, dict(sid=sid, variant=variant, slot=slot, rgba_sha256=sha, **info))
            print('sketch_seg', sid, f'v{variant}', flush=True)


def stage_render():
    lock_path = bind_lock()
    lock_sha = file_hash(lock_path)
    cases = canonical_run.inputs('h2')
    gdino = ref.model(PATHS, 'gdino', 'cpu')
    clip = ref.model(PATHS, 'clip', 'cpu')

    rows = []
    for sid, primary_seed, scene_path, _, _ in cases:
        scene = load_scene(str(scene_path))
        proposals = {}
        proposal_traces = {}
        for p_seed in (primary_seed, primary_seed + 2):
            backdrop = np.array(Image.open(CACHE / 'backdrops' / f'{sid}_s{p_seed}.png').convert('RGB'))
            variant = sh.sketch_variant_for(p_seed)
            slot_cutouts = []
            for slot, obj in enumerate(scene.objects):
                cands = []
                meta_p = CACHE / 'sketch_m2' / f'{sid}_v{variant}_slot{slot}.json'
                rgba_p = CACHE / 'sketch_m2' / f'{sid}_v{variant}_slot{slot}.rgba.png'
                meta = ref.read(meta_p)
                if meta.get('rgba_sha256') and rgba_p.exists():
                    if file_hash(rgba_p) != meta['rgba_sha256']:
                        raise ValueError(f'Tampered sketch cutout: {rgba_p}')
                    cands.append(('sketch', variant, np.array(Image.open(rgba_p).convert('RGBA')), meta))
                for rgba, c_meta in sh.load_canonical_cutouts(CANON_CACHE, obj.cls, obj.phrase):
                    cands.append(('canonical', int(c_meta['index']), rgba, c_meta))
                slot_cutouts.append(cands)
            img, trace = sh.compose_and_verify(gdino, clip, scene, backdrop, slot_cutouts)
            proposals[p_seed] = (img, trace)
            proposal_traces[str(p_seed)] = trace

        winner_seed = sh.choose_proposal(proposals, primary_seed)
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
            sketch_guided_count=winner_trace['sketch_guided_count'],
            mean_sketch_iou=winner_trace['mean_sketch_iou'],
            proposals=proposal_traces,
        ))
        print(
            'render', sid, 'picked_seed=', winner_seed,
            'obj=', winner_trace['objective'],
            f"sketch={winner_trace['sketch_guided_count']}/{scene.n}",
            f"skIoU={winner_trace['mean_sketch_iou']:.3f}",
            flush=True,
        )
    ref.bind(HERE / 'manifest.json', dict(stage='h2', lock_sha256=lock_sha, rows=json.loads(json.dumps(rows))))


def stage_score():
    lock_sha = file_hash(HERE / 'lock.json')
    manifest = ref.read(HERE / 'manifest.json')
    if manifest['lock_sha256'] != lock_sha or len(manifest['rows']) != 6:
        raise ValueError('H2 manifest lock mismatch')
    plate_prev = {r['sid']: r for r in ref.read(ROOT / 'reports/m5_plate_dev/score.json')['rows']}
    owl = ref.model(PATHS, 'owl', 'cpu')

    rows = []
    structural = []
    for r in manifest['rows']:
        sid, k = r['sid'], r['seed']
        out_path = HERE / r['final_file']
        if file_hash(out_path) != r['final_sha256']:
            raise ValueError(f'Sealed H2 PNG changed: {out_path}')
        scene = load_scene(str(ROOT / 'assets/heldout_v2/quickdraw' / sid))
        dets = owl(ref.image(out_path), [o.cls for o in scene.objects], thr=0.30)
        c = consistency(scene, dets, 0.10)
        matched = [i for i, (j, _) in enumerate(c['matched']) if j >= 0]
        rows.append(dict(
            sid=sid, seed=k, n=scene.n,
            colab16=plate_prev[sid]['baseline'],
            plate_v1=plate_prev[sid]['plate'],
            baseline=plate_prev[sid]['plate'],
            v17=matched,
            miou=float(c['miou']),
            ra=float(c['ra']),
            count_acc=float(c['count_acc']),
            sketch_guided_count=r['sketch_guided_count'],
            mean_sketch_iou=r['mean_sketch_iou'],
        ))
        structural.append((c['miou'], c['ra'], c['count_acc'], r['mean_sketch_iou'], r['sketch_guided_count'], scene.n))
        print(
            sid, f"{len(matched)}/{scene.n} ({c['opr']*100:.1f}%)",
            f"mIoU={c['miou']:.3f} RA={c['ra']:.3f} cnt={c['count_acc']:.0f}",
            flush=True,
        )

    vs_plate = metric.summarize(rows, 'v17')
    vs_colab16 = metric.summarize(
        [dict(sid=r['sid'], seed=r['seed'], n=r['n'], baseline=r['colab16'], v17=r['v17']) for r in rows],
        'v17',
    )
    mean_miou = float(np.mean([x[0] for x in structural]))
    mean_ra = float(np.mean([x[1] for x in structural]))
    mean_cnt = float(np.mean([x[2] for x in structural]))
    mean_sk_iou = float(np.mean([x[3] for x in structural]))
    tot_sk = sum(x[4] for x in structural)
    tot_n = sum(x[5] for x in structural)

    doc = dict(
        lock_sha256=lock_sha,
        manifest_sha256=file_hash(HERE / 'manifest.json'),
        rows=rows,
        summary_vs_plate_v1=vs_plate,
        summary_vs_colab16=vs_colab16,
        structural=dict(
            opr=vs_plate['opr'],
            miou=mean_miou,
            ra=mean_ra,
            count_acc=mean_cnt,
            mean_sketch_silhouette_iou=mean_sk_iou,
            sketch_guided_slots=tot_sk,
            total_slots=tot_n,
            sketch_guided_fraction=tot_sk / tot_n,
        ),
        passed=bool(vs_plate['opr'] > max(0.90, 0.8865740740740741) + 1e-12),
    )
    ref.bind(HERE / 'score.json', doc)
    print('SUMMARY:', json.dumps(doc['structural'], indent=2), 'passed=', doc['passed'], flush=True)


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
