"""Independently rescore all 120 sealed OCSD v18 proposal PNGs (H8 + paper) on local CPU OWLv2 & CLIP."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from ocsd.data import load_scene
from ocsd.matching import consistency
from ocsd.metrics import _crop
from ocsd.provenance import atomic_json, file_hash
from ocsd.vision import CLIPScorer, OWLv2
from reports.m5_peer_h5.verify import require
from tools import v18_holdout as vh


def rescore(packet: Path, cache: Path, owl_weights: Path, clip_weights: Path) -> dict:
    owl_sha = file_hash(owl_weights / 'model.safetensors')
    clip_sha = file_hash(clip_weights / 'model.safetensors')
    locks = vh.read(vh.ROOT / 'reports/m5_v18_dev/lock.json')['checkpoints']
    require(owl_sha == locks['owl'], f'OWLv2 checkpoint mismatch: {owl_sha}')
    require(clip_sha == locks['clip'], f'CLIP checkpoint mismatch: {clip_sha}')

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    owl = OWLv2('cpu', str(owl_weights))
    clip = CLIPScorer('cpu', str(clip_weights))

    stages = {}
    with ZipFile(packet) as outer:
        for stage in ('h8', 'paper'):
            slot_discrepancies = []
            all_rows = []
            max_abs_diff = dict.fromkeys(vh.EXTENDED_METRICS, 0.0)
            with ZipFile(BytesIO(outer.read(f'{stage}_results.zip'))) as inner:
                index_rows = vh.read(cache / stage / 'index.json')['rows']
                for row in index_rows:
                    sid, seed = row['sid'], row['seed']
                    scene = load_scene(row['scene_path'])
                    obj_prompts = [f'a photo of a {o.phrase}' for o in scene.objects]
                    eval_rec = json.loads(inner.read(f'{stage}/evaluation/{sid}.json'))
                    reported_rows = [r for r in eval_rec['rows'] if r['seed'] == seed]
                    eq_row = next(e for e in eval_rec['equal'] if e['seed'] == seed)

                    obs_by_label = {}
                    for label, prop in row['proposals'].items():
                        path = Path(prop['path'])
                        require(file_hash(path) == prop['sha256'], f'Tampered proposal PNG: {path}')
                        with Image.open(path) as im:
                            rgb = np.asarray(im.convert('RGB'))
                        dets = owl(rgb, [o.cls for o in scene.objects], thr=0.30)
                        c = consistency(scene, dets, 0.10)
                        opr30 = float(consistency(scene, dets, 0.30)['opr'])
                        opr50 = float(consistency(scene, dets, 0.50)['opr'])
                        g_clip = float(clip.score([rgb], [scene.caption])[0])
                        crops = [_crop(rgb, o.box) for o in scene.objects]
                        o_clip = float(np.mean(clip.score(crops, obj_prompts)))
                        slots = [i for i, (j, _) in enumerate(c['matched']) if j >= 0]
                        metrics_obs = dict(
                            **{m: float(c[m]) for m in vh.study.METRICS},
                            opr_iou30=opr30,
                            opr_iou50=opr50,
                            global_clip=g_clip,
                            obj_clip=o_clip,
                        )
                        obs_by_label[label] = (metrics_obs, slots)

                        arm_names = []
                        if label == 'primary':
                            arm_names.append(vh.REFERENCE)
                        if label == row['selected']:
                            arm_names.append(vh.CANDIDATE)
                        for arm in arm_names:
                            rep = next(r for r in reported_rows if r['method'] == arm)
                            rep_slots = json.loads(rep['matched_slots'])
                            if slots != rep_slots:
                                slot_discrepancies.append(dict(
                                    sid=sid, seed=prop['seed'], arm=arm, cpu_slots=slots, colab_slots=rep_slots,
                                ))
                            for m in max_abs_diff:
                                max_abs_diff[m] = max(max_abs_diff[m], abs(metrics_obs[m] - float(rep[m])))

                        all_rows.append(dict(
                            sid=sid,
                            output_seed=seed,
                            proposal_seed=prop['seed'],
                            proposal=label,
                            selected=(label == row['selected']),
                            png_sha256=prop['sha256'],
                            n_obj=scene.n,
                            n_preserved=len(slots),
                            slots=slots,
                            **metrics_obs,
                        ))

                    cpu_uniform = 0.5 * (obs_by_label['primary'][0]['opr'] + obs_by_label['auxiliary'][0]['opr'])
                    if abs(cpu_uniform - float(eq_row['uniform_opr'])) > 1e-9:
                        slot_discrepancies.append(dict(
                            sid=sid, seed=seed, arm='uniform_pair',
                            cpu_uniform_opr=float(cpu_uniform), colab_uniform_opr=float(eq_row['uniform_opr']),
                        ))
                    print(stage, sid, seed, flush=True)

            selected_rows = [r for r in all_rows if r['selected']]
            by_scene = {}
            for r in selected_rows:
                by_scene.setdefault(r['sid'], []).append(r['opr'])
            cpu_stage_opr = float(np.mean([np.mean(v) for v in by_scene.values()]))
            stages[stage] = dict(
                pngs_scored=len(all_rows),
                cpu_selected_opr=cpu_stage_opr,
                discrepancies=slot_discrepancies,
                max_abs_metric_differences=max_abs_diff,
                rows=all_rows,
            )

    return dict(
        packet_sha256=file_hash(packet),
        owl_sha256=owl_sha,
        clip_sha256=clip_sha,
        device='cpu',
        torch=str(torch.__version__),
        stages=stages,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('packet', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('owl_weights', type=Path)
    p.add_argument('clip_weights', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    res = rescore(a.packet, a.cache, a.owl_weights, a.clip_weights)
    atomic_json(a.out, res)
    for st, info in res['stages'].items():
        print(st, 'PNGs:', info['pngs_scored'], 'CPU OPR:', f"{info['cpu_selected_opr']:.6f}",
              'discrepancies:', len(info['discrepancies']),
              'max_diff:', info['max_abs_metric_differences'])
