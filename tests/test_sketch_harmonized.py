"""Unit tests for OCSD v17 sketch-harmonized components and H7 confirmation workflow."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from ocsd.provenance import file_hash
from tools import sketch_harmonized as sh
from tools import v17_holdout as vh


def _dummy_scene():
    sk = np.full((64, 64), 255, dtype=np.uint8)
    m0 = np.zeros((64, 64), dtype=bool)
    m0[10:36, 8:30] = True
    m1 = np.zeros((64, 64), dtype=bool)
    m1[20:52, 24:54] = True
    objs = [
        NS(cls='cat', phrase='brown cat', box=(8.0, 10.0, 30.0, 36.0), mask=m0, sketch=sk),
        NS(cls='dog', phrase='white dog', box=(24.0, 20.0, 54.0, 52.0), mask=m1, sketch=sk),
    ]
    return NS(sid='syn_scene', n=2, objects=objs, bg='in a living room', caption='a brown cat and a white dog', sketch=sk, relations=[])


def test_clean_bg_phrase_strips_prepositions():
    assert sh.clean_bg_phrase('in a living room') == 'a living room'
    assert sh.clean_bg_phrase('on a sandy beach') == 'a sandy beach'
    assert sh.clean_bg_phrase('  ') == 'an open natural outdoor landscape'


def test_mask_is_truncated_detects_full_bleed_edge_slice_and_solid_rectangle():
    import cv2
    clean_u8 = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(clean_u8, (256, 256), 110, 1, -1)
    clean = clean_u8.astype(bool)
    assert not sh.mask_is_truncated(clean)

    # Solid rectangular block (>91% of its bounding box) is caught as framed/background bleed
    solid_rect = np.zeros((512, 512), dtype=bool)
    solid_rect[120:380, 140:360] = True
    assert sh.mask_is_truncated(solid_rect)

    sliced = clean.copy()
    sliced[100:420, :3] = True  # >60% of left edge
    assert sh.mask_is_truncated(sliced)

    full_bleed = np.ones((512, 512), dtype=bool)
    assert sh.mask_is_truncated(full_bleed)


def test_visibility_aware_placement_avoids_foreground_occluder():
    # Target box wide [10..50], sketch mask spans [10..50], occluder covers right side [30..50]
    sketch_m = np.zeros((64, 64), dtype=bool)
    sketch_m[20:40, 10:50] = True
    occ = np.zeros((64, 64), dtype=bool)
    occ[18:45, 30:52] = True
    rgb = np.full((32, 32, 3), 180, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=bool)
    mask[4:28, 8:24] = True  # narrow tall object -> horizontal slack inside [10..50]
    fit = sh.fit_visible_sketch(rgb, mask, (10, 20, 50, 40), sketch_m, occ)
    assert fit is not None
    # Object should shift toward the unoccluded left half (x close to 10, not 35)
    assert fit['x'] <= 15 and fit['vis_frac'] > 0.8


def test_composite_layers_and_choose_proposal_tie_breaks_to_primary():
    bg = np.full((64, 64, 3), 200, dtype=np.uint8)
    sc = _dummy_scene()
    occ = np.zeros((64, 64), dtype=bool)
    rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
    m = np.zeros((32, 32), dtype=bool)
    m[4:28, 4:28] = True
    fit0 = sh.fit_visible_sketch(rgb, m, sc.objects[0].box, sc.objects[0].mask, occ)
    fit1 = sh.fit_visible_sketch(rgb, m, sc.objects[1].box, sc.objects[1].mask, occ)
    out = sh.composite_layers(sh.apply_optical_dof(bg), {0: fit0, 1: fit1}, [0, 1])
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8

    p_tie = {0: (out, {'objective': [8, 8, 0.5]}), 2: (out, {'objective': [8, 8, 0.5]})}
    assert sh.choose_proposal(p_tie, 0) == 0
    p_win = {0: (out, {'objective': [7, 8, 0.5]}), 2: (out, {'objective': [8, 8, 0.4]})}
    assert sh.choose_proposal(p_win, 0) == 2


def test_h7_gate_requires_strictly_above_85_percent():
    paths = [Path(f'/tmp/h7_qd_8p_simple_00{i}') for i in range(2)]
    sids = [p.name for p in paths]
    recs = [
        {'rows': {str(s): {'selected': 'primary', 'internal': {'primary': {'mean_sketch_iou': 0.5, 'sketch_guided_count': 5}}} for s in (0, 1)}}
        for _ in sids
    ]
    eq = {'uniform_pair_opr': 0.85, 'selected_opr': 0.85, 'delta': 0.0, 'ci95': [0.0, 0.0]}

    # Exact 85.0% (17/20 = 0.85) must NOT pass strict >0.85 gate
    rows_85 = []
    for sid in sids:
        for seed in (0, 1):
            for arm in vh.ARMS:
                n_pres = 9 if seed == 0 else 8
                rows_85.append(dict(
                    sid=sid, method=arm, seed=seed, n_obj=10, n_preserved=n_pres,
                    matched_slots=json.dumps(list(range(n_pres))),
                    opr=n_pres / 10, miou=0.7, ra=0.9, count_acc=0.0,
                ))
    res_85 = vh.summarize_stage(pd.DataFrame(rows_85), paths, recs, eq, 'h7')
    assert not res_85['passed']

    # 90.0% (9/10) with positive/zero delta passes
    rows_90 = []
    for sid in sids:
        for seed in (0, 1):
            for arm in vh.ARMS:
                n_pres = 9 if arm == vh.CANDIDATE else 8
                rows_90.append(dict(
                    sid=sid, method=arm, seed=seed, n_obj=10, n_preserved=n_pres,
                    matched_slots=json.dumps(list(range(n_pres))),
                    opr=n_pres / 10, miou=0.72, ra=0.92, count_acc=0.0,
                ))
    res_90 = vh.summarize_stage(pd.DataFrame(rows_90), paths, recs, eq, 'h7')
    assert res_90['passed']


def test_isolated_colab_bundle_h7_and_paper_pipeline():
    import hashlib
    from io import BytesIO
    import subprocess
    import sys
    from zipfile import ZipFile
    from tools import make_v17_notebook

    raw = make_v17_notebook.bundle()
    sha = hashlib.sha256(raw).hexdigest()
    bundle_file = make_v17_notebook.ROOT / make_v17_notebook.BUNDLES / f'{sha}.zip'
    assert bundle_file.exists() and bundle_file.read_bytes() == raw

    driver = """
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from ocsd.data import load_scene
from ocsd.provenance import atomic_json, file_hash
from tools import v17_holdout as vh

drive = Path('drive_out')

def fake_render(folder, shared_cache, paths, cfg):
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    receipts = []
    for p in paths:
        sc = load_scene(str(p))
        rows = {}
        for seed in (0, 1):
            hashes = {}
            internal = {}
            for label, p_seed, kind in [('primary', seed, vh.REFERENCE), ('auxiliary', seed + 2, 'auxiliary')]:
                out_p = vh.image_path(folder, sc.sid, p_seed, kind)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb + p_seed).save(out_p)
                hashes[label] = file_hash(out_p)
                internal[label] = {
                    'objective': [sc.n, sc.n, 0.5 + 0.01 * p_seed],
                    'sketch_guided_count': sc.n // 2,
                    'mean_sketch_iou': 0.45,
                    'swaps': 1,
                }
            dst_p = vh.image_path(folder, sc.sid, seed, vh.CANDIDATE)
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb + seed + 2).save(dst_p)
            rows[str(seed)] = {
                'reference': hashes['primary'],
                'candidate': hashes['auxiliary'],
                'selected': 'auxiliary',
                'auxiliary_seed': seed + 2,
                'sample_hashes': hashes,
                'internal': internal,
            }
        dec_p = folder / 'candidate_decisions' / f'{sc.sid}.json'
        atomic_json(dec_p, {'sid': sc.sid, 'policy_lock': vh.sh.POLICY_LOCK, 'rows': rows})
        receipts.append(vh.verify_scene_decisions(folder, sc.sid))
    vh.freeze(folder / 'candidate_decisions.json', receipts)
    return receipts

class FakeVision:
    def __init__(self, *a, **kw):
        self._scenes = {}
    def owlv2(self, img, classes, thr=0.30):
        # Return high-confidence boxes matching any 512x512 scene layout
        return [NS(cls=c, score=0.9, box=(20 + 15 * i, 20 + 15 * i, 120 + 15 * i, 120 + 15 * i)) for i, c in enumerate(classes)]
    def unload(self, *a):
        pass

# Match exact scene boxes dynamically by patching consistency
orig_consistency = vh.consistency
def perfect_consistency(scene, dets, iou_thr=0.10):
    fake_dets = [{'cls': o.cls, 'score': 0.95, 'box': o.box} for o in scene.objects]
    return orig_consistency(scene, fake_dets, iou_thr)

with patch.object(torch.cuda, 'is_available', return_value=True), \
     patch.object(vh, 'render_stage', side_effect=fake_render), \
     patch('ocsd.vision.Vision', FakeVision), \
     patch.object(vh, 'consistency', side_effect=perfect_consistency):
    h7_zip = vh.run(drive, 'h7')
    assert h7_zip.exists()
    h7_rep = json.loads((h7_zip.parent / 'report.json').read_bytes())
    assert h7_rep['passed'] and h7_rep['opr'] > 0.99
    paper_zip = vh.run(drive, 'paper')
    assert paper_zip.exists()
    paper_rep = json.loads((paper_zip.parent / 'report.json').read_bytes())
    assert paper_rep['passed'] and paper_rep['benchmark']['first_including_plate_v1']
"""
    with TemporaryDirectory() as tmp:
        colab_dir = Path(tmp) / 'project'
        with ZipFile(BytesIO(raw)) as z:
            z.extractall(colab_dir)
        res = subprocess.run(
            [sys.executable, '-c', driver],
            cwd=colab_dir,
            env={'PATH': '', 'PYTHONPATH': str(colab_dir)},
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f'Isolated Colab simulation failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'

