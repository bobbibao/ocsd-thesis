"""Unit tests for OCSD v18 grounded naturalness, spoke-hole keying, and zero-clone M5 assignment."""
from types import SimpleNamespace as NS

import cv2
import numpy as np

from tools import grounded_natural as gn


def test_normalize_subject_phrase_dezooms_scale_prefixes_only():
    assert gn.normalize_subject_phrase('cow', 'big cow') == 'cow'
    assert gn.normalize_subject_phrase('tree', 'tall tree') == 'tree'
    assert gn.normalize_subject_phrase('tree', 'small leafy tree') == 'leafy tree'
    assert gn.normalize_subject_phrase('teddy bear', 'golden teddy bear') == 'golden teddy bear'
    assert gn.normalize_subject_phrase('cat', 'brown cat') == 'brown cat'


def test_horizon_ground_profile_elevates_camera_when_ground_objects_are_high():
    sk = np.full((512, 512), 255, dtype=np.uint8)
    objs_high = [
        NS(cls='bicycle', phrase='white bicycle', box=(20.0, 140.0, 120.0, 210.0), mask=sk < 0, sketch=sk),
        NS(cls='bird', phrase='bird', box=(300.0, 80.0, 380.0, 130.0), mask=sk < 0, sketch=sk),
    ]
    sc_park = NS(sid='park_high', n=2, objects=objs_high, bg='in a park', caption='a white bicycle and a bird in a park', sketch=sk)
    prof = gn.scene_ground_profile(sc_park)
    assert prof['elevated'] and prof['min_foot_y'] == 210.0
    prompt, neg = gn.backdrop_prompts_for(sc_park)
    assert 'high distant horizon' in prompt and 'low horizon' in neg

    sc_room = NS(sid='room_high', n=2, objects=objs_high, bg='in a living room', caption='in a living room', sketch=sk)
    p_room, neg_room = gn.backdrop_prompts_for(sc_room)
    assert 'far back wall in the upper third' in p_room and 'drone view' in neg_room


def test_strict_truncation_catches_portrait_bust_and_square_tree_poster():
    clean_u8 = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(clean_u8, (256, 256), 115, 1, -1)
    assert not gn.mask_is_truncated(clean_u8.astype(bool))

    # 12.7% bottom border contact (portrait bust cut at chest, missed by v17's 20% rule) is caught by v18
    bust = clean_u8.astype(bool).copy()
    bust[360:512, 225:290] = True  # ~12.7% of bottom edge > 10%
    assert gn.mask_is_truncated(bust)

    # 88% bounding-box fill (square tree poster, missed by v17's 91% rule) is caught by v18
    poster = np.zeros((512, 512), dtype=bool)
    poster[120:360, 130:370] = True
    poster[120:135, 130:145] = False  # ~99% fill -> > 0.86
    assert gn.mask_is_truncated(poster)


def test_clean_studio_holes_makes_bicycle_wheel_interior_transparent():
    rgb = np.full((128, 128, 3), 215, dtype=np.uint8)  # light gray studio backdrop
    mask = np.zeros((128, 128), dtype=bool)
    # Draw white/dark bicycle wheel ring (radius 34, thickness 6), but SAM fills entire disk!
    wheel_disk = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(wheel_disk, (64, 64), 34, 1, -1)
    mask = wheel_disk > 0
    cv2.circle(rgb, (64, 64), 32, (40, 40, 40), 5)  # dark tire rim, gray studio center trapped inside

    alpha_bike = gn.clean_studio_holes(rgb, mask, 'bicycle')
    # Tire rim stays opaque (>220), trapped gray wheel center becomes nearly transparent (<40)
    assert alpha_bike[64, 32] > 220
    assert alpha_bike[64, 64] < 40

    # Non-spoked animal with gray fur in center stays 100% opaque
    alpha_dog = gn.clean_studio_holes(rgb, mask, 'dog')
    assert alpha_dog[64, 64] == 255


def test_zero_clone_tracking_counts_duplicate_canonical_exemplars():
    sk = np.full((64, 64), 255, dtype=np.uint8)
    sc = NS(
        sid='clones', n=3, sketch=sk,
        objects=[
            NS(cls='dog', phrase='big dog', box=(0, 0, 20, 20)),
            NS(cls='dog', phrase='dog', box=(20, 0, 40, 20)),
            NS(cls='dog', phrase='big dog', box=(40, 0, 60, 20)),
        ],
    )
    banks = [
        [dict(kind='canonical', index=0, truncated=False), dict(kind='canonical', index=1, truncated=False)],
        [dict(kind='canonical', index=0, truncated=False), dict(kind='canonical', index=1, truncated=False)],
        [dict(kind='sketch', index=0, truncated=False), dict(kind='canonical', index=0, truncated=False)],
    ]
    clean_dup, uniq_dup = gn._count_clean_and_unique(sc, banks, [0, 0, 1])
    assert clean_dup == 3 and uniq_dup == 1  # 2 duplicates of ('dog', 'dog', 0)

    clean_ok, uniq_ok = gn._count_clean_and_unique(sc, banks, [0, 1, 0])
    assert clean_ok == 3 and uniq_ok == 3  # zero clones!


def test_h8_gate_requires_strictly_above_88_percent_and_zero_clones():
    import json
    from pathlib import Path
    import pandas as pd
    from tools import v18_holdout as vh

    paths = [Path(f'/tmp/h8_qd_8p_simple_00{i}') for i in range(2)]
    sids = [p.name for p in paths]
    eq = {'uniform_pair_opr': 0.90, 'selected_opr': 0.90, 'delta': 0.0, 'ci95': [0.0, 0.0]}

    def make_recs(clone_count: int):
        return [
            {
                'rows': {
                    str(s): {
                        'selected': 'primary',
                        'internal': {
                            'primary': {
                                'mean_sketch_iou': 0.50,
                                'sketch_guided_count': 6,
                                'clean_non_truncated_count': 10,
                                'clone_count': clone_count,
                            }
                        },
                    }
                    for s in (0, 1)
                }
            }
            for _ in sids
        ]

    # 85.0% (< 88.0%) must NOT pass H8 gate
    rows_85 = [
        dict(
            sid=sid, method=arm, seed=seed, n_obj=10, n_preserved=(9 if seed == 0 else 8),
            matched_slots=json.dumps(list(range(9 if seed == 0 else 8))),
            opr=(0.9 if seed == 0 else 0.8), miou=0.7, ra=0.9, count_acc=0.0,
            opr_iou30=0.85, opr_iou50=0.80, global_clip=31.0, obj_clip=26.0,
        )
        for sid in sids for seed in (0, 1) for arm in vh.ARMS
    ]
    assert not vh.summarize_stage(pd.DataFrame(rows_85), paths, make_recs(0), eq, 'h8')['passed']

    # 90.0% (> 88.0%) WITH clones > 0 must NOT pass H8 gate
    rows_90 = [
        dict(
            sid=sid, method=arm, seed=seed, n_obj=10, n_preserved=9,
            matched_slots=json.dumps(list(range(9))),
            opr=0.9, miou=0.72, ra=0.92, count_acc=0.0,
            opr_iou30=0.90, opr_iou50=0.85, global_clip=31.5, obj_clip=26.2,
        )
        for sid in sids for seed in (0, 1) for arm in vh.ARMS
    ]
    assert not vh.summarize_stage(pd.DataFrame(rows_90), paths, make_recs(1), eq, 'h8')['passed']

    # 90.0% (> 88.0%) WITH zero clones passes H8 gate
    assert vh.summarize_stage(pd.DataFrame(rows_90), paths, make_recs(0), eq, 'h8')['passed']


def test_isolated_colab_bundle_h8_and_paper_pipeline():
    import hashlib
    from io import BytesIO
    from pathlib import Path
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile
    from tools import make_v18_notebook

    raw = make_v18_notebook.bundle()
    sha = hashlib.sha256(raw).hexdigest()
    bundle_file = make_v18_notebook.ROOT / make_v18_notebook.BUNDLES / f'{sha}.zip'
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
from tools import v18_holdout as vh

drive = Path('drive_out')

def fake_render(folder, shared_lib, paths, cfg):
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
                    'objective': [sc.n, sc.n, sc.n, sc.n, 0.7 + 0.01 * p_seed],
                    'global_clip_score': 32.0,
                    'clean_non_truncated_count': sc.n,
                    'clone_count': 0,
                    'sketch_guided_count': (2 * sc.n) // 3,
                    'mean_sketch_iou': 0.45,
                    'swaps': [],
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
        atomic_json(dec_p, {'sid': sc.sid, 'policy_lock': vh.gn.POLICY_LOCK, 'rows': rows})
        receipts.append(vh.verify_scene_decisions(folder, sc.sid))
    vh.freeze(folder / 'candidate_decisions.json', receipts)
    return receipts

class FakeCLIP:
    def score(self, imgs, texts):
        return np.full(len(imgs), 31.5, dtype=np.float32)

class FakeVision:
    def __init__(self, *a, **kw):
        self.clip = FakeCLIP()
    def owlv2(self, img, classes, thr=0.30):
        return []
    def unload(self, *a):
        pass

orig_consistency = vh.consistency
def perfect_consistency(scene, dets, iou_thr=0.10):
    fake_dets = [{'cls': o.cls, 'score': 0.95, 'box': o.box} for o in scene.objects]
    return orig_consistency(scene, fake_dets, iou_thr)

with patch.object(torch.cuda, 'is_available', return_value=True), \
     patch.object(vh, 'render_stage', side_effect=fake_render), \
     patch('ocsd.vision.Vision', FakeVision), \
     patch.object(vh, 'consistency', side_effect=perfect_consistency):
    h8_zip = vh.run(drive, 'h8')
    assert h8_zip.exists()
    h8_rep = json.loads((h8_zip.parent / 'report.json').read_bytes())
    assert h8_rep['passed'] and h8_rep['opr'] > 0.99 and h8_rep['naturalness']['clone_rate'] == 0.0
    paper_zip = vh.run(drive, 'paper')
    assert paper_zip.exists()
    paper_rep = json.loads((paper_zip.parent / 'report.json').read_bytes())
    assert paper_rep['passed'] and paper_rep['benchmark']['first_including_v17']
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
        assert res.returncode == 0, f'Isolated Colab 18 simulation failed:\\nSTDOUT:\\n{res.stdout}\\nSTDERR:\\n{res.stderr}'


