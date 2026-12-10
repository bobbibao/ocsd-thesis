"""Unit tests for canonical library, clean-plate M5 refinement, and locked refinement replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
import json

import numpy as np
import pandas as pd
from PIL import Image

from ocsd.provenance import file_hash
from tools import canonical_library as lib
from tools import canonical_plate as plate
from tools import canonical_repair as repair
from tools import ocsd_refinement_replay as replay


def _scene(boxes):
    objs = []
    for i, (cls, phrase, box) in enumerate(boxes):
        mask = np.zeros((64, 64), dtype=np.uint8)
        x0, y0, x1, y1 = box
        mask[y0:y1, x0:x1] = 1
        objs.append(NS(cls=cls, phrase=phrase, box=list(box), mask=mask))
    return NS(sid='synthetic', n=len(objs), objects=objs)


def test_seed_for_is_deterministic_and_validates():
    s0 = lib.seed_for('brown cat', 0)
    s1 = lib.seed_for('brown cat', 1)
    assert isinstance(s0, int) and s0 != s1
    assert s0 == lib.seed_for('brown cat', 0)
    for bad in (('', 0), ('   ', 0), ('cat', 2), ('cat', True)):
        try:
            lib.seed_for(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Accepted invalid request {bad}')


def test_clean_background_protects_all_unedited_boxes():
    scene = _scene([
        ('cat', 'brown cat', (4, 4, 28, 28)),
        ('dog', 'black dog', (20, 20, 48, 48)),
        ('bird', 'white bird', (40, 4, 60, 24)),
    ])
    rng = np.random.default_rng(7)
    src = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    cleaned, region = plate.clean_background(src, scene, {0})
    # Protected boxes (1 and 2) and outside pixels must remain byte-identical.
    for protected_slot in (1, 2):
        box = plate.box_mask(scene.objects[protected_slot], (64, 64))
        assert not (region & box).any()
        assert np.array_equal(cleaned[box], src[box])
    assert np.array_equal(cleaned[~region], src[~region])


def test_plate_objective_and_strengths_ordering():
    ev_low = {'views': [[(0.20, 0.50), (0.80, 0.80)], [(0.20, 0.50), (0.80, 0.80)]]}
    ev_high = {'views': [[(0.70, 0.70), (0.80, 0.80)], [(0.70, 0.70), (0.80, 0.80)]]}
    rob_low, _ = repair.strengths(ev_low)
    rob_high, _ = repair.strengths(ev_high)
    assert list(rob_low) == [False, True]
    assert list(rob_high) == [True, True]
    assert plate.objective(ev_high, [0.05, 0.05]) > plate.objective(ev_low, [0.05, 0.05])


def test_refinement_replay_gate_resume_and_tamper_checks():
    for gain in (False, True):
        with TemporaryDirectory() as temp:
            t = Path(temp)
            out = t / 'out'
            weights = t / 'weights'
            weights.mkdir()
            (weights / 'model.safetensors').write_bytes(b'fixture')
            lock = t / 'lock.json'
            lock.write_text('{}')
            man = t / 'manifest.json'
            man.write_text('{}')
            xs = []
            for sid in ('synthetic0', 'synthetic1'):
                for seed in (0, 1):
                    src = t / f'{sid}_{seed}_src.png'
                    dst = t / f'{sid}_{seed}_dst.png'
                    Image.new('RGB', (512, 512), (7, 0, 0)).save(src)
                    Image.new('RGB', (512, 512), (9 if gain else 7, 0, 0)).save(dst)
                    r = dict(source_sha256=file_hash(src), final_sha256=file_hash(dst))
                    cpu = dict(slots=list(range(7)), opr=0.7, miou=0.1, ra=1.0, count_acc=1.0)
                    xs.append((NS(sid=sid, n=10), seed, r, src, dst, cpu))
            hist = pd.DataFrame([
                dict(
                    sid=s.sid,
                    seed=k,
                    method=arm,
                    n_obj=s.n,
                    n_preserved=7,
                    matched_slots=json.dumps(c['slots']),
                    **{m: c[m] for m in replay.study.METRICS},
                )
                for s, k, r, src, dst, c in xs
                for arm in (replay.old.REFERENCE, replay.old.CANDIDATE)
            ])

            def vals(m, s, img):
                n = int(img[0, 0, 0])
                return dict(
                    opr=n / 10,
                    miou=0.1,
                    ra=1.0,
                    count_acc=1.0,
                    n_preserved=n,
                    matched_slots=json.dumps(list(range(n))),
                )

            with (
                patch.object(replay, 'stage_inputs', return_value=(xs, hist)),
                patch.object(replay, 'OWL_SHA', file_hash(weights / 'model.safetensors')),
                patch('ocsd.vision.OWLv2'),
                patch.object(replay, 'slot_values', side_effect=vals) as model,
            ):
                res = replay.process('h6', t, man, lock, out, weights)
                assert res['passed'] == gain and res['gained'] == (8 if gain else 0)
                calls = model.call_count
                assert replay.process('h6', t, man, lock, out, weights, cached_only=True) == res
                assert model.call_count == calls
                if not gain:
                    try:
                        replay.process('paper', t, man, lock, out, weights)
                    except ValueError as err:
                        assert 'Paper stage requires' in str(err)
                    else:
                        raise AssertionError('Paper opened despite failing H6 gate')
                (out / 'h6/per_image.csv').write_bytes(b'corrupt')
                try:
                    replay.process('h6', t, man, lock, out, weights, cached_only=True)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Tampered CSV allowed')
