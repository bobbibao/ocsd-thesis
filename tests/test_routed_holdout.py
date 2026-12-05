"""CPU fixtures for the H4 promotion gate, per-slot score locks and paper comparison."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from PIL import Image

from ocsd.vision import Vision
from tools import routed_holdout as run

route_production = run.route


class RoutedHoldoutTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.drive = Path(stack.enter_context(TemporaryDirectory()))
        self.rule = dict(budget=4, acceptance='clip', reference=run.BASE)
        self.selection = self.drive/'selection.json'
        run.atomic_json(self.selection, self.rule)
        stack.enter_context(patch.dict(run.MODEL_REVISIONS, clear=True))
        stack.enter_context(patch('torch.cuda.is_available', return_value=True))
        stack.enter_context(patch('torch.cuda.get_device_name', return_value='fixture'))
        stack.enter_context(patch.object(run.donor_holdout, 'render'))
        self.ablate_tie = False

        def choices(folder, paths):
            return [dict(sid=p.name, seed=seed, two_render_seconds=3.) for p in paths for seed in (0, 1)]

        stack.enter_context(patch.object(run.donor_holdout, 'select_from_outputs', side_effect=choices))
        stack.enter_context(patch.object(run, 'route', side_effect=self.route_fixture))

    def route_fixture(self, folder, paths, choices, cfg, rule):
        receipts = []
        for p in paths:
            n = run.read(p/'scene.json')['n_obj']
            case = [r for r in choices if r['sid'] == p.name]
            rec = dict(sid=p.name, choice_id=run.digest(case), images={}, audits={}, route_seconds=2.)
            for seed in run.study.SEEDS:
                rec['audits'][str(seed)] = dict(sid=p.name, seed=seed, stage1={'seconds': .1}, stage2_seconds=.2,
                                               redraw_seconds=.3 * rule.get('redraw',False),
                                               align_seconds=.4 * rule.get('align',False))
                files = {}
                # The fixture image encodes the number of detections returned by our stub model.
                before = n - 1 if rule.get('redraw',False) else n
                after = n - 1 if rule.get('align',False) else n
                amounts = [(run.BASE, n - 2), (run.TWO, n - 1), (run.BEFORE_REDRAW, before),
                           (run.AFTER_REDRAW, after), (run.CANDIDATE, n)]
                for arm, kept in amounts:
                    if self.ablate_tie and arm == rule['reference']:
                        kept = n
                    png = folder/'finals'/arm/f'{p.name}_s{seed}.png'
                    png.parent.mkdir(exist_ok=True, parents=True)
                    Image.new('RGB', (512, 512), (kept, 0, 0)).save(png)
                    files[arm] = run.file_hash(png)
                rec['images'][str(seed)] = files
            run.atomic_json(folder/'decisions'/(p.name+'.json'), rec)
            receipts.append(rec)
        return receipts

    def score_with_fixture(self):
        stack = ExitStack()
        scene_holder = {}
        load = run.load_scene
        def current_scene(path):
            scene = scene_holder['scene'] = load(path)
            return scene
        def detect(image, classes, thr):
            self.assertEqual(thr, .30)
            objects = scene_holder['scene'].objects
            self.assertEqual(classes, [o.cls for o in objects])
            return [dict(cls=o.cls, box=o.box, score=1.) for o in objects[:image[0, 0, 0]]]
        fake = Mock(spec=Vision)
        fake.owlv2.side_effect = detect
        stack.enter_context(patch.object(run, 'load_scene', side_effect=current_scene))
        stack.enter_context(patch('ocsd.vision.Vision', return_value=fake))
        return stack

    def test_gate_and_paper_use_complete_matched_scores(self):
        with self.score_with_fixture(), patch.object(run.paper_dense_inputs, 'paper_scenes',
                wraps=run.paper_dense_inputs.paper_scenes) as paper:
            with self.assertRaisesRegex(ValueError, 'Paper'):
                run.run(self.drive, self.selection, 'paper')
            paper.assert_not_called()
            h4 = run.run(self.drive, self.selection).parent
            summary = run.read(h4/'report.json')
            self.assertTrue(summary['passed'])
            self.assertEqual(summary['reference'], run.BASE)
            self.assertEqual(summary['structural_means'][run.CANDIDATE]['miou'], 1.)
            self.assertEqual(summary['structural_means'][run.CANDIDATE]['count_acc'], 1.)
            gate = h4/'report.json'
            original = gate.read_bytes()
            panel = run.run(self.drive, self.selection, 'paper').parent
            self.assertEqual(gate.read_bytes(), original)
            benchmark = run.read(panel/'report.json')
            self.assertEqual(benchmark['passed'], benchmark['benchmark']['achieved'])
            self.assertEqual(set(benchmark['benchmark']['comparisons']), set(run.study.references()[0]['method_labels']))
            self.assertEqual(benchmark['benchmark']['scenes'], 18)
            self.assertEqual(benchmark['counts'][run.CANDIDATE], {'n_preserved':324, 'n_obj':324})
            self.assertEqual(benchmark['h4_report_sha256'], run.file_hash(gate))
            paper.assert_called_once()
            next((h4/'finals'/run.CANDIDATE).glob('*.png')).write_bytes(b'edited')
            with self.assertRaisesRegex(ValueError, 'image'):
                run.run(self.drive, self.selection, 'paper')
            paper.assert_called_once()

    def test_tie_in_registration_and_forged_pass_flag_cannot_open_paper(self):
        self.ablate_tie = True
        with self.score_with_fixture(), patch.object(run.paper_dense_inputs, 'paper_scenes') as paper:
            h4 = run.run(self.drive, self.selection).parent
            report = run.read(h4/'report.json')
            self.assertEqual(report['opr'], 1.)
            self.assertFalse(report['passed'])
            report['passed'] = True
            run.atomic_json(h4/'report.json', report)
            with self.assertRaisesRegex(ValueError, 'Paper'):
                run.run(self.drive, self.selection, 'paper')
            paper.assert_not_called()
            (h4/'per_image.csv').unlink()
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                run.run(self.drive, self.selection, 'paper')
            paper.assert_not_called()

    def test_rejects_incomplete_cached_detector_results_and_malformed_matches(self):
        with self.score_with_fixture():
            h4 = run.run(self.drive, self.selection).parent
            rowsfile = next((h4/'scores').glob('*.json'))
            cached = run.read(rowsfile)
            row = cached['rows'][0]
            full = pd.DataFrame(cached['rows'])
            counts = {row['sid']: row['n_obj']}
            for field, wrong in [('n_preserved', -1), ('matched_slots', '[1,1]'), ('matched_slots', '[true]'),
                                 ('ra', float('nan')), ('n_obj', counts[row['sid']] + 1)]:
                with self.subTest(field=field):
                    altered = full.copy()
                    altered.loc[0, field] = wrong
                    with self.assertRaises(ValueError):
                        run.validate_scores(altered, counts)
            row['miou'] = 0.123
            run.atomic_json(rowsfile, cached)
            with self.assertRaisesRegex(ValueError, 'scores have changed'):
                run.run(self.drive, self.selection)
            cached['rows'].pop()
            run.atomic_json(rowsfile, cached)
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                run.run(self.drive, self.selection)

    def test_framed_reference_gate_and_redraw_ablation_effects(self):
        for align, intermediate in ((False, run.BEFORE_REDRAW), (True, run.AFTER_REDRAW)):
            with self.subTest(align=align), self.score_with_fixture():
                policy = dict(self.rule, redraw=True, align=align)
                run.atomic_json(self.selection, dict(policy, reference=intermediate))
                with self.assertRaisesRegex(ValueError, 'reference'):
                    run.load_protocol(self.selection)
                run.atomic_json(self.selection, policy)
                h4 = run.run(self.drive, self.selection).parent
                report = run.read(h4/'report.json')
                self.assertTrue(report['passed'])
                self.assertEqual(report['reference'], run.BASE)
                self.assertGreater(report['effects'][intermediate]['delta'], 0.)
                self.assertGreater(report['effects'][run.BASE]['delta'], 0.)
                self.assertEqual(set(report['counts']), set(run.LABELS.values()))
                costs = report['shared_path_seconds_excluding_shared_M2_M3']
                self.assertAlmostEqual(costs[run.AFTER_REDRAW] - costs[run.BEFORE_REDRAW], 12 * .3)
                self.assertAlmostEqual(costs[run.CANDIDATE] - costs[run.AFTER_REDRAW], 12 * .4 * align)

    def test_wrapper_flags_snapshots_and_cached_receipts(self):
        path = run.study.pilot_scenes(4)[0]
        choices = []
        outputs = {}
        for seed in run.study.SEEDS:
            stem = self.drive/'outputs/quickdraw/fixture'/f'{path.name}_s{seed}'
            stem.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (512,512), (seed, 1, 2)).save(stem.with_suffix('.png'))
            run.atomic_json(stem.with_suffix('.json'), {'seed': seed})
            choices.append(dict(sid=path.name, seed=seed, selected='fixture',
                                image_sha256=run.file_hash(stem.with_suffix('.png'))))
            row = {k: np.full((512, 512, 3), i, dtype=np.uint8) for i,k in enumerate(run.LABELS)}
            outputs[seed] = dict(row, audit=dict(sid=path.name, seed=seed))
        policy = dict(self.rule, redraw=True, align=True)
        with patch('ocsd.engine.Engine.from_pretrained') as engine, patch('ocsd.vision.Vision'), \
             patch('torch.cuda.empty_cache'), patch.object(run.routed_candidate, 'run_scene', return_value=outputs) as call:
            first = route_production(self.drive, [path], choices, 'config', policy)
            self.assertEqual(call.call_args.kwargs, dict(acceptance='clip', extra_slot_budget=4, redraw=True, align=True))
            self.assertEqual(set(first[0]['images']['0']), set(run.LABELS.values()))
            self.assertEqual(len(set(first[0]['images']['0'].values())), 5)
            self.assertEqual(route_production(self.drive, [path], choices, 'config', policy), first)
            engine.assert_called_once()
            call.assert_called_once()


if __name__ == '__main__':
    unittest.main()
