"""Exercise selective dense donor routing and acceptance with deterministic CPU fixtures."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from ocsd import dense_study
from ocsd.data import QD_CLASSES
from ocsd.sketch import Scene, SceneObject, square_crop
from tools import routed_generation as routed


def grid_scene():
    objects = []
    for i, cls in enumerate(('cat', 'dog', 'cow', 'tree', 'bus', 'car', 'duck', 'horse')):
        x, y = 25 + i % 4 * 110, 85 + i // 4 * 145
        mask = np.zeros((512, 512), bool)
        mask[y:y + 50, x:x + 55] = True
        sketch = np.uint8(~mask) * 255
        objects.append(SceneObject(cls, cls, (x, y, x + 55, y + 50), mask, sketch))
    return Scene('fixture', np.min([o.sketch for o in objects], 0), objects, 'in a park', 'animals in a park')


class FixtureClip:
    def text_emb(self, texts):
        # All classes and the scenery share a space. Class index defines the order
        # of unedited slots. Editing the red channel improves the local margin.
        return torch.tensor([[i / 100, 1.] for i in range(len(texts) - 1)] + [[2., 0.]])

    def image_emb(self, imgs):
        return torch.tensor([[1., float(imgs[0][112, 112, 0]) / 255]])


class RoutedGenerationTests(unittest.TestCase):
    def setUp(self):
        self.scene = grid_scene()
        self.cfg = dense_study.configurations(dense_study.references()[0], fixed=True)[dense_study.ALTERNATE]
        self.source = np.zeros((512, 512, 3), np.uint8)
        self.starts = {}
        for seed in (0, 1):
            mode = ('primary', 'alternate')[seed]
            log = dict(sid=self.scene.sid, seed=seed, n_obj=self.scene.n, method=f'ocsd_{mode}_donor',
                       cfg=self.cfg.replace(m5_repair_donor=mode).to_dict(),
                       sha256=f'fixture_{seed}', donor_repair=dict(final_missing_ids=[0]))
            self.starts[seed] = self.source.copy(), log
        self.vis = SimpleNamespace(clip=FixtureClip(), gdino=self.detect,
                                   sam=lambda im, box: np.zeros(im.shape[:2], bool))

    def detect(self, im, labels, *, thr):
        if thr == .25:  # force production crop box and SAM-mask fallbacks
            return []
        rows = []
        for slot, obj in enumerate(self.scene.objects):
            x, y = obj.box[:2]
            if slot > 0 or im[y + 25, x + 27, 0] > 0:
                rows.append(dict(cls=obj.cls, box=obj.box, score=.8))
        return rows

    def test_pair_reuses_raw_draws_and_both_gates_keep_previous_matches(self):
        engine = SimpleNamespace(lora=Mock(), control_tensor=lambda x: x)
        for rule in ('clip', 'strict'):
            with self.subTest(rule=rule), patch.object(routed, 'sample', return_value=[
                    np.full((512, 512, 3), 240, np.uint8)]) as sampler:
                results = routed.run_scene(engine, self.vis, self.scene, self.cfg, self.starts,
                                           acceptance=rule, extra_slot_budget=3)
                expected = sorted(range(1, self.scene.n),
                                  key=lambda i: sorted(QD_CLASSES.values()).index(self.scene.objects[i].cls))[:3]
                self.assertEqual(len(sampler.call_args_list), 1 + len(expected))
                self.assertEqual([call.args[2][0] for call in sampler.call_args_list],
                                 [1, *(17 * i + 1 for i in expected)])
                for seed, result in results.items():
                    audit = result['audit']
                    self.assertIn('entire subject visible', sampler.call_args.args[1][0])
                    self.assertTrue(audit['stage1']['accepted'])
                    self.assertEqual(audit['stage1']['new_donor_slots'], [0] if seed == 0 else [])
                    self.assertEqual(audit['selected'], expected)
                    self.assertEqual(audit['stage2_new_donor_slots'], sorted(expected) if seed == 0 else [])
                    last = self.scene.objects[expected[-1]].mask
                    np.testing.assert_array_equal(result['first_two'][last], result['baseline'][last])
                    full = np.any(result['candidate'][last] != result['first_two'][last])
                    self.assertEqual(bool(full), rule == 'clip')
                    self.assertTrue(all(r['fallback_mask'] and r['fallback_box'] for r in audit['donors']))
                    self.assertEqual([step['accepted'] for step in audit['steps']], [rule == 'clip'] * 3)
                    changed = np.any(result['candidate'] != result['baseline'], axis=-1)
                    self.assertEqual(bool(changed.any()), rule == 'clip')
                    if rule == 'clip':
                        protected = [o.mask for i, o in enumerate(self.scene.objects) if i not in expected]
                        self.assertFalse(np.any(changed & np.any(protected, axis=0)))
                    json.dumps(audit, allow_nan=False)
                np.testing.assert_array_equal(results[0]['candidate'], results[1]['candidate'])

    def test_margin_matches_frozen_router_and_protects_against_retention_loss(self):
        classes = sorted(set(QD_CLASSES.values()))
        margins = routed._Margins(self.vis.clip, self.scene)
        obj = self.scene.objects[0]
        crop, _ = square_crop(self.source, obj.box, 224, margin=.12)
        scores = (self.vis.clip.image_emb([crop]) @ margins.text.T)[0].numpy()
        i = classes.index(obj.cls)
        self.assertEqual(margins.score(self.source, obj), float(scores[i] - max(np.delete(scores, i))))
        old = dict(matched=[(0, 1.), (1, .8)], opr=1., miou=.9, ra=1., oce_c=0, n_in=2)
        after = dict(old, matched=[(0, 1.), (-1, 0.)])
        self.assertFalse(routed._transition(old, after, dict(changed_pixels=100), local_margin=(0., 1.)))
        self.assertFalse(routed._transition(old, old, dict(changed_pixels=0), local_margin=(0., 1.)))

    def test_archived_h2_two_step_decisions_from_cached_model_observations(self):
        # The H2 tree archived complete GDINO match IDs for every state and the actual
        # local CLIP margins for both sides of each visited transition.
        base = Path(__file__).resolve().parents[1] / 'reports/m5_routing_dev'
        def cases(name):
            rows = json.loads((base / (name + '.json')).read_text())['cases']
            return {(r['sid'], r['seed']): r for r in rows}
        choices, tree, decisions = (cases(x) for x in ('choices', 'clip_accept_tree', 'clip_accept_decisions'))
        self.assertEqual(len(tree), 12)
        for key, graph in tree.items():
            route = choices[key]
            margins = {r['slot']: float(np.float32(r['target_cosine']) - np.float32(r['other_cosine']))
                       for r in route['scores'] if r['eligible']}
            self.assertEqual(routed._ranked_targets(margins, 2), graph['selected'])
            cursor = 'source'
            for step in decisions[key]['steps']:
                self.assertEqual(cursor, step['source_node'])
                old = graph['nodes'][cursor]
                new = graph['nodes'][step['proposal_node']]
                def check(node):
                    slots = set(node['slots'])
                    return dict(matched=[(i, 1.) if i in slots else (-1, 0.) for i in range(graph['n'])],
                                opr=len(slots) / graph['n'], miou=0., ra=1., oce_c=0, n_in=graph['n'])
                actual = routed._transition(check(old), check(new), dict(new['step']),
                                            local_margin=(step['margin_before'], step['margin_after']))
                self.assertEqual(actual, step['accepted'])
                if actual:
                    cursor = step['proposal_node']
            self.assertEqual(graph['nodes'][cursor]['sha256'], decisions[key]['final_sha256'])

    def test_stop_on_stale_selected_missing_slots_before_sampling(self):
        self.starts[0][1]['donor_repair']['final_missing_ids'] = []
        with patch.object(routed, 'sample') as sampler, self.assertRaisesRegex(ValueError, 'original missing'):
            routed.run_scene(None, self.vis, self.scene, self.cfg, self.starts, acceptance='clip')
        sampler.assert_not_called()


if __name__ == '__main__':
    unittest.main()
