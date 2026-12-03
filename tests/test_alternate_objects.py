"""Exercise ranked donor retention, cache recovery and the two matched M5(d) arms on CPU."""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import open_clip
import torch

from tiny import make_engine
from ocsd import method
from ocsd.config import OCSDConfig
from ocsd.methods import m2_dir_key, m3_key
from ocsd.runner import Runner
from ocsd.sketch import Scene, SceneObject


def dense_scene():
    objects = []
    for i, label in enumerate(("dog", "cat", "bird", "fish", "house", "tree", "car", "sun")):
        x, y = 3 + (i % 4) * 15, 6 + (i // 4) * 34
        mask = np.zeros((64, 64), bool)
        mask[y:y+12, x:x+12] = True
        sketch = (~mask).astype("uint8") * 255
        objects.append(SceneObject(label, label, (x, y, x+12, y+12), mask, sketch))
    return Scene("eight", np.min([o.sketch for o in objects], axis=0), objects, "outside", "an outdoor scene")


class RankedDonors(unittest.TestCase):
    def setUp(self):
        self.scene = dense_scene()
        self.cfg = OCSDConfig(height=64, width=64, K=4, obj_steps=2, steps=4, S1=1, S2=1, R=2, tau=1,
                              dense_canvas_strength=.25, blend_mode="joint", repair=True, placement_search=False,
                              select_weights=(0., 0., 1.))
        self.eng = SimpleNamespace(lora=Mock(), control_tensor=Mock(), dtype="cpu", compute={},
                                   compute_delta=lambda _: {}, scheduler=SimpleNamespace(config={}))
        self.vis = SimpleNamespace(gdino=lambda im, *a, **kw: [dict(box=(0,0,64,64), score=im[0,0,0]/100)],
                                   sam=lambda im, box: np.ones(im.shape[:2], bool),
                                   clip=SimpleNamespace(score=lambda a,b: [0.]))

    def samples(self, eng, prompts, seeds, *args, **kw):
        return [np.full((64,64,3), value, np.uint8) for value in (12,90,70,90)[:len(seeds)]]

    def test_second_view_budget_ranking_cache_and_scene_coordinates(self):
        base = self.cfg.replace(K=2, m5_repair_donor="alternate")
        framed = base.replace(m2_frame_second=True)
        self.assertNotIn("m2_frame_second", base.to_dict())
        self.assertTrue(framed.to_dict()["m2_frame_second"])
        with self.assertRaisesRegex(ValueError, "K=2"):
            framed.replace(K=3)
        self.assertNotEqual(m2_dir_key(base, 0), m2_dir_key(framed, 0))
        self.assertNotEqual(m3_key(base), m3_key(framed))
        self.eng.control_tensor = lambda rgb, batch=1: torch.from_numpy(rgb).permute(2,0,1)[None].repeat(batch,1,1,1)
        # Keep the sketch mask via the production fallback, but rank the second draw first.
        self.vis.sam = lambda img, box: np.zeros(img.shape[:2], bool)
        with TemporaryDirectory() as path, patch.object(method, "sample", side_effect=self.samples) as sampler:
            runner = Runner(self.eng, self.vis, path)
            _, old, _ = runner._objects("dev", self.scene, base, 0)
            base_calls = sampler.call_args_list.copy()
            sampler.reset_mock()
            key, new, _ = runner._objects("dev", self.scene, framed, 0)
            self.assertEqual(len(base_calls), self.scene.n)
            self.assertEqual(sampler.call_count, self.scene.n)
            for a, b in zip(base_calls, sampler.call_args_list):
                self.assertEqual(a.args[2], b.args[2])
                self.assertEqual(len(b.args[2]), 2)
                self.assertEqual(a.kwargs["steps"], b.kwargs["steps"])
                self.assertEqual(a.args[1][0], b.args[1][0])
                self.assertNotEqual(a.args[1][1], b.args[1][1])
                torch.testing.assert_close(a.args[4][0], b.args[4][0])
                self.assertLess(b.args[4][1].count_nonzero(), b.args[4][0].count_nonzero())
            sampler.reset_mock()
            _, loaded, _ = runner._objects("dev", self.scene, framed, 1)
            sampler.assert_not_called()
            prep = method.Prepared(loaded, method.compose_foreground(self.scene, loaded, framed), None)
            swapped, _ = method._donor_proposal(self.scene, prep, prep, framed, list(range(self.scene.n)))
            for i, entry in enumerate(loaded):
                self.assertEqual((entry.candidate_index, entry.alternate.candidate_index), (1,0))
                self.assertEqual(entry.info, new[i].info)
                self.assertGreater(entry.info.side, entry.alternate.info.side)
                self.assertEqual(entry.alternate.info, old[i].info)
                np.testing.assert_array_equal(entry.alternate.sketch_crop, old[i].sketch_crop)
                self.assertEqual(swapped.objs[i].info, entry.alternate.info)
                np.testing.assert_array_equal(swapped.objs[i].sketch_crop, entry.alternate.sketch_crop)
                self.assertGreater(method.mask_iou(prep.fg[1][i], self.scene.objects[i].mask), .8)
                self.assertGreater(method.mask_iou(swapped.fg[1][i], self.scene.objects[i].mask), .8)
            (Path(runner.obj_dir("dev",key,self.scene.sid))/"altsk_00.png").unlink()
            runner._objects("dev", self.scene, framed, 0)
            self.assertEqual(sampler.call_count, self.scene.n)

    def test_shared_ranked_cache_recovers_missing_and_unchecked_sidecars(self):
        alternate = self.cfg.replace(m5_repair_donor="alternate")
        primary = self.cfg.replace(m5_repair_donor="primary")
        self.assertNotIn("m5_repair_donor", self.cfg.to_dict())
        self.assertEqual(m2_dir_key(primary,0), m2_dir_key(alternate,0))
        self.assertEqual(m3_key(primary), m3_key(alternate))
        with TemporaryDirectory() as path, patch.object(method, "sample", side_effect=self.samples) as sampler:
            runner = Runner(self.eng, self.vis, path)
            key, objs, _ = runner._objects("dev", self.scene, self.cfg, 0)
            self.assertEqual(sampler.call_count, 8)
            for obj in objs:
                self.assertEqual((obj.candidate_index, obj.alternate.candidate_index), (1,3))
            cache = Path(runner.obj_dir("dev",key,self.scene.sid))
            for arm in (primary, alternate):
                _, loaded, _ = runner._objects("dev", self.scene, arm, 0)
                self.assertEqual(sampler.call_count, 8)
                np.testing.assert_array_equal(loaded[4].alternate.img, objs[4].alternate.img)
                np.testing.assert_array_equal(loaded[4].alternate.mask, objs[4].alternate.mask)
            for failure in ("legacy", "unhashed", "corrupt"):
                if failure == "corrupt":
                    (cache/"alt_01.png").write_bytes(b"broken")
                else:
                    meta = json.loads((cache/"objects.json").read_text())
                    if failure == "legacy":
                        meta["objects"][1].pop("alternate")
                    else:
                        meta["checksums"].pop("altmask_01.png")
                    (cache/"objects.json").write_text(json.dumps(meta))
                sampler.reset_mock()
                _, recovered, _ = runner._objects("dev", self.scene, alternate, 0)
                self.assertEqual(sampler.call_count, 8)
                self.assertEqual(recovered[1].alternate.candidate_index, 3)
            sparse = replace(self.scene, objects=self.scene.objects[:3])
            bank = method.object_branch(self.eng, self.vis, sparse, self.cfg)
            self.assertTrue(all(obj.candidate_index == 1 and obj.alternate is None for obj in bank))

    def test_spatial_rescue_preserves_verified_pixels_and_rejects_losses(self):
        torch.set_num_threads(1)
        cfg = self.cfg.replace(K=2)
        scene = self.scene
        detections = [dict(cls=o.cls, box=o.box, score=.9) for o in scene.objects]
        with TemporaryDirectory() as temp:
            bpe = Path(open_clip.__file__).with_name("bpe_simple_vocab_16e6.txt.gz")
            eng = make_engine(temp, bpe, 64)
            # Real M2 sampling and M3 identity training; only the detectors are controlled.
            prep = method.prepare(eng,None,scene,cfg)
            self.assertEqual(len(prep.id_tokens), scene.n)
            for mode in ("primary", "alternate"):
                arm = cfg.replace(m5_repair_donor=mode)
                vis = SimpleNamespace(gdino=Mock(side_effect=[detections[:4], detections[1:], detections]))
                saved = []
                original = method.repair_scene

                def with_mask(*args, **kw):
                    seen = {}
                    result = original(*args, **kw, diagnose=lambda name, im: seen.update({name: im}))
                    before = args[4]
                    editable = seen["edit_mask"][...,0] > 0
                    np.testing.assert_array_equal(before[~editable],result[~editable])
                    for i in range(4):
                        self.assertFalse(np.any(editable & scene.objects[i].mask))
                    saved.append((before.copy(),result.copy()))
                    return result

                log = {}
                with patch.object(method,"repair_scene",side_effect=with_mask):
                    output = method.generate(eng,vis,scene,prep,arm,7,log=log)
                audit = log["donor_repair"]
                self.assertEqual(audit["initial_missing_ids"], [4,5,6,7])
                self.assertEqual(audit["final_missing_ids"], [])
                first, second = audit["attempts"]
                self.assertEqual(first["lost_ids"], [0])
                self.assertFalse(first["accepted"])
                np.testing.assert_array_equal(saved[1][0],saved[0][0])
                self.assertTrue(second["accepted"])
                np.testing.assert_array_equal(output,saved[1][1])
                self.assertEqual(second["recovered_ids"], [4,5,6,7])
                self.assertTrue(all(x["rank"] == (2 if mode=="alternate" else 1) for x in second["donors"]))
                self.assertTrue(all(x>0 for x in second["donor_pixels"].values()))
                self.assertEqual(audit["repair_steps"], 2*audit["max_steps_per_attempt"])
                self.assertEqual(audit["extra_m2_samples"], 0)
            with self.assertRaisesRegex(ValueError, "two ranked M2 crops"):
                method.generate(eng,vis,scene,replace(prep, objs=[replace(o,alternate=None) for o in prep.objs]),
                                arm,7)


if __name__ == "__main__":
    unittest.main()
