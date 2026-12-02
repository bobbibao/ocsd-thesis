"""Regression checks for the dense pathway, exact M4 fallback, repair acceptance, and study."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import open_clip
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tiny import FakeVision, make_engine
from ocsd import dense_study as study
from ocsd.data import load_scene
from ocsd.method import generate, prepare


class DenseStudyTests(unittest.TestCase):
    def test_fixed_donor_predeclared_and_not_selected_from_scores(self):
        def score(folder, paths, configs):
            protocol = json.loads((folder.parent / "protocol.json").read_text())
            self.assertEqual(protocol["candidate"], study.ALTERNATE)
            self.assertEqual(folder.name, "dev")
            self.assertEqual(configs[study.PRIMARY].replace(m5_repair_donor="alternate").to_dict(),
                             configs[study.ALTERNATE].to_dict())
            # A better ablation cannot become the candidate.
            matched = {study.REF: [0, 1, 2, 3], study.PRIMARY: list(range(8)),
                       study.ALTERNATE: [0, 1, 2, 4, 5, 6]}
            return pd.DataFrame([
                dict(method=a, sid=s.name, seed=k, n_obj=8, opr=len(slots)/8,
                     matched_slots=json.dumps(slots), ra=.5, miou=.5, count_acc=0.)
                for a, slots in matched.items() for s in paths for k in study.SEEDS])

        with TemporaryDirectory() as dest, patch.object(study, "generate_and_score", side_effect=score) as gen, \
             patch.dict(study.MODEL_REVISIONS, clear=True):
            path = study.run(dest, "all", fixed=True)
            lock = json.loads(path.read_text())
            self.assertFalse(lock["gate"]["passed"])
            self.assertEqual(lock["chosen"], study.ALTERNATE)
            ref_effect = lock["paired_slot_effects"][study.REF]
            self.assertEqual(ref_effect["gained_opr_mass"], 3/8)
            self.assertEqual(ref_effect["lost_opr_mass"], 1/8)
            self.assertEqual(ref_effect["scene_bootstrap_ci95"], [.25, .25])
            self.assertEqual(lock["paired_slot_effects"][study.PRIMARY]["delta"], -.25)
            self.assertEqual(path, study.run(dest, "all", fixed=True))
            gen.assert_called_once()

    def test_complete_pairs_and_ranking(self):
        p, ref = study.references()
        rows = ref[ref.method == "collage"].assign(method=study.FINAL)
        tie = study.compare(rows, ref, p)
        self.assertEqual(tie["comparisons"]["collage"]["ties"], 18)
        self.assertFalse(tie["first_by_mean"])
        self.assertFalse(tie["achieved"])
        boundary = study.compare(rows.assign(opr=.8), ref, p)
        self.assertTrue(boundary["first_by_mean"])
        self.assertFalse(boundary["exceeds_target"])
        self.assertTrue(study.compare(rows.assign(opr=.801), ref, p)["achieved"])
        for invalid in (rows.iloc[:-1], pd.concat([rows.iloc[:-1], rows.iloc[:1]])):
            with self.assertRaises(ValueError):
                study.compare(invalid, ref, p)
        ids = p["scenes"][:2]
        sample = rows[rows.sid.isin(ids)]
        panel = pd.concat([sample.assign(method=name) for name in (study.REF, *study.CANDIDATES)])
        self.assertEqual(study.select(panel, ids), study.CANDIDATES[0])
        panel.loc[panel.method == study.CANDIDATES[1], "miou"] = 1.
        self.assertEqual(study.select(panel, ids), study.CANDIDATES[1])
        panel.loc[panel.method == study.CANDIDATES[0], "opr"] = 1.
        self.assertEqual(study.select(panel, ids), study.CANDIDATES[0])

    def test_freeze_before_paper_and_resume(self):
        p, ref = study.references()
        rows = ref[ref.method == study.REF].copy()
        paper = [Path(s) for s in p["scenes"]]
        calls = []

        def score(folder, paths, configs):
            calls.append(folder.name)
            if folder.name == "dev":
                return pd.DataFrame([
                    dict(method=a, sid=s.name, seed=k, n_obj=8, miou=.4, ra=.3, count_acc=0.,
                         opr=.875 if a == study.CANDIDATES[1] else .5)
                    for a in configs for s in paths for k in study.SEEDS])
            self.assertTrue((folder.parent / "selection.json").exists())
            self.assertEqual(configs[study.FINAL].dense_canvas_strength, .1)
            if folder.name == "confirm":
                self.assertEqual(set(configs), {study.FINAL})
                self.assertEqual(paths, study.pilot_scenes(2))
                return pd.DataFrame([dict(method=study.FINAL, sid=s.name, seed=k, opr=.875,
                                          miou=.4, ra=.3, count_acc=0.) for s in paths for k in study.SEEDS])
            return rows.assign(method=study.FINAL)

        with TemporaryDirectory() as dest, patch.object(study, "generate_and_score", side_effect=score), \
             patch.object(study, "paper_scenes", return_value=paper) as locate, \
             patch.dict(study.MODEL_REVISIONS, clear=True):
            with self.assertRaises(FileNotFoundError):
                study.run(dest, "paper")
            confirmation = study.run(dest, "dev")
            lock = confirmation.parent / "selection.json"
            self.assertTrue(json.loads(confirmation.read_text())["passed"])
            locate.assert_not_called()
            before = lock.read_bytes()
            self.assertTrue(json.loads(before)["gate"]["passed"])
            report = study.run(dest, "all")
            self.assertEqual(calls, ["dev", "confirm", "paper"])
            self.assertEqual(lock.read_bytes(), before)
            self.assertEqual(json.loads(report.read_text())["scenes"], 18)
            self.assertFalse(json.loads(report.read_text())["first_by_mean"])

    def test_confirmation_at_threshold_stops_and_preserves_selection(self):
        def score(folder, paths, configs):
            return pd.DataFrame([
                dict(method=arm, sid=s.name, seed=k, miou=.4, ra=.3, count_acc=0.,
                     opr=.80 if folder.name == "confirm" else (.875 if arm == study.CANDIDATES[0] else .5))
                for arm in configs for s in paths for k in study.SEEDS])

        with TemporaryDirectory() as dest, patch.object(study, "generate_and_score", side_effect=score) as generate, \
             patch.object(study, "paper_scenes") as locate, patch.dict(study.MODEL_REVISIONS, clear=True):
            conf = study.run(dest, "all")
            result = json.loads(conf.read_text())
            self.assertFalse(result["passed"])
            self.assertEqual(result["chosen"], study.CANDIDATES[0])
            self.assertEqual(len(result["scores"]), 12)
            self.assertEqual(study.run(dest, "paper"), conf)
            self.assertEqual(generate.call_count, 2)
            locate.assert_not_called()
            result["scores"].pop()
            conf.write_text(json.dumps(result))
            with self.assertRaises(ValueError):
                study.run(dest, "all")

    def test_stops_before_paper_on_failed_development_and_resume(self):
        for candidate, control in ((.79, .6), (.80, .6), (np.nextafter(.80, 1.), .6), (.875, .875), (.875, .90)):
            with self.subTest(candidate=candidate, control=control), TemporaryDirectory() as dest:
                def score(folder, paths, configs):
                    self.assertEqual(folder.name, "dev")
                    return pd.DataFrame([
                        dict(method=arm, sid=s.name, seed=k, n_obj=8, opr=control if arm == study.REF else candidate,
                             miou=.4, ra=.3, count_acc=0.)
                        for arm in configs for s in paths for k in study.SEEDS])

                with patch.object(study, "generate_and_score", side_effect=score) as generate, \
                     patch.object(study, "paper_scenes") as locate, patch.dict(study.MODEL_REVISIONS, clear=True):
                    lock_path = study.run(dest, "all")
                    lock = json.loads(lock_path.read_text())
                    gate = lock["gate"]
                    self.assertFalse(gate["passed"])
                    self.assertTrue(gate["reasons"])
                    self.assertEqual((gate["scenes"], gate["images_per_arm"]), (6, 12))
                    self.assertAlmostEqual(gate["candidate_opr"], candidate)
                    self.assertAlmostEqual(gate["reference_opr"], control)
                    self.assertEqual(lock_path, study.run(dest, "paper"))
                    self.assertEqual(lock_path, study.run(dest, "all"))
                    self.assertFalse((lock_path.parent / "report.json").exists())
                    lock["gate"]["passed"] = True
                    lock_path.write_text(json.dumps(lock))
                    with self.assertRaises(ValueError):
                        study.run(dest, "paper")
                    locate.assert_not_called()
                    generate.assert_called_once()

    def test_generation_and_fallback(self):
        torch.set_num_threads(1)
        p, _ = study.references()
        cfg = study.configurations(p)[study.CANDIDATES[0]].replace(
            height=64, width=64, K=1, obj_steps=2, steps=5, S1=1, S2=1, tau=1, R=1)
        tiny = (64, 64)
        sc = load_scene(str(study.pilot_scenes(3)[0]))
        resize = lambda a: cv2.resize(a, tiny, interpolation=cv2.INTER_NEAREST)
        sc = replace(sc, sketch=resize(sc.sketch), objects=[
            replace(o, box=tuple(v / 8 for v in o.box), mask=resize(o.mask.astype("uint8")).astype(bool),
                    sketch=resize(o.sketch)) for o in sc.objects])
        vis = FakeVision()
        with TemporaryDirectory() as temp:
            bpe = Path(open_clip.__file__).with_name("bpe_simple_vocab_16e6.txt.gz")
            eng = make_engine(temp, bpe, 64)
            for n in (sc.n, 3):
                scene = replace(sc, objects=sc.objects[:n], relations=[])
                vis.set_scene(scene)
                prep = prepare(eng, vis, scene, cfg)
                self.assertEqual(len(prep.id_tokens), n)
                log = {}
                image = generate(eng, vis, scene, prep, cfg, 1, log=log)
                self.assertEqual(image.shape, (64, 64, 3))
                if n < 8:
                    original = generate(eng, vis, scene, prep, cfg.replace(dense_canvas_strength=None), 1)
                    np.testing.assert_array_equal(image, original)
                    continue
                self.assertEqual(log["m4"]["mode"], "dense_canvas")
                self.assertEqual(log["m4"]["refine_steps"], 1)
                self.assertTrue(log["energy"][0])
                # A repair that recovers two other instances but loses an earlier one must be rejected.
                dets = [dict(cls=o.cls, box=o.box, score=.9) for o in scene.objects]
                with patch("ocsd.method.build_scene", return_value=image), \
                     patch("ocsd.method.repair_scene", return_value=255 - image) as repair, \
                     patch.object(vis, "gdino", side_effect=[[dets[0]], dets[1:3]]):
                    audit = {}
                    after = generate(eng, vis, scene, prep, cfg, 1, log=audit)
                    np.testing.assert_array_equal(image, after)
                    self.assertTrue(repair.call_args.kwargs["protect_matched"])
                    self.assertEqual(audit["verify"][-1]["lost_object_indices"], [0])
                    self.assertFalse(audit["verify"][-1]["accepted"])
                eng.reset_identity()


if __name__ == "__main__":
    unittest.main()
