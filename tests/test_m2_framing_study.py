"""Trace dense renders through the H3 study on a small CPU model; these aren't quality scores."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import open_clip
import torch

from test_alternate_objects import dense_scene
from tiny import FakeVision, make_engine
from ocsd.config import OCSDConfig
from ocsd.data import _save_scene
from ocsd.runner import Runner
from ocsd.provenance import file_hash, MODEL_REVISIONS
from tools import m2_framing_study as study


class FramingStudyTests(unittest.TestCase):
    def test_tiny_end_to_end_keeps_stages_and_validates_evidence_before_resume(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "eight"
            scene = dense_scene()
            _save_scene(path, scene.sketch, [o.sketch for o in scene.objects], [o.mask for o in scene.objects],
                        dict(sid=scene.sid, caption=scene.caption, bg=scene.bg, relations=[(0, 1, "left_of")],
                             objects=[dict(cls=o.cls, phrase=o.phrase, box=o.box) for o in scene.objects]))
            bpe = Path(open_clip.__file__).with_name("bpe_simple_vocab_16e6.txt.gz")
            eng = make_engine(tmp, bpe, 64)
            vis = FakeVision()
            vis.unload = lambda: None
            base = OCSDConfig(height=64, width=64, steps=3, obj_steps=1, K=2, R=1, S1=1, S2=1,
                              dense_canvas_strength=.34, m5_repair_donor="alternate", blend_mode="joint",
                              repair=True, placement_search=False, tau=0)
            configs = {study.CONTROL: base, study.FRAMED: base.replace(m2_frame_second=True)}
            protocol = dict(models={}, arms={k: v.to_dict() for k, v in configs.items()})
            def render(folder, paths, cfgs):
                with patch("torch.cuda.is_available", return_value=False):
                    runner = Runner(eng, vis, str(folder / "outputs"), variants=cfgs, baselines={}, capture_dense_stages=True)
                    stats = runner.run([str(p) for p in paths], list(cfgs), study.study.SEEDS, "quickdraw", verbose=False)
                    self.assertEqual(stats["done"], 4)
                    from ocsd.data import load_scene
                    test_scene = load_scene(str(path))
                    for arm in configs:
                        for seed in study.study.SEEDS:
                            self.assertTrue(runner.valid_image("quickdraw", arm, test_scene, seed))
                    self.assertEqual(runner.run([str(path)], list(cfgs), study.study.SEEDS, "quickdraw",
                                                verbose=False)["skipped"], 4)
                    stem = folder / "outputs/quickdraw" / study.FRAMED / "eight_s0.json"
                    meta = json.loads(stem.read_text())
                    canvas = folder / "outputs" / next(name for name in meta["diagnostics"] if name.endswith("m4_canvas.png"))
                    sketch = folder / "outputs/quickdraw/_objects" / meta["m2_key"] / "eight/altsk_00.png"
                    for asset in (canvas, sketch):
                        original = asset.read_bytes()
                        asset.write_bytes(b"damaged")
                        self.assertFalse(runner.valid_image("quickdraw", study.FRAMED, test_scene, 0))
                        asset.write_bytes(original)
            with patch.dict(MODEL_REVISIONS, clear=True), patch.object(study, "plan_study", return_value=(protocol, [path], configs)), \
                    patch.object(study, "render", side_effect=render) as mocked, \
                    patch("ocsd.vision.Vision", return_value=vis), patch("torch.cuda.is_available", return_value=True):
                output = study.run(root)
                self.assertEqual(study.run(root), output)
                mocked.assert_called_once()
            with ZipFile(output) as archive:
                self.assertIsNone(archive.testzip())
                report = json.loads(archive.read("report.json"))
                self.assertEqual(report["final_images"], 4)
                self.assertEqual(report["m2_crop_observations"], 32)
                self.assertEqual(len(archive.read("slot_transitions.csv").splitlines()), 1 + 32)
                manifest = json.loads(archive.read("evidence_sha256.json"))
                self.assertEqual(set(archive.namelist()), set(manifest) | {"evidence_sha256.json"})
                for name, sha in manifest.items():
                    self.assertEqual(sha, file_hash(output.parent / name))
