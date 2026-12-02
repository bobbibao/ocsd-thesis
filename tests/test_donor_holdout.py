"""CPU-only checks of the frozen M5 selector in the prospective H2 study."""
import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import donor_holdout as study
from tools.donor_replay import ALTERNATE, PRIMARY


class DonorHoldoutTests(unittest.TestCase):
    def setUp(self):
        revisions = patch.dict(study.MODEL_REVISIONS, clear=True)
        revisions.start()
        self.addCleanup(revisions.stop)

    def write_outputs(self, folder, paths, configs):
        self.assertEqual(set(configs), {PRIMARY, ALTERNATE})
        self.assertEqual(configs[PRIMARY].replace(m5_repair_donor="alternate").to_dict(),
                         configs[ALTERNATE].to_dict())
        self.assertEqual(len(paths), 6 if folder.name == "h2" else 18)
        for path in paths:
            self.assertTrue(path.name.startswith("h2_qd_8p_" if folder.name == "h2" else "qd_8p_"))
            n = json.loads((path / "scene.json").read_text())["n_obj"]
            for seed in (0, 1):
                for arm, cfg in configs.items():
                    stem = folder / "outputs" / "quickdraw" / arm / f"{path.name}_s{seed}"
                    stem.parent.mkdir(parents=True, exist_ok=True)
                    png = stem.with_suffix(".png")
                    Image.new("RGB", (2, 2), (seed, n, int(arm == ALTERNATE))).save(png)
                    # Seed 0 ties. At seed 1 the alternate's accepted repair beats the
                    # primary's accepted score, although the primary also logged a rejected
                    # proposal with a much higher score.
                    verify = [dict(kind="full", score=0.5, opr=0.5, oce_c=1)]
                    if seed == 1:
                        verify += [dict(kind="repair", score=.8 if arm == ALTERNATE else .6,
                                        opr=.75, oce_c=1, accepted=True, lost_object_indices=[]),
                                   dict(kind="repair", score=1.5, opr=.8, oce_c=1,
                                        accepted=False, lost_object_indices=[0])]
                    signature = hashlib.sha256(str(stem).encode()).hexdigest()
                    record = dict(method=arm, sid=path.name, seed=seed, n_obj=n, cfg=cfg.to_dict(),
                                  verify=verify, tries=len(verify), scene_time=2. if arm == PRIMARY else 3.,
                                  signature=signature, sha256=hashlib.sha256(png.read_bytes()).hexdigest())
                    stem.with_suffix(".json").write_text(json.dumps(record))

    def external_scores(self, folder, paths, configs, *, pass_gate=False):
        # The independent evaluator is invoked only after all internal choices are on disk.
        choices = json.loads((folder / "choices.json").read_text())
        self.assertEqual([(c["sid"], c["seed"]) for c in choices],
                         sorted((p.name, k) for p in paths for k in (0, 1)))
        rows = []
        for c in choices:
            n = c["n_obj"]
            chosen = PRIMARY if c["seed"] == 0 else ALTERNATE
            self.assertEqual(c["selected"], chosen)
            self.assertEqual(c["two_render_seconds"], 5.)
            png = folder / "outputs" / "quickdraw" / chosen / f"{c['sid']}_s{c['seed']}.png"
            self.assertEqual(c["image_sha256"], hashlib.sha256(png.read_bytes()).hexdigest())
            for arm in configs:
                # The rejected arm gets better OWLv2 coverage on every failed-gate image.
                kept = n if pass_gate or arm != chosen else n // 2
                rows.append(dict(method=arm, sid=c["sid"], seed=c["seed"], n_obj=n,
                                 matched_slots=json.dumps(list(range(kept))), opr=kept/n, n_preserved=kept,
                                 miou=.5, ra=.5, count_acc=0., time_s=2. if arm == PRIMARY else 3.))
        return pd.DataFrame(rows)

    def test_interruption_retains_pre_score_selection_and_failed_h2_blocks_paper(self):
        with TemporaryDirectory() as dest, patch.object(study, "render", side_effect=self.write_outputs) as render:
            def interrupted(folder, paths, configs):
                self.external_scores(folder, paths, configs)
                raise RuntimeError("scoring interrupted")

            with patch.object(study, "score", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "scoring interrupted"):
                    study.run(dest, "h2")
            choices = next(Path(dest).rglob("choices.json"))
            frozen = choices.read_bytes()
            self.assertFalse((choices.parent / "report.json").exists())
            with patch.object(study, "score", side_effect=self.external_scores):
                result = study.run(dest, "h2")
                self.assertEqual(result, choices.parent / "report.json")
                self.assertFalse(json.loads(result.read_text())["passed"])
                self.assertEqual(study.run(dest, "paper"), result)
            self.assertEqual(frozen, choices.read_bytes())
            render.assert_called_once()

    def test_passed_panel_then_paper_and_tampered_image(self):
        def all_preserved(folder, paths, configs):
            return self.external_scores(folder, paths, configs, pass_gate=True)

        with TemporaryDirectory() as dest, patch.object(study, "render", side_effect=self.write_outputs), \
             patch.object(study, "score", side_effect=all_preserved):
            with self.assertRaises(FileNotFoundError):
                study.run(dest, "paper")
            report = study.run(dest, "h2")
            self.assertTrue(json.loads(report.read_text())["passed"])
            _, reference = study.study.references()
            paper = []
            for sid, n in reference.groupby("sid").n_obj.first().items():
                scene_dir = Path(dest) / "inputs" / sid
                scene_dir.mkdir(parents=True)
                (scene_dir / "scene.json").write_text(json.dumps({"n_obj": int(n)}))
                paper.append(scene_dir)
            with patch.object(study.study, "paper_scenes", return_value=paper):
                archived_h2 = report.read_bytes()
                paper_result = json.loads(study.run(dest, "paper").read_text())
            self.assertEqual(archived_h2, report.read_bytes())
            self.assertEqual(paper_result["images_selected"], 36)
            self.assertEqual(paper_result["renders"], 72)
            self.assertTrue(paper_result["paper_comparison"]["achieved"])
            png = next((report.parent / "outputs" / "quickdraw" / PRIMARY).glob("*.png"))
            png.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                study.run(dest, "h2")


if __name__ == "__main__":
    unittest.main()
