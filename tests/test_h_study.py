"""CPU tests of OCSD-H (tools/ocsd_harmonize.py, tools/h_study.py) with tiny random models.

1. compose_with_layers returns exactly what grounded_natural.compose_and_verify returns, plus the placements.
2. The M4 diffusion pass, M3 on the placed cut-outs and the M5(d) safety check run on a real tiny SD (64 px).
3. The whole study (dev render + 4 arms + selection, paper render + 2 arms + evaluation + report) and its resume.
Images are meaningless; this checks the flow. Slow (several minutes)."""
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from test_v18_full72 import CentreVision, _scenes  # noqa: E402
from tiny import make_engine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TINY = dict(steps=8, obj_steps=2, K=1, S1=2, S2=2, tau=1, height=64, width=64, R=1)
OLD_ARMS = ["ocsd_final", "ocsd", "gligen", "collage"]


def fast_sample(eng, prompts, seeds, cfg, size=(512, 512), **kw):
    """SD stand-in for the v18 renderer (CPU speed): a coloured blob on a light studio background."""
    import cv2
    out = []
    for i, _ in enumerate(prompts):
        r = np.random.default_rng(int(seeds[i % len(seeds)]) % (2 ** 32))
        img = np.full((*size, 3), 215, np.uint8)
        c = tuple(int(x) for x in r.integers(0, 200, 3))
        cv2.ellipse(img, (size[1] // 2, size[0] // 2), (size[1] // 5, size[0] // 4), 0, 0, 360, c, -1)
        out.append(img)
    return out


class Picker:
    def score(self, img, text):
        return float(np.asarray(img).mean() / 10)


def tiny_cfg():
    from ocsd.methods import OCSD_VARIANTS
    return OCSD_VARIANTS["ocsd_dense"].replace(dense_canvas_strength=None, **TINY)


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    import open_clip
    bpe = Path(open_clip.__file__).with_name("bpe_simple_vocab_16e6.txt.gz")
    return make_engine(str(tmp_path_factory.mktemp("tok")), bpe, 64)


def _composite(tmp_path):
    """A real v18 composite of the 3-object test scene: random cut-outs (ellipses) on a flat backdrop."""
    from ocsd.data import load_scene
    import cv2
    assets, sids = _scenes(tmp_path)
    sc = load_scene(str(assets / "quickdraw" / "t_qd_3_simple_000"))
    vis = CentreVision()
    vis.set_scene(sc)
    cut = []
    for slot in range(sc.n):
        cands = []
        for k in range(2):
            rgba = np.zeros((512, 512, 4), np.uint8)
            rgba[..., :3] = (60 + 50 * slot, 90 + 40 * k, 120)
            m = np.zeros((512, 512), np.uint8)
            cv2.ellipse(m, (256, 256), (150, 200 - 30 * k), 0, 0, 360, 255, -1)
            rgba[..., 3] = m
            cands.append(("sketch", k, rgba, dict(score=0.7, truncated=False)))
        cut.append(cands)
    backdrop = np.full((512, 512, 3), 180, np.uint8)
    return sc, vis, backdrop, cut


def test_layers_and_pass(tmp_path, eng):
    from tools import grounded_natural as gn, ocsd_harmonize as oh
    sc, vis, backdrop, cut = _composite(tmp_path)
    ref, ref_trace = gn.compose_and_verify(vis.gdino, vis.clip, sc, backdrop, cut)
    img, trace, lay = oh.compose_with_layers(vis.gdino, vis.clip, sc, backdrop, cut)
    assert np.array_equal(img, ref) and trace["objective"] == ref_trace["objective"]
    assert gn.composite_layers.__name__ == "composite_layers"                  # the patch is undone
    assert np.array_equal(gn.composite_layers(gn.apply_optical_dof(backdrop, min_foot_y=gn.scene_ground_profile(sc)["min_foot_y"]),
                                              lay["placements"], lay["order"], scene=sc), img)
    placed = oh.visible_masks(lay["placements"], lay["order"], sc.n, img.shape[:2])
    assert len(placed) == sc.n and all(m.any() for m in placed)
    for i in range(sc.n):
        for j in range(i + 1, sc.n):
            assert not (placed[i] & placed[j]).any()                            # visible parts never overlap
    chosen = oh.chosen_cutouts(trace, cut, lay["placements"])
    assert all(c is not None and c[0].shape == (512, 512, 3) for c in chosen)

    cfg = tiny_cfg()
    eng.ctrl.clear_regions()
    m3 = {}
    tokens = oh.learn_identity_on_cutouts(eng, sc, chosen, cfg, 0, m3)
    assert tokens and len(tokens) == sc.n
    hp = oh.HarmonizeParams(strength=0.5)
    start, k_hold, k_end = oh.schedule(cfg.steps, hp)
    assert (start, k_hold, k_end) == (4, 5, 7)
    tr = {}
    out = oh.diffusion_pass(eng, sc, img, placed, cfg, hp, 0, tokens, tr)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert tr["refine_steps"] == 4 and tr["weights"][0] == 1.0 and tr["weights"][-1] == 0.0 and tr["identity"]
    again = oh.diffusion_pass(eng, sc, img, placed, cfg, hp, 0, tokens)
    assert np.array_equal(out, again)                                           # deterministic
    plain = oh.diffusion_pass(eng, sc, img, placed, cfg, hp, 0, None)
    assert plain.shape == img.shape

    # M5(d): nothing lost -> kept; one object lost and repaired; still lost -> composite kept
    calls = {"n": 0}

    def fake_rob(seq):
        def rob(gdino, scene, x):
            r = seq[min(calls["n"], len(seq) - 1)]
            calls["n"] += 1
            return np.array(r, bool), {}
        return rob

    with patch.object(oh, "robust_slots", fake_rob([[1, 1, 1], [1, 1, 1]])):
        o, info = oh.safety_repair(vis.gdino, sc, img, out, placed, hp)
    assert info["action"] == "kept" and o is out
    calls["n"] = 0
    with patch.object(oh, "robust_slots", fake_rob([[1, 1, 1], [1, 0, 1], [1, 1, 1]])):
        o, info = oh.safety_repair(vis.gdino, sc, img, out, placed, hp)
    assert info["action"] == "repaired" and info["lost"] == [1]
    assert np.array_equal(o[placed[1]], img[placed[1]]) or np.abs(o[placed[1]].astype(int) - img[placed[1]]).mean() < 2
    calls["n"] = 0
    with patch.object(oh, "robust_slots", fake_rob([[1, 1, 1], [1, 0, 1], [1, 0, 1]])):
        o, info = oh.safety_repair(vis.gdino, sc, img, out, placed, hp)
    assert info["action"] == "composite" and np.array_equal(o, img)
    full, tr2 = oh.harmonize(eng, vis.gdino, sc, img, placed, cfg, hp, 0, tokens)
    assert full.shape == img.shape and "repair" in tr2


def test_study_flow_on_cpu(tmp_path, eng):
    from ocsd import m4_study, xl_study
    from tools import h_study as h

    assets, sids = _scenes(tmp_path)
    drive = tmp_path / "drive"
    dev_sp = dict(h.dev_spec(), scenes=sids, scene_assets=str(assets), review=dict(scenes=[], seeds=[0]))
    base = h.paper_spec()
    pap_sp = dict(base, scenes=sids, scene_assets=str(assets), review=dict(scenes=sids[:2], seeds=[0]),
                  imported_arms={**{a: f"m4_study_v1/paper/outputs/quickdraw/{a}" for a in OLD_ARMS},
                                 h.V18: f"{h.V18_STUDY}/outputs/quickdraw/{h.V18}"})
    rng = np.random.default_rng(0)
    for folder in [dev_sp["imported_arms"][m4_study.COMBO], *pap_sp["imported_arms"].values()]:
        for sid in sids:
            for s in (0, 1):
                p = drive / folder / f"{sid}_s{s}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)).save(p)
    vis = CentreVision()
    real_select = h.select
    with patch.object(h, "dev_spec", return_value=dev_sp), patch.object(h, "paper_spec", return_value=pap_sp), \
            patch.object(h, "base_config", return_value=tiny_cfg()), \
            patch.object(m4_study, "import_dev_scenes", return_value=dict(n=len(sids))), \
            patch.object(m4_study, "import_paper_scenes", return_value=dict(dataset_id="cpu-test")), \
            patch("ocsd.engine.Engine.from_pretrained", return_value=eng), \
            patch("ocsd.vision.Vision", side_effect=lambda *a, **k: vis), \
            patch.object(m4_study, "_picker", return_value=Picker()), \
            patch("ocsd.method.sample", side_effect=fast_sample):
        out = h.main(drive)
        lock = json.loads((drive / h.STUDY / "locked.json").read_text())
        assert lock["chosen"] in h.CANDIDATES and set(lock["arms"]) == {h.V18, m4_study.COMBO, *h.DEV_ARMS}
        stamp = (drive / h.STUDY / "locked.json").stat().st_mtime
        n_png = len(list((drive / h.STUDY / "paper" / "outputs" / "quickdraw" / h.FINAL).glob("*.png")))
        out2 = h.main(drive)                                                    # second Run all: resumes
        assert (drive / h.STUDY / "locked.json").stat().st_mtime == stamp
    assert n_png == len(sids) * 2
    dev = pd.read_csv(drive / h.STUDY / "dev" / "results" / "tables" / "dev_images.csv")
    assert set(dev.method) == {h.V18, m4_study.COMBO, *h.DEV_ARMS}
    res = drive / h.STUDY / "paper" / "results"
    df = pd.read_csv(res / "tables" / "per_image.csv")
    assert set(df.method) == {h.FINAL, h.NOM3, h.V18, *OLD_ARMS}
    assert (df.groupby("method").size() == len(sids) * 2).all() and df.pickscore.notna().all()
    tests = pd.read_csv(res / "tables" / "tests.csv")
    assert set(tests[tests.family == "primary"].id) == {"P1", "P2", "P3", "P4"}
    assert {h.V18, h.NOM3} <= set(tests[tests.family == "secondary"].b)
    text = (res / "summary.md").read_text()
    assert "R-adopt" in text and "M5(d) safety check" in text
    meta = json.loads((drive / h.STUDY / "paper" / "outputs" / "quickdraw" / h.FINAL / f"{sids[0]}_s0.json").read_text())
    assert meta["m3"]["identity"] and meta["hp"]["strength"] == lock["hp"]["strength"]
    nom3 = json.loads((drive / h.STUDY / "paper" / "outputs" / "quickdraw" / h.NOM3 / f"{sids[0]}_s0.json").read_text())
    assert not nom3["m3"]["identity"]
    with ZipFile(out["archive"]) as z:
        names = z.namelist()
    assert sum(n.startswith(f"images/{h.FINAL}/") for n in names) == len(sids) * 2
    assert {"locked.json", "SELECTION.md", "review_key.json.DO_NOT_OPEN_BEFORE_RATING"} <= set(names)
    assert out2["archive"] == out["archive"]
    assert real_select is h.select
