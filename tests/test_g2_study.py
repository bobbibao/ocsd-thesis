"""CPU test of tools/g2_study.py: the OCSD-H and OCSD-G studies run first (their outputs are OCSD-G2's inputs), then
OCSD-G2 (dev cascade arms + selection, paper arm + evaluation + report) and its resume, with tiny random models. A fake
Grounding DINO evidence makes some images lose objects so that the retry / repair / fallback steps all run."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from test_h_study import OLD_ARMS, Picker, eng, fast_sample, tiny_cfg  # noqa: E402,F401
from test_v18_full72 import CentreVision, _scenes  # noqa: E402


def fake_robust(gdino, scene, img):
    """Deterministic: depending on the image, 0, 1 or 2 objects are 'lost'."""
    rob = np.ones(scene.n, bool)
    k = int(np.asarray(img, np.int64).sum()) % 3
    rob[:min(k, scene.n - 1)] = False
    return rob, dict(robust_count=int(rob.sum()), quality=float(k) / 10)


def test_g2_flow_on_cpu(tmp_path, eng):  # noqa: F811
    from ocsd import m4_study
    from tools import g2_study as g2, g_study as g, h_study as h, ocsd_harmonize as oh

    assets, sids = _scenes(tmp_path)
    drive = tmp_path / "drive"
    small = dict(scenes=sids, scene_assets=str(assets))
    old = {a: f"m4_study_v1/paper/outputs/quickdraw/{a}" for a in OLD_ARMS}
    h_dev = dict(h.dev_spec(), **small, review=dict(scenes=[], seeds=[0]))
    h_pap = dict(h.paper_spec(), **small, review=dict(scenes=sids[:2], seeds=[0]),
                 imported_arms={**old, h.V18: f"{h.V18_STUDY}/outputs/quickdraw/{h.V18}"})
    g_dev = dict(g.dev_spec(), **small)
    g_pap = dict(g.paper_spec(), **small, review=dict(scenes=sids[:2], seeds=[0]),
                 imported_arms={**h_pap["imported_arms"], g.HARM: f"{h.STUDY}/paper/outputs/quickdraw/{g.HARM}"})
    g2_dev = dict(g2.dev_spec(), **small)
    g2_pap = dict(g2.paper_spec(), **small, review=dict(scenes=sids[:2], seeds=[0]),
                  imported_arms={**g_pap["imported_arms"], g2.OLD_G: f"{g.STUDY}/paper/outputs/quickdraw/{g2.OLD_G}"})
    rng = np.random.default_rng(0)
    for folder in [h_dev["imported_arms"][m4_study.COMBO], *h_pap["imported_arms"].values()]:
        for sid in sids:
            for s in (0, 1):
                p = drive / folder / f"{sid}_s{s}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)).save(p)
    vis = CentreVision()
    common = [patch.object(h, "base_config", return_value=tiny_cfg()),
              patch.object(m4_study, "import_dev_scenes", return_value=dict(n=len(sids))),
              patch.object(m4_study, "import_paper_scenes", return_value=dict(dataset_id="cpu-test")),
              patch("ocsd.engine.Engine.from_pretrained", return_value=eng),
              patch("ocsd.vision.Vision", side_effect=lambda *a, **k: vis),
              patch.object(m4_study, "_picker", return_value=Picker()),
              patch("ocsd.method.sample", side_effect=fast_sample),
              patch.object(h, "dev_spec", return_value=h_dev), patch.object(h, "paper_spec", return_value=h_pap),
              patch.object(g, "dev_spec", return_value=g_dev), patch.object(g, "paper_spec", return_value=g_pap),
              patch.object(g2, "dev_spec", return_value=g2_dev), patch.object(g2, "paper_spec", return_value=g2_pap)]
    for c in common:
        c.start()
    try:
        h.main(drive)
        g.main(drive)
        with patch.object(oh, "robust_slots", side_effect=fake_robust):
            out = g2.main(drive)
            stamp = (drive / g2.STUDY / "locked.json").stat().st_mtime
            out2 = g2.main(drive)
        assert (drive / g2.STUDY / "locked.json").stat().st_mtime == stamp
    finally:
        for c in common:
            c.stop()
    lock = json.loads((drive / g2.STUDY / "locked.json").read_text())
    assert lock["chosen"] in g2.CANDIDATES
    finals = {f for a in lock["paths"].values() for f in a}
    assert finals <= {"redraw", "retry", "retry_rejected", "repair", "repair_rejected", "fallback"}
    dev_out = drive / g2.STUDY / "dev" / "outputs" / "quickdraw"
    seen = set()
    for a in g2.CANDIDATES:
        for sid in sids:
            for s in (0, 1):
                m = json.loads((dev_out / a / f"{sid}_s{s}.json").read_text())
                seen |= set(m["path"])
                assert ("retry" in m["path"] or "retry_rejected" in m["path"]) <= g2.ARMS[a]["retry"]
                assert ("repair" in m["path"] or "repair_rejected" in m["path"]) <= g2.ARMS[a]["repair"]
    assert {"retry", "repair", "fallback"} & seen and ({"retry", "retry_rejected"} & seen) \
        and ({"repair", "repair_rejected"} & seen)
    res = drive / g2.STUDY / "paper" / "results"
    df = pd.read_csv(res / "tables" / "per_image.csv")
    assert {g2.FINAL, g2.OLD_G, g2.HARM, g2.THESIS} <= set(df.method)
    assert (df[df.method == g2.FINAL].shape[0] == len(sids) * 2) and df.pickscore.notna().all()
    tests = pd.read_csv(res / "tables" / "tests.csv")
    assert set(tests[tests.family == "primary"].id) == {"P1", "P2", "P3", "P4"}
    assert g2.OLD_G in set(tests[tests.family == "secondary"].b)
    text = (res / "summary.md").read_text()
    assert "OCSD_G2_PROTOCOL" in text and "final step per image" in text
    assert out2["archive"] == out["archive"]
