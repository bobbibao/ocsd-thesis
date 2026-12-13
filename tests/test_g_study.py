"""CPU test of tools/g_study.py: runs the OCSD-H study first (its cached layers and images are OCSD-G's inputs), then
the OCSD-G study (dev generation + cascades + selection, paper generation + fallback + evaluation + report) and its
resume, with tiny random models. Images are meaningless; this checks the flow. Slow (a few minutes)."""
import json
import sys
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from test_h_study import OLD_ARMS, Picker, eng, fast_sample, tiny_cfg  # noqa: E402,F401
from test_v18_full72 import CentreVision, _scenes  # noqa: E402


def test_g_study_flow_on_cpu(tmp_path, eng):  # noqa: F811
    from ocsd import m4_study
    from tools import g_study as g, h_study as h

    assets, sids = _scenes(tmp_path)
    drive = tmp_path / "drive"
    small = dict(scenes=sids, scene_assets=str(assets))
    h_dev = dict(h.dev_spec(), **small, review=dict(scenes=[], seeds=[0]))
    h_pap = dict(h.paper_spec(), **small, review=dict(scenes=sids[:2], seeds=[0]),
                 imported_arms={**{a: f"m4_study_v1/paper/outputs/quickdraw/{a}" for a in OLD_ARMS},
                                h.V18: f"{h.V18_STUDY}/outputs/quickdraw/{h.V18}"})
    g_dev = dict(g.dev_spec(), **small)
    g_pap = dict(g.paper_spec(), **small, review=dict(scenes=sids[:2], seeds=[0]),
                 imported_arms={**h_pap["imported_arms"], g.HARM: f"{h.STUDY}/paper/outputs/quickdraw/{g.HARM}"})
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
              patch.object(g, "dev_spec", return_value=g_dev), patch.object(g, "paper_spec", return_value=g_pap)]
    for c in common:
        c.start()
    try:
        h.main(drive)
        out = g.main(drive)
        lock = json.loads((drive / g.STUDY / "locked.json").read_text())
        stamp = (drive / g.STUDY / "locked.json").stat().st_mtime
        out2 = g.main(drive)                                                   # second Run all: resumes
        assert (drive / g.STUDY / "locked.json").stat().st_mtime == stamp
    finally:
        for c in common:
            c.stop()
    assert lock["chosen"] in g.CANDIDATES
    assert set(lock["arms"]) == {m4_study.COMBO, g.V18, g.DEV_FALLBACK, *g.CANDIDATES}
    for a, c in lock["cascades"].items():
        assert c["images"] == len(sids) * 2 and c["generated"] + c["fallback"] == c["images"]
    dev = pd.read_csv(drive / g.STUDY / "dev" / "results" / "tables" / "dev_images.csv")
    assert set(dev.method) == {m4_study.COMBO, g.V18, g.DEV_FALLBACK, *g.CANDIDATES}
    # a cascade image is byte-identical to its generated image or to the ocsd_h fallback
    out_dev = drive / g.STUDY / "dev" / "outputs" / "quickdraw"
    for a, (src, _) in g.CASCADES.items():
        for sid in sids:
            m = json.loads((out_dev / a / f"{sid}_s0.json").read_text())
            img = np.array(Image.open(out_dev / a / f"{sid}_s0.png"))
            ref = out_dev / src / f"{sid}_s0.png" if m["used_generated"] else Path(m["source"])
            assert np.array_equal(img, np.array(Image.open(ref)))
    raw = json.loads((out_dev / "ocsd_g_a01" / f"{sids[0]}_s0.json").read_text())
    assert raw["alpha"] == 0.1 and raw["m4"]["k_end"] > 0 and "robust_composite" in raw
    res = drive / g.STUDY / "paper" / "results"
    df = pd.read_csv(res / "tables" / "per_image.csv")
    assert set(df.method) == {g.FINAL, g.RAW, g.HARM, h.V18, *OLD_ARMS}
    assert (df.groupby("method").size() == len(sids) * 2).all() and df.pickscore.notna().all()
    tests = pd.read_csv(res / "tables" / "tests.csv")
    assert set(tests[tests.family == "primary"].id) == {"P1", "P2", "P3", "P4"}
    assert {g.HARM, g.V18, g.RAW} <= set(tests[tests.family == "secondary"].b)
    assert "R-adopt" in (res / "summary.md").read_text() and "M5(d) fallback" in (res / "summary.md").read_text()
    with ZipFile(out["archive"]) as z:
        names = z.namelist()
    assert sum(n.startswith(f"images/{g.FINAL}/") for n in names) == len(sids) * 2
    assert {"locked.json", "SELECTION.md", "review_key.json.DO_NOT_OPEN_BEFORE_RATING"} <= set(names)
    assert out2["archive"] == out["archive"]
