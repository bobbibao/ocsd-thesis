"""CPU run of tools/v18_full72.py with tiny random models: the real v18 renderer (tools/v18_holdout.render_stage) on
1-, 3- and 5-object scenes, image import from a fake m4 study, the shared evaluator, the paired tests and the ZIP.
Images are meaningless; this checks the flow end to end. Slow (a few minutes)."""
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from tiny import FakeVision, make_engine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "assets/heldout_v1/quickdraw"
OLD_ARMS = ["ocsd_final", "ocsd", "gligen", "collage"]


class _Clip:
    """FakeCLIP plus the embedding calls the v18 M5 margins use (deterministic, normalised)."""

    def score(self, imgs, texts):
        return np.array([20 + (sum(map(ord, t)) % 1000) / 100 + float(np.asarray(i).mean()) / 50
                         for i, t in zip(imgs, texts)])

    def _norm(self, x):
        import torch
        return torch.nn.functional.normalize(torch.as_tensor(np.asarray(x, np.float32)), dim=-1)

    def text_emb(self, texts):
        return self._norm([[(sum(map(ord, t)) * (k + 1)) % 97 + 1 for k in range(16)] for t in texts])

    def image_emb(self, imgs):
        return self._norm([[float(np.asarray(i)[..., k % 3].mean()) + k for k in range(16)] for i in imgs])


class CentreVision(FakeVision):
    """Grounding DINO on a single-object studio image finds that object near the centre; on a scene it returns the
    scene boxes (FakeVision). SAM returns an ellipse inside the box, so cut-outs are not 'truncated'."""

    def __init__(self, *a, **k):
        super().__init__()
        self.clip = _Clip()
        base = self.gdino

        def gdino(img, classes, thr=0.3, **kw):
            h, w = img.shape[:2]
            dets = [d for d in base(img, classes, thr) if d["cls"] in classes]
            dets += [dict(cls=c, box=(0.3 * w, 0.3 * h, 0.7 * w, 0.7 * h), score=0.6) for c in classes[:1]]
            return dets
        self.gdino = gdino

    def sam(self, img, box):
        import cv2
        m = np.zeros(img.shape[:2], np.uint8)
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        cv2.ellipse(m, (cx, cy), (max(1, (x1 - x0) // 2 - 2), max(1, (y1 - y0) // 2 - 2)), 0, 0, 360, 1, -1)
        return m.astype(bool)

    def unload(self, *keys):
        pass


def _scenes(tmp: Path):
    """A 1-object scene (cut from a 3-object one), a 3-object and a 5-object held-out scene."""
    dst = tmp / "assets" / "quickdraw"
    picks = {"ho_qd_3_simple_000": "t_qd_3_simple_000", "ho_qd_5_medium_000": "t_qd_5_medium_000"}
    for a, b in picks.items():
        shutil.copytree(SRC / a, dst / b)
        meta = json.loads((dst / b / "scene.json").read_text())
        meta["sid"] = b
        (dst / b / "scene.json").write_text(json.dumps(meta))
    one = dst / "t_qd_1_simple_000"
    shutil.copytree(SRC / "ho_qd_3_complex_000", one)
    meta = json.loads((one / "scene.json").read_text())
    obj = meta["objects"][0]
    meta.update(sid=one.name, n_obj=1, count_bin="1", objects=[obj], relations=[],
                caption=f"a {obj['phrase']} {meta['bg']}")
    (one / "scene.json").write_text(json.dumps(meta))
    m = np.load(one / "masks.npz")
    np.savez_compressed(one / "masks.npz", **{k: m[k][:1] if m[k].ndim == 3 else m[k] for k in m.files})
    for f in one.glob("obj_0[1-9].png"):
        f.unlink()
    ink = np.array(Image.open(one / "obj_00.png").convert("L"))
    Image.fromarray(ink).save(one / "sketch.png")
    return tmp / "assets", sorted(p.name for p in dst.iterdir())


def test_full72_flow_on_cpu(tmp_path):
    import open_clip
    from ocsd import m4_study, xl_study
    from ocsd.data import load_scene
    from tools import v18_full72 as v

    assets, sids = _scenes(tmp_path)
    for sid in sids:
        load_scene(str(assets / "quickdraw" / sid))     # the cut 1-object scene must load like a real one
    drive = tmp_path / "drive"
    base = v.spec()
    sp = dict(base, scenes=sids, scene_assets=str(assets), review=dict(scenes=sids[:2], seeds=[0]),
              imported_arms={a: f"m4_study_v1/paper/outputs/quickdraw/{a}" for a in OLD_ARMS})
    # earlier arms: random images in the m4 study folder
    rng = np.random.default_rng(0)
    for a in OLD_ARMS:
        for sid in sids:
            for s in (0, 1):
                p = drive / sp["imported_arms"][a] / f"{sid}_s{s}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)).save(p)
    bpe = Path(open_clip.__file__).with_name("bpe_simple_vocab_16e6.txt.gz")
    eng = make_engine(str(tmp_path / "tok"), bpe, 64)
    eng.lora = lambda on: None
    vis = CentreVision()

    def fast_sample(eng, prompts, seeds, cfg, size=(512, 512), **kw):
        """SD stand-in (CPU speed): a coloured blob on a light studio background, one per prompt/seed."""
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

    with patch.object(v, "spec", return_value=sp), \
            patch.object(m4_study, "import_paper_scenes", return_value=dict(dataset_id="cpu-test")), \
            patch("ocsd.engine.Engine.from_pretrained", return_value=eng), \
            patch("ocsd.vision.Vision", side_effect=lambda *a, **k: vis), \
            patch.object(m4_study, "_picker", return_value=Picker()), \
            patch("ocsd.method.sample", side_effect=fast_sample):
        out = v.main(drive)
        # second Run all: everything resumes from Drive, nothing changes
        out2 = v.main(drive)
    res = drive / v.STUDY / "results"
    df = pd.read_csv(res / "tables" / "per_image.csv")
    assert set(df.method) == {v.ARM, v.SINGLE, *OLD_ARMS}
    assert (df.groupby("method").size() == len(sids) * 2).all()
    assert df.pickscore.notna().all() and df.sketch_chamfer.notna().any()
    tests = pd.read_csv(res / "tables" / "tests.csv")
    assert set(tests[tests.family == "primary"].id) == {"P1", "P2", "P3", "P4"}
    assert "Verdict" in (res / "summary.md").read_text()
    with ZipFile(out["archive"]) as z:
        names = z.namelist()
    assert sum(n.startswith(f"images/{v.ARM}/") for n in names) == len(sids) * 2
    assert "review_key.json.DO_NOT_OPEN_BEFORE_RATING" in names and any(n.startswith("review/") for n in names)
    assert out2["archive"] == out["archive"]
