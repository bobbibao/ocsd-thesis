"""Chạy sinh ảnh cho (cảnh x phương pháp x seed), CÓ THỂ TIẾP TỤC sau khi Colab ngắt kết nối:
ảnh đã có trên Drive sẽ được bỏ qua. Các biến thể OCSD dùng chung bước chuẩn bị (M2, M3) của cùng một cảnh.

Cấu trúc đầu ra:
  outputs/<split>/<method>/<sid>_s<seed>.png  (+ .json nhật ký: thời gian, số lần sinh lại, cấu hình)
  outputs/<split>/_objects/<m2key>/<sid>/obj_XX.png, mask_XX.png, fg.png   (ảnh đối tượng M2, dùng cho ID-Sim)
"""
from __future__ import annotations

import json
import os
import time
import traceback
import uuid
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from .config import OCSDConfig
from .data import load_scene
from .engine import Engine
from .method import ObjectResult, Prepared, RankedCrop, compose_foreground, generate, learn_identity, object_branch
from .methods import BASELINES, COLLAGE_BASELINES, OCSD_VARIANTS, m2_dir_key, m3_key, run_baseline, run_collage
from .sketch import CropInfo, Scene
from .provenance import MODEL_REVISIONS, atomic_json, digest, file_hash, source_identity


def _save_png(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + "." + uuid.uuid4().hex + ".png"
    try:
        pixels = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
        if not cv2.imwrite(tmp, pixels):
            raise OSError(f"Cannot write image {path}")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


class Runner:
    def __init__(self, eng: Engine, vis, out_root: str, backbone: str = "sd15", cache_dir: Optional[str] = None,
                 variants: Optional[Dict[str, OCSDConfig]] = None, base_cfg: Optional[OCSDConfig] = None,
                 baselines: Optional[Dict[str, Tuple[str, OCSDConfig]]] = None, capture_dense_stages: bool = False):
        """variants: OCSD-family method -> config. baselines: method -> (baseline kind, config), e.g. a tuned
        baseline, a sweep point "pcn_s0.7" -> ("controlnet", cfg with cn_scale 0.7) or a tuning-grid entry
        (default: every kind in methods.BASELINES with base_cfg)."""
        self.eng, self.vis, self.out_root = eng, vis, out_root
        self.backbone, self.cache_dir = backbone, cache_dir
        self.capture_dense_stages = capture_dense_stages
        self.identity = dict(code={k:v for k,v in source_identity().items()
                                   if k not in ('ocsd/report.py', 'ocsd/metrics.py', 'tools/make_notebooks.py')},
                             models=dict(MODEL_REVISIONS), backbone=backbone, dtype=str(eng.dtype),
                             scheduler=dict(eng.scheduler.config))
        self.variants = dict(OCSD_VARIANTS if variants is None else variants)
        self.base_cfg = base_cfg or OCSDConfig()
        self.baselines = dict(baselines) if baselines is not None else {b: (b, self.base_cfg) for b in BASELINES}

    # ------------------------------------------------------------------ paths
    def img_path(self, split, method, sid, seed):
        return os.path.join(self.out_root, split, method, f"{sid}_s{seed}.png")

    def obj_dir(self, split, key, sid):
        return os.path.join(self.out_root, split, "_objects", key, sid)

    def scene_identity(self, scene):
        import hashlib
        def array(a):
            return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        return dict(sid=scene.sid, caption=scene.caption, bg=scene.bg, relations=scene.relations,
                    sketch=array(scene.sketch), objects=[dict(cls=o.cls, phrase=o.phrase, box=o.box,
                    mask=array(o.mask), sketch=array(o.sketch)) for o in scene.objects])

    def signature(self, scene, method, seed):
        kind, cfg = (method, self.variants[method]) if method in self.variants else self.baselines[method]
        return digest(dict(context=self.identity, scene=self.scene_identity(scene), method=method,
                           kind=kind, seed=seed, cfg=cfg.to_dict()))

    def valid_image(self, split, method, scene, seed):
        p = self.img_path(split, method, scene.sid, seed)
        try:
            meta = json.load(open(p[:-4] + '.json'))
            if self.capture_dense_stages and method in self.variants:
                relative = os.path.join(split, method, "_diagnostics", f"{scene.sid}_s{seed}")
                expected = {os.path.join(relative, name + ".png") for name in ("m4_canvas", "m4_refined")}
                if expected != set(meta.get("diagnostics", {})):
                    return False
                bank = Path(self.obj_dir(split, meta["m2_key"], scene.sid))
                if file_hash(bank / "objects.json") != meta["m2_bank_sha256"]:
                    return False
                checksums = json.loads((bank / "objects.json").read_text())["checksums"]
                if any(file_hash(bank / name) != sha for name, sha in checksums.items()):
                    return False
            return meta.get('signature') == self.signature(scene, method, seed) and meta.get('sha256') == file_hash(p) and all(
                file_hash(os.path.join(self.out_root, rel)) == h for rel, h in meta.get('diagnostics', {}).items())
        except (OSError, ValueError, KeyError):
            return False

    def archive(self, paths):
        stamp = uuid.uuid4().hex
        for p in paths:
            if os.path.exists(p):
                dst = os.path.join(self.out_root, '_stale', stamp, os.path.relpath(p, self.out_root))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.rename(p, dst)

    # ------------------------------------------------------------------ M2 cache
    def _load_objs(self, split, key, scene: Scene) -> Optional[List[ObjectResult]]:
        d = self.obj_dir(split, key, scene.sid)
        meta = os.path.join(d, "objects.json")
        if not os.path.exists(meta):
            return None
        m = json.loads(Path(meta).read_text())
        out = []
        for i, r in enumerate(m["objects"]):
            img = cv2.cvtColor(cv2.imread(os.path.join(d, f"obj_{i:02d}.png")), cv2.COLOR_BGR2RGB)
            mask = cv2.imread(os.path.join(d, f"mask_{i:02d}.png"), cv2.IMREAD_GRAYSCALE) > 127
            sk = cv2.imread(os.path.join(d, f"sk_{i:02d}.png"), cv2.IMREAD_GRAYSCALE)
            alternate = None
            if "alternate" in r:
                alt_img = cv2.cvtColor(cv2.imread(os.path.join(d, f"alt_{i:02d}.png")), cv2.COLOR_BGR2RGB)
                alt_mask = cv2.imread(os.path.join(d, f"altmask_{i:02d}.png"), cv2.IMREAD_GRAYSCALE) > 127
                alt = dict(r["alternate"])
                if "info" in alt:
                    alt["info"] = CropInfo(**alt["info"])
                    alt["sketch_crop"] = cv2.imread(os.path.join(d, f"altsk_{i:02d}.png"), cv2.IMREAD_GRAYSCALE)
                alternate = RankedCrop(alt_img, alt_mask, **alt)
            out.append(ObjectResult(img, mask, CropInfo(**r["info"]), r["score"], r["candidates"], sk,
                                    r.get("candidate_index"), alternate))
        return out

    def _save_objs(self, split, key, scene: Scene, objs: List[ObjectResult], m2_time: float):
        d = self.obj_dir(split, key, scene.sid)
        os.makedirs(d, exist_ok=True)
        records = []
        for i, r in enumerate(objs):
            _save_png(os.path.join(d, f"obj_{i:02d}.png"), r.img)
            _save_png(os.path.join(d, f"mask_{i:02d}.png"), (r.mask * 255).astype(np.uint8))
            _save_png(os.path.join(d, f"sk_{i:02d}.png"), r.sketch_crop)
            record = dict(info=r.info.__dict__, score=r.score, candidates=r.candidates, candidate_index=r.candidate_index)
            if r.alternate is not None:
                _save_png(os.path.join(d, f"alt_{i:02d}.png"), r.alternate.img)
                _save_png(os.path.join(d, f"altmask_{i:02d}.png"), (r.alternate.mask * 255).astype(np.uint8))
                record["alternate"] = dict(score=r.alternate.score, candidate_index=r.alternate.candidate_index)
                if r.alternate.info is not None:
                    record["alternate"]["info"] = r.alternate.info.__dict__
                    _save_png(os.path.join(d, f"altsk_{i:02d}.png"), r.alternate.sketch_crop)
            records.append(record)
        atomic_json(os.path.join(d, "objects.json"), dict(m2_time=m2_time, objects=records))

    # ------------------------------------------------------------------ main loop
    def run(self, scene_dirs: Sequence[str], methods: Sequence[str], seeds: Sequence[int], split: str,
            max_minutes: Optional[float] = None, verbose: bool = True):
        items = [(split, d, [(m, s) for m in methods for s in seeds]) for d in scene_dirs]
        return self.run_items(items, max_minutes, verbose)

    def pending_items(self, items):
        """Validate a scene once per group, avoiding repeated Drive reads for every method/seed."""
        pending = []
        for split, directory, pairs in items:
            scene = load_scene(directory)
            todo = [(m, seed) for m, seed in pairs if not self.valid_image(split, m, scene, seed)]
            if todo:
                pending.append((split, directory, todo))
        return pending

    def run_items(self, items, max_minutes: Optional[float] = None, verbose: bool = True):
        """items: [(split, scene_dir, [(method, seed), ...])]. Mỗi cảnh xử lý một lần cho mọi (method, seed)."""
        t_start = time.time()
        stats = dict(done=0, skipped=0, failed=0)
        for si, (split, sdir, pairs) in enumerate(items):
            if max_minutes and (time.time() - t_start) / 60 > max_minutes:
                print(f"Dừng do hết ngân sách thời gian ({max_minutes} phút). Chạy lại ô này để tiếp tục.")
                break
            scene = load_scene(sdir)
            todo = [(m, s) for m, s in pairs if not self.valid_image(split, m, scene, s)]
            stats["skipped"] += len(pairs) - len(todo)
            if not todo:
                continue
            if verbose:
                el = (time.time() - t_start) / 60
                print(f"[{si + 1}/{len(items)}] {split}/{scene.sid} (n={scene.n}): {len(todo)} ảnh | {el:.0f} phút")
            try:
                self._run_scene(scene, todo, split, stats)
            except Exception as e:
                stats["failed"] += 1
                eng = self.eng
                eng.reset_identity()
                eng.ctrl.clear_regions()
                eng.ctrl.reset_maps()
                eng.ctrl.store = False
                traceback.print_exc()
                from .runlog import log_exception
                log_exception("generate_scene", e, context=f"{split}/{scene.sid} todo={todo}")
                if stats["failed"] >= 3 and stats["done"] == 0:
                    raise RuntimeError("The first 3 scenes all failed; stopping so the error can be fixed "
                                       "(see results/logs/LATEST_ERROR.txt)") from e
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        print("Tổng kết:", stats, f"- {(time.time() - t_start) / 60:.1f} phút")
        return stats

    def _write(self, split, method, scene, seed, img, log, cfg=None):
        p = self.img_path(split, method, scene.sid, seed)
        self.archive([p, p[:-4] + '.json'])
        _save_png(p, img)
        rec = dict(method=method, sid=scene.sid, seed=seed, n_obj=scene.n, **log)
        if cfg is not None:
            rec["cfg"] = cfg.to_dict()
        rec.update(signature=self.signature(scene, method, seed), sha256=file_hash(p))
        atomic_json(p[:-4] + '.json', _jsonable(rec))

    def _diagnostic(self, split, method, sid, seed, log):
        def save(name, image):
            rel = os.path.join(split, method, '_diagnostics', f'{sid}_s{seed}', name + '.png')
            dest = os.path.join(self.out_root, rel)
            _save_png(dest, image)
            log.setdefault('diagnostics', {})[rel] = file_hash(dest)
        return save

    def _objects(self, split, scene: Scene, cfg: OCSDConfig, seed: int, object_indices=None):
        """M2 objects of `cfg` for this scene (cached on disk); drawn again per seed when cfg.m2_per_seed.
        Returns (cache key, objects, M2 time of the cached set)."""
        indices = None if object_indices is None else list(object_indices)
        if indices is not None and (indices != sorted(set(indices)) or any(i < 0 or i >= scene.n for i in indices)):
            raise ValueError("Invalid original object indices")
        key = m2_dir_key(cfg, seed)
        if indices is not None:
            key += '_subset_' + digest(indices)[:16]
        meta_path = os.path.join(self.obj_dir(split, key, scene.sid), 'objects.json')
        sig = digest(dict(context=self.identity, scene=self.scene_identity(scene), key=key))
        try:
            meta = json.loads(Path(meta_path).read_text())
            count = scene.n if indices is None else len(indices)
            checksums = meta["checksums"]
            prefixes = ["obj", "mask", "sk"]
            valid = meta.get('signature') == sig and len(meta["objects"]) == count
            if scene.n >= 8 and cfg.K >= 2:
                prefixes.extend(["alt", "altmask"])
                if cfg.m2_frame_second:
                    prefixes.append("altsk")
                valid = valid and meta.get("ranked_objects_digest") == digest(meta["objects"])
                for record in meta["objects"]:
                    first, second = record["candidate_index"], record["alternate"]["candidate_index"]
                    valid = (valid and type(first) is int and type(second) is int and first != second
                             and 0 <= first < cfg.K and 0 <= second < cfg.K and record["candidates"] == cfg.K
                             and record["score"] >= record["alternate"]["score"])
                    if cfg.m2_frame_second:
                        valid = valid and "info" in record["alternate"]
            valid = valid and all(f"{prefix}_{i:02d}.png" in checksums for i in range(count) for prefix in prefixes)
            valid = valid and all(file_hash(os.path.join(os.path.dirname(meta_path), f)) == h
                                  for f, h in checksums.items())
        except (OSError, ValueError, KeyError, TypeError):
            valid = False
        if not valid:
            self.archive([self.obj_dir(split, key, scene.sid)])
        objs = self._load_objs(split, key, scene)
        if objs is None:
            t0 = time.time()
            compute_before = dict(self.eng.compute)
            objs = object_branch(self.eng, self.vis, scene, cfg, seed=seed if cfg.m2_per_seed else 0,
                                 **({} if indices is None else dict(object_indices=indices)))
            m2_time = time.time() - t0
            self._save_objs(split, key, scene, objs, m2_time)
            meta = json.loads(Path(meta_path).read_text())
            if scene.n >= 8 and cfg.K >= 2:
                if any(r.alternate is None for r in objs):
                    raise ValueError("M2 produced an incomplete dense donor bank")
                meta["ranked_objects_digest"] = digest(meta["objects"])
            meta.update(object_indices=indices, compute=self.eng.compute_delta(compute_before), signature=sig, checksums={p.name:file_hash(p) for p in Path(meta_path).parent.glob('*.png')})
            atomic_json(meta_path, meta)
        else:
            m2_time = meta.get("m2_time")
        if indices is not None:
            sparse = [None] * scene.n
            for i, obj in zip(indices, objs):
                sparse[i] = obj
            objs = sparse
        return key, objs, m2_time

    def _run_scene(self, scene: Scene, todo, split, stats):
        eng, vis = self.eng, self.vis
        if hasattr(vis, "set_scene"):   # chỉ dùng trong kiểm thử với bộ phát hiện giả
            vis.set_scene(scene)
        unknown = [x for x in todo if x[0] not in self.variants and x[0] not in self.baselines]
        if unknown:
            raise KeyError(f"Phương pháp không xác định: {sorted({m for m, _ in unknown})}")
        two_branch = [x for x in todo if x[0] in self.baselines and self.baselines[x[0]][0] in COLLAGE_BASELINES]
        gligen_pool = {}  # per-scene only; identical configs/seeds share generation across semantic controls
        # ---- baseline một nhánh
        for m, s in [x for x in todo if x[0] in self.baselines and x not in two_branch]:
            kind, cfg = self.baselines[m]
            log = {}
            compute_before = dict(eng.compute)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            if kind in ("grounded_repair", "grounded_repair_no_m2", "grounded_repair_sparse",
                        "gligen_layout5", "gligen_semantic5", "semantic_repair", "instance_repair", "instance_repair_focus", "instance_repair_count", "instance_repair_count_global", "instance_repair_count_init", "instance_repair_count_blend", "instance_repair_count_clean", "instance_repair_count_context", "instance_repair_count_matte_hard", "instance_repair_count_matte_soft"):
                from .screening import grounded_repair
                def get_objects(indices=None):
                    started = time.time()
                    m2_before = dict(eng.compute)
                    key, objs, elapsed = self._objects(split, scene, cfg, s, indices)
                    log.update(m2_key=key, prep_times=dict(m2=elapsed), m2_lookup_seconds=time.time()-started,
                               m2_object_ids=list(range(scene.n)) if indices is None else indices,
                               m2_candidate_count=(scene.n if indices is None else len(indices))*cfg.K)
                    cache_meta = json.loads(Path(self.obj_dir(split, key, scene.sid), 'objects.json').read_text())
                    log['m2_compute'] = cache_meta.get('compute', {})
                    log['m2_compute_in_this_call'] = eng.compute_delta(m2_before)
                    return objs
                diagnose = self._diagnostic(split, m, scene.sid, s, log)
                if kind in ("gligen_layout5", "gligen_semantic5", "semantic_repair", "instance_repair", "instance_repair_focus", "instance_repair_count", "instance_repair_count_global", "instance_repair_count_init", "instance_repair_count_blend", "instance_repair_count_clean", "instance_repair_count_context", "instance_repair_count_matte_hard", "instance_repair_count_matte_soft"):
                    from .semantic import generate as semantic_generate, _gligen
                    def make_gligen(sample_seed):
                        key = (digest(cfg.to_dict()), sample_seed)
                        if key not in gligen_pool:
                            before = dict(eng.compute)
                            started = time.time()
                            image = _gligen(eng, scene, sample_seed, cfg, self.backbone, self.cache_dir)
                            gligen_pool[key] = (image, time.time()-started, eng.compute_delta(before))
                        else:
                            _, elapsed, work = gligen_pool[key]
                            log['gligen_reused_seconds'] = log.get('gligen_reused_seconds',0) + elapsed
                            cached = log.setdefault('gligen_compute_cached', {})
                            for field, value in work.items():
                                cached[field] = cached.get(field,0) + value
                        return gligen_pool[key][0]
                    generate_fn = semantic_generate
                    if kind in ('instance_repair','instance_repair_focus','instance_repair_count','instance_repair_count_global','instance_repair_count_init','instance_repair_count_blend','instance_repair_count_clean','instance_repair_count_context','instance_repair_count_matte_hard','instance_repair_count_matte_soft'):
                        from .instance_repair import generate as generate_fn
                    img = generate_fn(kind, eng, vis, scene, s, cfg, self.backbone, self.cache_dir,
                                      log, get_objects, diagnose, make_gligen=make_gligen)
                else:
                    img = grounded_repair(eng, vis, scene, s, cfg, self.backbone, self.cache_dir, log,
                                          get_objects, use_m2=kind != "grounded_repair_no_m2",
                                          sparse=kind == "grounded_repair_sparse", diagnose=diagnose)
            else:
                img = run_baseline(kind, eng, vis, scene, s, cfg, self.backbone, self.cache_dir, log)
            log["compute"] = eng.compute_delta(compute_before)
            if 'sampling_work_cap' in log:
                fields = ('unet_sample_calls', 'controlnet_sample_calls', 'gligen_unet_sample_calls')
                work = sum(log['compute'].get(k,0) + log.get('gligen_compute_cached',{}).get(k,0) + log.get('m2_compute',{}).get(k,0)
                           - log.get('m2_compute_in_this_call',{}).get(k,0) for k in fields)
                log['standalone_sampling_work'] = work
                if work > log['sampling_work_cap']:
                    raise RuntimeError('Semantic sampler exceeded its declared work cap')
            self._write(split, m, scene, s, img, log, cfg)
            stats["done"] += 1
        # ---- họ OCSD: nhóm theo bộ đối tượng M2 (theo seed nếu m2_per_seed) rồi khóa M3
        by_m2: Dict[str, list] = {}
        for m, s in [x for x in todo if x[0] in self.variants]:
            by_m2.setdefault(m2_dir_key(self.variants[m], s), []).append((m, s))
        for k2, items in by_m2.items():
            cfg0 = self.variants[items[0][0]]
            _, objs, m2_time = self._objects(split, scene, cfg0, items[0][1])
            fg = compose_foreground(scene, objs, cfg0)
            if not os.path.exists(os.path.join(self.obj_dir(split, k2, scene.sid), "fg.png")):
                _save_png(os.path.join(self.obj_dir(split, k2, scene.sid), "fg.png"), fg[0])
            by_m3: Dict[str, list] = {}
            for m, s in items:
                by_m3.setdefault(m3_key(self.variants[m]), []).append((m, s))
            for k3, its in by_m3.items():
                c3 = self.variants[its[0][0]]
                prep_log = {}
                id_tokens = None
                m3_time = 0.0
                compute_before = dict(eng.compute)
                if c3.use_identity:
                    t0 = time.time()
                    id_tokens = learn_identity(eng, scene, objs, c3, seed=0, log=prep_log)
                    m3_time = time.time() - t0
                m3_compute = eng.compute_delta(compute_before)
                for m, s in its:
                    cfg = self.variants[m]
                    fg_method = fg if cfg.placement_search == cfg0.placement_search else compose_foreground(scene, objs, cfg)
                    prep = Prepared(objs, fg_method, id_tokens, dict(m2=m2_time, m3=m3_time))
                    log = dict(prep_times=prep.times, m2_key=k2, m3_key=k3, **prep_log)
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    compute_before = dict(eng.compute)
                    details = {}
                    if self.capture_dense_stages:
                        details["diagnose"] = self._diagnostic(split, m, scene.sid, s, log)
                        log["m2_bank_sha256"] = file_hash(Path(self.obj_dir(split, k2, scene.sid)) / "objects.json")
                    img = generate(eng, vis, scene, prep, cfg, s, log=log, **details)
                    log["compute"] = eng.compute_delta(compute_before)
                    log["prep_compute"] = dict(m3=m3_compute, m2=json.load(open(os.path.join(self.obj_dir(split, k2, scene.sid), "objects.json"))).get("compute", {}))
                    self._write(split, m, scene, s, img, log, cfg)
                    stats["done"] += 1
                eng.reset_identity()
        # ---- baseline hai nhánh (collage): dùng bộ đối tượng M2 của chính cấu hình đó
        for m, s in two_branch:
            kind, cfg = self.baselines[m]
            k2, objs, m2_time = self._objects(split, scene, cfg, s)
            log = dict(prep_times=dict(m2=m2_time), m2_key=k2)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            compute_before = dict(eng.compute)
            img = run_collage(kind, eng, vis, scene, objs, s, cfg, log)
            log["compute"] = eng.compute_delta(compute_before)
            log["prep_compute"] = dict(m2=json.load(open(os.path.join(self.obj_dir(split, k2, scene.sid), "objects.json"))).get("compute", {}))
            self._write(split, m, scene, s, img, log, cfg)
            stats["done"] += 1
