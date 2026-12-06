"""Exercise H5 selection, sealed scoring, promotion and resume with CPU-only image fixtures."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ocsd.sketch import Scene, SceneObject
from tools import peer_holdout as run


class PeerHoldoutTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.temp = Path(self.stack.enter_context(TemporaryDirectory()))
        self.drive = self.temp/'drive'
        self.selection = run.H5/'selection.json'
        self.paths = []
        self.baseline_count, self.candidate_count = 7, 9
        for level in ('complex', 'medium', 'simple'):
            for index in range(4):
                sid = f'h5_qd_8p_{level}_{index:03}'
                path = self.temp/'layouts'/sid
                run.atomic_json(path/'scene.json', {'sid': sid, 'complexity': level, 'n_obj': 10})
                self.paths.append(path)
        self.stack.enter_context(patch.dict(run.MODEL_REVISIONS, clear=True))
        self.stack.enter_context(patch('torch.cuda.is_available',return_value=True))
        self.stack.enter_context(patch('torch.cuda.get_device_name',return_value='CPU fixture'))
        self.stack.enter_context(patch.object(run,'h5_paths',return_value=self.paths))
        self.stack.enter_context(patch.object(run,'load_scene',side_effect=self.scene))
        self.render = self.stack.enter_context(patch.object(run.donor_holdout,'render'))
        self.stack.enter_context(patch.object(run.donor_holdout,'select_from_outputs',side_effect=self.choices))
        self.baseline = self.stack.enter_context(patch.object(run.routed_holdout,'route',side_effect=self.source_images))
        self.edit = self.stack.enter_context(patch.object(run.peer_instance,'run_image',side_effect=self.peer_image))
        self.vis = Mock()
        self.vis.owlv2.side_effect = self.detect
        self.stack.enter_context(patch('ocsd.vision.Vision',return_value=self.vis))

    def scene(self, directory):
        meta = run.read(Path(directory)/'scene.json')
        mask = np.ones((8,8),dtype=bool)
        sketch = np.zeros((8,8),dtype=np.uint8)
        objects = [SceneObject(f'class-{i}', f'class-{i}', (5+i*20,15,15+i*20,45),mask,sketch)
                   for i in range(meta['n_obj'])]
        self.current_scene = Scene(meta['sid'],sketch,objects,'in a park','objects',[(0,1,'left_of')],meta)
        return self.current_scene

    def choices(self, folder, paths):
        return [dict(sid=path.name,seed=seed,n_obj=run.read(path/'scene.json')['n_obj'],
                     selected=run.donor_holdout.ARMS[0],two_render_seconds=1.5)
                for path in paths for seed in (0,1)]

    def source_images(self,folder,paths,choices,cfg,policy):
        self.assertEqual({k:policy[k] for k in run.POLICY},run.POLICY)
        receipts = []
        for path in paths:
            items = [c for c in choices if c['sid'] == path.name]
            rec = dict(sid=path.name,choice_id=run.digest(items),images={},audits={},route_seconds=.1)
            for seed in (0,1):
                images={}
                for donor in run.donor_holdout.ARMS:
                    stem=folder/'outputs/quickdraw'/donor/f'{path.name}_s{seed}'
                    stem.parent.mkdir(parents=True,exist_ok=True)
                    Image.new('RGB',(8,8),(self.baseline_count,seed,0)).save(stem.with_suffix('.png'))
                    run.atomic_json(stem.with_suffix('.json'),dict(sid=path.name,seed=seed,method=donor))
                for arm in run.routed_holdout.LABELS.values():
                    dest=folder/'finals'/arm/f'{path.name}_s{seed}.png'
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    Image.new('RGB',(8,8),(self.baseline_count,seed,0)).save(dest)
                    images[arm]=run.file_hash(dest)
                rec['images'][str(seed)] = images
                rec['audits'][str(seed)] = dict(sid=path.name,seed=seed,stage1={'seconds':.01},
                                               stage2_seconds=.02,redraw_seconds=.03,align_seconds=0)
            receipt=folder/'decisions'/f'{path.name}.json'
            run.atomic_json(receipt,rec)
            receipts.append(rec)
        return receipts

    def peer_image(self,vis,scene,original):
        candidate = original.copy()
        candidate[...,0] = min(self.candidate_count,scene.n)
        return candidate, dict(routes=[],steps=[])

    def detect(self,image,classes,thr):
        self.assertEqual(thr,.30)
        self.assertEqual(classes,[o.cls for o in self.current_scene.objects])
        return [dict(cls=o.cls,box=o.box,score=.99) for o in self.current_scene.objects[:int(image[0,0,0])]]

    def test_pass_revalidate_and_resume_without_rerunning_detectors(self):
        with patch.object(run.paper_dense_inputs,'paper_scenes') as paper:
            with self.assertRaises((ValueError,FileNotFoundError)):
                run.run(self.drive,self.selection,'paper')
            paper.assert_not_called()
            archive = run.run(self.drive,self.selection)
        h5=archive.parent
        report=run.read(h5/'report.json')
        self.assertTrue(report['passed'])
        self.assertAlmostEqual(report['opr'],.9)
        self.assertEqual(len(report['per_scene']),12)
        self.assertEqual(set(report['by_complexity']),{'simple','medium','complex'})
        self.assertEqual(report['counts'][run.CANDIDATE]['n_preserved'],216)
        self.assertEqual(report['counts'][run.BASE]['n_obj'],240)
        self.assertEqual(self.edit.call_count,24)
        self.assertEqual(self.vis.owlv2.call_count,48)
        with ZipFile(archive) as z:
            self.assertIsNone(z.testzip())
        self.assertEqual(run.confirmed_h5(h5.parent),run.file_hash(h5/'report.json'))
        previous=run.file_hash(h5/'report.json')
        self.render.reset_mock()
        self.edit.reset_mock()
        self.vis.owlv2.reset_mock()
        self.assertEqual(run.run(self.drive,self.selection),archive)
        self.assertEqual(run.file_hash(h5/'report.json'),previous)
        self.render.assert_not_called()
        self.edit.assert_not_called()
        self.vis.owlv2.assert_not_called()
        dest=next((h5/'peer_finals').glob('*.png'))
        dest.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            run.confirmed_h5(h5.parent)

    def test_boundary_and_tied_reference_never_open_paper(self):
        for i,(ref,candidate) in enumerate(((7,8),(9,9))):
            with self.subTest(ref=ref,candidate=candidate):
                self.baseline_count,self.candidate_count=ref,candidate
                archive=run.run(self.drive/str(i),self.selection)
                h5=archive.parent
                report=run.read(h5/'report.json')
                self.assertAlmostEqual(report['opr'],candidate/10)
                self.assertFalse(report['passed'])
                report['passed']=True
                run.atomic_json(h5/'report.json',report)
                with patch.object(run.paper_dense_inputs,'paper_scenes') as paper, self.assertRaises(ValueError):
                    run.run(self.drive/str(i),self.selection,'paper')
                paper.assert_not_called()

    def test_slot_receipts_and_selection_integrity(self):
        forged=self.temp/'modified_selection.json'
        changed=run.read(self.selection)
        changed['baseline_policy']['budget']=2
        run.atomic_json(forged,changed)
        with self.assertRaises(ValueError):
            run.load_protocol(forged)
        archive=run.run(self.drive,self.selection)
        h5=archive.parent
        cache=next((h5/'scores').glob('*.json'))
        rec=run.read(cache)
        rec['rows'][0]['matched_slots']='[true]'
        rec['rows_sha256']=run.digest(rec['rows'])
        run.atomic_json(cache,rec)
        with self.assertRaises(ValueError):
            run.confirmed_h5(h5.parent)
        cache.unlink()
        with self.assertRaises((ValueError,FileNotFoundError)):
            run.confirmed_h5(h5.parent)


if __name__=='__main__':
    unittest.main()
