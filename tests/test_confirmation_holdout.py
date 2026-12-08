"""Exercise the H6 gates and original dense benchmark without model downloads."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image

from tools import confirmation_holdout as run


class HoldoutWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.drive = Path(self.stack.enter_context(TemporaryDirectory()))
        self.stack.enter_context(patch.dict(run.peer.MODEL_REVISIONS, clear=True))
        # The data, donor configurations and historical reference scores use the paper manifests.
        # A separate tests-only protocol keeps synthetic output apart from registered outputs.
        plan, cfgs, historical = run.peer.load_protocol(run.ROOT/'assets/heldout_v5/selection.json')
        self.stack.enter_context(patch.object(run, 'load_plan', return_value=(
            {**plan, 'test_fixture': True}, cfgs, historical)))
        self.stack.enter_context(patch('torch.cuda.is_available',return_value=True))
        self.stack.enter_context(patch('torch.cuda.get_device_name',return_value='CPU fixture'))
        self.render = self.stack.enter_context(patch.object(run.donor_holdout, 'render', side_effect=self.donor_images))
        self.stack.enter_context(patch.object(run.routed_holdout, 'route', side_effect=self.routed_images))
        self.stack.enter_context(patch.object(run.peer.peer_instance, 'run_image',
                                              side_effect=lambda vis,s,img:(img,{'steps':[],'routes':[]})))
        self.stack.enter_context(patch.object(run, 'render_candidate', side_effect=self.candidate_images))
        vision = Mock()
        self.detector = vision.owlv2
        self.detector.side_effect = self.detect
        self.stack.enter_context(patch('ocsd.vision.Vision',return_value=vision))
        self.good, self.incumbent = 10, 6
        self.target_count = lambda path, seed, n: min(self.good, n)
        self.scenes = {}
        self.new_candidate_scenes = 0

    @staticmethod
    def write_png(path, count, scene_index, seed):
        path.parent.mkdir(exist_ok=True,parents=True)
        Image.new('RGB',(8,8),(count,scene_index,seed)).save(path)
        return run.file_hash(path)

    def donor_images(self, folder, paths, cfgs):
        for p in paths:
            meta=run.read(p/'scene.json')
            if p.name not in self.scenes:
                self.scenes[p.name]=(len(self.scenes),meta['objects'])
            index,_=self.scenes[p.name]
            for arm in run.donor_holdout.ARMS:
                for seed in run.study.SEEDS:
                    fname=folder/'outputs/quickdraw'/arm/f'{p.name}_s{seed}.png'
                    sha=self.write_png(fname,self.incumbent,index,seed)
                    run.atomic_json(fname.with_suffix('.json'),dict(
                        method=arm,sid=p.name,seed=seed,n_obj=meta['n_obj'],cfg=cfgs[arm].to_dict(),
                        sha256=sha,scene_time=.1,verify=[{'kind':'full','score':1.0}]))

    def routed_images(self,folder,paths,choices,cfg,rule):
        receipts=[]
        for p in paths:
            path=folder/'decisions'/f'{p.name}.json'
            if not path.exists():
                items=[x for x in choices if x['sid']==p.name]
                images, audits={},{}
                for seed in run.study.SEEDS:
                    images[str(seed)]={arm:self.write_png(folder/'finals'/arm/f'{p.name}_s{seed}.png',
                                      self.incumbent,self.scenes[p.name][0],seed)
                                      for arm in run.routed_holdout.LABELS.values()}
                    audits[str(seed)]={'sid':p.name,'seed':seed}
                run.atomic_json(path,dict(sid=p.name,choice_id=run.digest(items),images=images,audits=audits))
            receipts.append(run.read(path))
        return receipts

    def candidate_images(self,folder,paths,sources,cfg):
        receipts=[]
        for p,source in zip(paths,sources,strict=True):
            path=folder/'candidate_decisions'/f'{p.name}.json'
            if not path.exists():
                self.new_candidate_scenes+=1
                index,objects=self.scenes[p.name]
                rows={}
                for seed in run.study.SEEDS:
                    target=run.image_path(folder,p.name,seed,run.CANDIDATE)
                    sha=self.write_png(target,self.target_count(p,seed,len(objects)),index,seed)
                    other=run.auxiliary_render.image_path(folder,p.name,seed+2)
                    other.parent.mkdir(parents=True,exist_ok=True)
                    other.write_bytes(target.read_bytes())
                    ref=source['images'][str(seed)][run.peer.CANDIDATE]
                    rows[str(seed)]=dict(reference=ref,candidate=sha,selected='auxiliary',auxiliary_seed=seed+2,
                                         sample_hashes={'peer':ref,'auxiliary':sha},internal={
                                         'peer':dict(robust_count=1,quality=.5), 'auxiliary':dict(robust_count=2,quality=.6)})
                run.atomic_json(folder/'auxiliary/decisions'/f'{p.name}.json',
                                dict(sid=p.name,seeds=[2,3],images={str(s+2):rows[str(s)]['candidate'] for s in run.study.SEEDS}))
                run.atomic_json(path,dict(sid=p.name,source=run.digest(source),rows=rows,
                                          auxiliary_receipt=run.file_hash(folder/'auxiliary/decisions'/f'{p.name}.json')))
            receipts.append(run.verify_images(folder,p.name,source))
        run.freeze(folder/'candidate_decisions.json',receipts)
        return receipts

    def detect(self,image,classes,thr):
        self.assertEqual(thr,.30)
        count,index,_=map(int,image[0,0])
        _,objs=next(rec for rec in self.scenes.values() if rec[0]==index)
        self.assertEqual(classes,[o['cls'] for o in objs])
        return [dict(cls=o['cls'],box=o['box'],score=.9) for o in objs[:count]]

    def test_pass_resume_and_evaluate_original_comparators(self):
        with patch.object(run.paper_dense_inputs,'paper_scenes') as paper:
            with self.assertRaises((FileNotFoundError,ValueError)):
                run.run(self.drive,'paper')
            paper.assert_not_called()
        archive=run.run(self.drive,'h6')
        h6=archive.parent
        self.assertTrue(run.read(h6/'report.json')['passed'])
        self.assertEqual(run.read(h6/'report.json')['counts'][run.CANDIDATE],{'n_obj':206,'n_preserved':206})
        lock=run.confirm_h6(h6.parent)
        self.detector.reset_mock()
        self.render.reset_mock()
        self.assertEqual(run.run(self.drive,'h6'),archive)
        self.assertEqual(run.confirm_h6(h6.parent),lock)
        self.detector.assert_not_called()
        self.render.assert_not_called()
        self.assertEqual(self.new_candidate_scenes,12)
        original=run.run(self.drive,'paper')
        report=run.read(original.parent/'report.json')
        self.assertTrue(report['passed'])
        self.assertTrue(report['benchmark']['first_including_peer'])
        self.assertEqual(report['h6_report_sha256'],lock)
        self.assertEqual(report['counts'][run.CANDIDATE],{'n_obj':324,'n_preserved':324})
        refs=run.study.references()[0]
        self.assertEqual(set(report['per_scene']),set(refs['scenes']))
        self.assertEqual(set(report['benchmark']['comparisons']),set(refs['method_labels']))
        for package,n in ((archive,12),(original,18)):
            with ZipFile(package) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(sum(name.endswith('.png') for name in z.namelist()),4*n)
                for name in ('report.json','per_image.csv','candidate_decisions.json'):
                    self.assertEqual(z.read(package.parent.name+'/'+name),(package.parent/name).read_bytes())
        target=next((h6/'candidate_finals').glob('*.png'))
        target.write_bytes(b'invalid')
        with self.assertRaises(ValueError):
            run.confirm_h6(h6.parent)

    def test_exact_eighty_percent_is_not_a_pass(self):
        paths=run.h6_inputs()
        ns={p.name:run.read(p/'scene.json')['n_obj'] for p in paths}
        empty=set(sorted(sid for sid in ns if ns[sid]==8)[:2])
        partial=next(sid for sid in sorted(ns) if ns[sid]==10)
        # Four zero-valued observations and two four-slot deficits on ten-object layouts
        # remove exactly 4.8 of 24 image-level OPR units from an otherwise full panel.
        self.target_count=lambda path,seed,n: 0 if path.name in empty else n-4 if path.name==partial else n
        self.incumbent=1
        archive=run.run(self.drive,'h6')
        report=run.read(archive.parent/'report.json')
        self.assertAlmostEqual(report['opr'],.80)
        self.assertGreater(report['effect']['delta'],0.)
        self.assertFalse(report['passed'])
        with patch.object(run.paper_dense_inputs,'paper_scenes') as paper:
            with self.assertRaises(ValueError):
                run.run(self.drive,'paper')
            paper.assert_not_called()

    def test_tie_and_below_threshold_close_promotion_even_with_changed_report(self):
        for num,base,proposed in ((1,5,6),(2,10,10)):
            with self.subTest(base=base,proposed=proposed):
                self.incumbent,self.good=base,proposed
                folder=self.drive/str(num)
                archive=run.run(folder,'h6')
                path=archive.parent/'report.json'
                report=run.read(path)
                self.assertFalse(report['passed'])
                report['passed']=True
                run.atomic_json(path,report)
                with patch.object(run.paper_dense_inputs,'paper_scenes') as paper:
                    with self.assertRaises(ValueError):
                        run.run(folder,'paper')
                    paper.assert_not_called()


if __name__=='__main__':
    unittest.main()
