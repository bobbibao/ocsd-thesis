"""Ensure additional whole-scene samples use actual seeds and match the published peer method."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
from PIL import Image

from ocsd import dense_study
from ocsd.provenance import atomic_json, file_hash
from test_routed_generation import FixtureClip, grid_scene
from tools import auxiliary_render as aux, peer_instance, routed_candidate, routed_generation


class AuxiliaryRenderTests(TestCase):
    def setUp(self):
        self.scene = grid_scene()
        self.cfg = dense_study.configurations(dense_study.references()[0],fixed=True)[dense_study.ALTERNATE]
        self.engine = SimpleNamespace(lora=mock.Mock(),control_tensor=lambda x:x)
        self.vis = SimpleNamespace(clip=FixtureClip(), gdino=self.detect,
                                   sam=lambda im,box:np.zeros(im.shape[:2],bool))
        self.framed = np.zeros((512,512,3),np.uint8)
        self.framed[:,:,0] = 255
        self.fresh = np.zeros_like(self.framed)
        self.fresh[:,:,1] = 255

    def starts(self,seeds):
        sources = {}
        for seed in seeds:
            pixels = np.zeros_like(self.framed)
            pixels[:,:,2] = seed+20
            mode = 'primary' if seed%2==0 else 'alternate'
            sources[seed] = pixels, dict(method=f'ocsd_{mode}_donor',sid=self.scene.sid,seed=seed,n_obj=self.scene.n,
                                         cfg=self.cfg.replace(m5_repair_donor=mode).to_dict(),sha256=f'example-{seed}',
                                         donor_repair=dict(final_missing_ids=[0]))
        return sources

    def detect(self, im, labels, *, thr):
        if thr == .25:
            return []
        rows=[]
        for i,obj in enumerate(self.scene.objects):
            x,y=obj.box[:2]
            if i>0 or im[y+25,x+27,1]>0:
                rows.append(dict(cls=obj.cls,box=obj.box,score=.8))
        return rows

    def test_same_pixels_and_decisions_as_frozen_router_followed_by_peer(self):
        starts = self.starts((0,1))
        with mock.patch.object(routed_generation,'sample',return_value=[self.framed]), \
                mock.patch.object(routed_candidate.method,'sample',return_value=[self.fresh]):
            original = routed_candidate.run_scene(self.engine,self.vis,self.scene,self.cfg,starts,
                                                  acceptance='clip',extra_slot_budget=4,redraw=True,align=False)
            produced,draws=aux.complete_scene(self.engine,self.vis,self.scene,self.cfg,starts,(0,1))
        self.assertEqual({r['kind'] for r in draws},{'original','fresh'})
        for seed in (0,1):
            reference = original[seed]
            final,peer = peer_instance.run_image(self.vis,self.scene,reference['candidate'])
            np.testing.assert_array_equal(produced[seed]['image'],final)
            audit = produced[seed]['audit']
            self.assertEqual(audit['peer'],peer)
            self.assertEqual(audit['seed'],seed)
            self.assertEqual(audit['redraw_steps'],reference['audit']['redraw_steps'])
            self.assertTrue(audit['redraw_steps'][0]['accepted'])
            self.assertEqual(audit['steps'],reference['audit']['steps'])
            self.assertEqual(audit['selected'],reference['audit']['selected'])
            self.assertEqual(len(audit['selected']),4)

    def test_true_auxiliary_seed_retained_and_mismatched_log_rejected(self):
        starts=self.starts((2,3))
        with mock.patch.object(routed_generation,'sample',return_value=[self.framed]), \
                mock.patch.object(routed_candidate.method,'sample',return_value=[self.fresh]):
            outputs,_=aux.complete_scene(self.engine,self.vis,self.scene,self.cfg,starts)
            self.assertEqual(set(outputs),{2,3})
            for seed,item in outputs.items():
                self.assertEqual(item['audit']['seed'],seed)
                self.assertEqual(item['image'][0,0,2],seed+20)
            starts[2][1]['seed']=0
            with self.assertRaises(ValueError):
                aux.complete_scene(self.engine,self.vis,self.scene,self.cfg,starts)

    def test_render_resume_and_corruption(self):
        from ocsd.runner import Runner
        with ExitStack() as ctx:
            folder = Path(ctx.enter_context(TemporaryDirectory()))
            configs = {arm:self.cfg.replace(m5_repair_donor=mode) for arm,mode in
                       zip(aux.donor_replay.DONORS,('primary','alternate'))}
            ctx.enter_context(mock.patch.object(aux,'load_scene',return_value=self.scene))
            ctx.enter_context(mock.patch('torch.cuda.is_available',return_value=True))
            ctx.enter_context(mock.patch('ocsd.engine.Engine.from_pretrained',return_value=self.engine))
            self.vis.unload = mock.Mock()
            ctx.enter_context(mock.patch('ocsd.vision.Vision',return_value=self.vis))
            runner = mock.create_autospec(Runner,instance=True)
            runner.valid_image.return_value=True
            def generate(paths,arms,seeds,split):
                self.assertEqual(seeds,(2,3))
                for seed,(pixels,_) in self.starts(seeds).items():
                    for arm in arms:
                        stem=folder/'outputs'/split/arm/f'{self.scene.sid}_s{seed}'
                        stem.parent.mkdir(exist_ok=True,parents=True)
                        Image.fromarray(pixels).save(stem.with_suffix('.png'))
                        atomic_json(stem.with_suffix('.json'),dict(method=arm,seed=seed,sid=self.scene.sid,
                                    n_obj=self.scene.n,cfg=configs[arm].to_dict(),verify=[dict(kind='full',score=1.)],
                                    donor_repair=dict(final_missing_ids=[0]),sha256=file_hash(stem.with_suffix('.png'))))
            runner.run.side_effect=generate
            factory=ctx.enter_context(mock.patch('ocsd.runner.Runner',return_value=runner))
            ctx.enter_context(mock.patch.object(routed_generation,'sample',return_value=[self.framed]))
            ctx.enter_context(mock.patch.object(routed_candidate.method,'sample',return_value=[self.fresh]))
            paths = [Path(self.scene.sid)]
            first = aux.render(folder,paths,configs)
            self.assertEqual(aux.render(folder,paths,configs),first)
            self.assertEqual(factory.call_count,1)
            self.assertEqual(len(first),1)
            for seed in (2,3):
                self.assertEqual(first[0]['images'][str(seed)],file_hash(aux.image_path(folder,self.scene.sid,seed)))
            with mock.patch.object(self.scene,'caption','different prompt for the same scene ID'):
                with self.assertRaises(ValueError):
                    aux.render(folder,paths,configs)
            manifest = folder/'auxiliary/decisions'/f'{self.scene.sid}.json'
            prior = manifest.read_bytes()
            altered = aux.read(manifest)
            altered['audits']['2']['selected'] = []
            atomic_json(manifest,altered)
            with self.assertRaises(ValueError):
                aux.render(folder,paths,configs)
            manifest.write_bytes(prior)
            aux.image_path(folder,self.scene.sid,3).write_bytes(b'corrupted')
            with self.assertRaises(ValueError):
                aux.render(folder,paths,configs)
            self.assertEqual(factory.call_count,1)
