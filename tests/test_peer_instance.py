"""Check qualifier matching, fixed route budget, original donors and retention on tiny CPU fixtures."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from tools import peer_instance as peer


class PeerInstanceTests(unittest.TestCase):
    def test_missing_priority_and_appearance(self):
        labels = ['white cat','white cat','black cat','white cat','cat','dog']
        objects = [NS(phrase=text, cls=text.split()[-1]) for text in labels]
        detections = [{'box': (i,i,i+1,i+1)} for i in range(len(labels))]
        state = detections, {'matched': [(i,1.) if i != 0 else (-1,0.) for i in range(len(labels))]}
        choices = peer.route(NS(objects=objects), state, [.01,.11,.9,.11,.03,1.])
        self.assertEqual([(r['target'],r['donor']) for r in choices], [(0,1),(4,2)])
        self.assertTrue(choices[0]['target_missing'])

    def test_segmentation_clipped_and_protected_slot_loss_rejected(self):
        original = np.zeros((12,12,3), 'uint8')
        mask = peer.segment(lambda im,box: np.ones((12,12),bool), original, (1.,2.,11.,10.))
        self.assertEqual(mask.sum(), 80)
        self.assertFalse(mask[:2].any())
        scene = NS(objects=[NS(box=(0,0,12,12)) for _ in range(3)])
        state = [], dict(matched=[(0,1.), (1,1.), (-1,0.)])
        drop = [], dict(matched=[(-1,0.), (1,1.), (2,1.)])
        config=[dict(target=2,donor=0)]
        with patch.object(peer, 'allowed_region', return_value=mask), \
             patch.object(peer,'fit_donor', return_value=(original+1,dict(changed_pixels=144))), \
             patch.object(peer.core,'_detect', return_value=drop):
            result,steps=peer.apply(scene,original,state,config,lambda i: mask,None,
                                    NS(score=lambda im,obj:float(im.sum())))
        self.assertIs(result,original)
        self.assertTrue(steps[0]['target_recovered'])
        self.assertFalse(steps[0]['retained_all'])
        self.assertFalse(steps[0]['accepted'])

    def test_never_reuses_the_edited_donor_pixels(self):
        original=np.zeros((12,12,3),'uint8')
        mask=np.ones((12,12),bool)
        scene=NS(objects=[NS(box=(0,0,12,12)) for _ in range(3)])
        state=[],dict(matched=[(0,1.),(1,1.),(2,1.)])
        config=[dict(target=1,donor=0),dict(target=2,donor=1)]
        def fit(current,source,*args):
            self.assertIs(source,original)
            return current+1,dict(changed_pixels=144)
        with patch.object(peer,'allowed_region',return_value=mask), patch.object(peer,'fit_donor',side_effect=fit), \
             patch.object(peer.core,'_detect',return_value=state):
            result,steps=peer.apply(scene,original,state,config,lambda i: mask,None,
                                    NS(score=lambda im,obj:float(im.sum())))
        self.assertTrue(all(s['accepted'] for s in steps))
        self.assertTrue(np.all(result == 2))


if __name__=='__main__':
    unittest.main()
