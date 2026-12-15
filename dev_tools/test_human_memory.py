"""Synthetic public-pose tests for evidence retention and approach entry."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"participant"))
from policy import Sequence, calibration
from human_memory import HumanMemory
from human_approach import HumanApproach


def poses(x=0., yaw=0.):
    a=np.radians(yaw)/2
    return np.array([[x,0.,0.,np.cos(a),0.,0.,np.sin(a)],[0.,1.,0.,1.,0.,0.,0.]])


def frame(x=0., angle=0., visible=True, hold=False):
    a=np.radians(angle)
    o=dict(status="provisional", reason="ok", head_proxy_world_m=[x,0.,1.4],
           torso_proxy_world_m=[x,0.,1.1], forward_xy=[np.cos(a),np.sin(a)])
    return dict(candidates=[dict(cameras=[3],orientation=o)] if visible else [],
                geometry_hold=hold,points=np.empty((0,3)),colors=np.empty((0,3)),
                sources=np.empty((0,3),int))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.m=HumanMemory(calibration())

    def populate(self):
        for i in range(3):
            self.m.record(frame(),poses(i*.05),"turn",i)
        return self.m.consensus()

    def test_stationary_and_nonobserving_motion(self):
        for i in range(8):
            p=poses(yaw=179 if i%2 else -179)
            p[1,0]=i
            self.m.record(frame(),p,"nav",i)
        self.assertEqual(self.m.consensus()["view_counts"],[1])
        self.assertEqual(self.m.consensus()["status"],"uncertain")

    def test_competing_or_ambiguous(self):
        self.assertEqual(self.populate()["status"],"provisional")
        ambiguous=frame()
        ambiguous["candidates"]*=2
        self.m.record(ambiguous,poses(.5),"turn",3)
        self.m.record(frame(hold=True),poses(.5),"turn",4)
        for i in range(2):
            self.m.record(frame(angle=90),poses(i*.05),"turn",5+i)
        self.assertEqual(self.m.consensus()["view_counts"],[3,2])
        self.assertEqual(self.m.consensus()["status"],"uncertain")

    def test_no_fallback_on_conflict_or_bad_geometry(self):
        ref=self.populate()
        ambiguous=frame()
        ambiguous["candidates"]*=2
        for bad in [frame(.3),frame(angle=40),frame(hold=True),ambiguous]:
            c=HumanApproach(calibration())
            c.early_reference=ref
            with patch("human_approach.localize",return_value=bad):
                self.assertIsNone(c.estimate({}))
            self.assertFalse(c.hands.frames)

    def test_live_preferred_and_cached_only_at_entry(self):
        c=HumanApproach(calibration())
        c.early_reference=self.populate()
        with patch("human_approach.localize",side_effect=[frame(.04),frame(visible=False)]):
            self.assertAlmostEqual(c.estimate({})[0][0],.04)
            self.assertEqual(c.result["orientation_source"],"live")
            c.total=40
            self.assertIsNone(c.estimate({}))
            self.assertAlmostEqual(c.hands.head[0],.04)

    def test_sequence_handoff_and_reset(self):
        class Turn:
            phase="success"
            def __init__(self, params): pass
            def status(self, obs): return self.phase

        class Approach(HumanApproach):
            def initialize(self, obs):
                self.head,self.forward=self.estimate(obs)
                self.phase="drive"
            def __call__(self, obs):
                return np.ones((2,9),np.float32)*.1

        seq=Sequence([("turn",Turn,1),("approach",Approach,2)])
        with patch("human_memory.localize",return_value=frame()), \
             patch("human_approach.localize",return_value=frame(visible=False)):
            for i in range(21):
                a=seq(dict(rgb=True,base_pose_world=poses(.005*i),base_twist_world=np.zeros((2,6))))
                np.testing.assert_allclose(a,.1 if i==20 else 0.)
        self.assertEqual(seq.child.result["orientation_source"],"early_consensus")
        self.assertEqual(seq.child.hands.frames,{0:[]})
        self.assertEqual(seq.child.hands.report()["status"],"uncertain")
        json.dumps(seq.diagnostics({}),allow_nan=False)
        seq.reset()
        self.assertEqual(seq.human_memory.consensus()["view_counts"],[])
