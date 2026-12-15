"""Offline regression tests for the open-gripper strafe and hover handoff."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from policy import calibration, DualTabletopPregrasp, SecondGrasp


class LateralTests(unittest.TestCase):
    def setUp(self):
        self.obs=dict(base_pose_world=np.array([[2.,0,0,1,0,0,0],[0.,0,0,1,0,0,0]]),
                      base_twist_world=np.zeros((2,6)),controller_target=np.zeros((2,6)),
                      grasp_pose_base=np.zeros((2,7)),gripper_close_command=np.zeros((2,1)))
        self.mid=np.array([.4,0.,.8])
        self.c=self.controller(DualTabletopPregrasp,"align")

    def controller(self,kind,phase):
        c=kind(calibration())
        c.start=self.obs["base_pose_world"].copy()
        c.park=c.start.copy()
        c.targets=[np.array([2.4,0.,.6]),np.array([.4,.026,.6])]
        c.surface=[.6,.6]
        c.measure=Mock(return_value=(None,self.mid,1.))
        c.geometry=Mock(return_value=.69)
        c.model=Mock(runtime_hold=False,last_validation=[])
        c.sweep_clear=Mock(return_value=True)
        c.reference(self.obs)
        c.change(phase)
        return c

    def test_threshold_jitter(self):
        c=self.c
        for j in range(10):
            c.targets[1][1]=.0119 if j%2 else .01211
            action=c(self.obs)
            if j==0: self.assertGreater(action[1,1],0.)
        self.assertEqual(c.phase,"extend")
        self.assertEqual(action[1,1],0.)
        self.assertNotIn("alignment_warnings",c.result)

    def test_stop_and_restart(self):
        for err,move in ((.007,False),(.014,False),(.016,True)):
            self.c.targets[1][1]=err
            self.assertEqual(bool(self.c(self.obs)[1,1]),move)

    def test_stall_reaches_hover_and_verification(self):
        c=self.c
        c.n=79
        for _ in range(10):
            self.assertEqual(c(self.obs)[1,1],0.)
        self.assertEqual(c.phase,"extend")
        self.assertAlmostEqual(c.result["alignment_warnings"][0]["lateral_error_m"],.026)
        self.assertAlmostEqual(c.targets[1][1],0.)
        self.assertEqual(c.targets[1][2],.6)
        for _ in range(20): c(self.obs)
        self.assertEqual(c.done,[1])
        self.assertEqual(c.robot,0)
        self.assertTrue(c.ready(self.obs,1))

    def test_second_grasp_and_rotated_base(self):
        c=self.controller(SecondGrasp,"g3_align")
        self.obs["base_pose_world"][1,3:]=[.70710678,0.,0.,.70710678]
        c.targets[1]=np.array([.37,.01,.6])
        a=np.zeros((2,9))
        for n in range(80,90):
            c.n=n
            c.align_lateral(self.obs,a,self.mid,"g3_extend")
        self.assertEqual(c.phase,"g3_extend")
        np.testing.assert_allclose(c.targets[1],[.4,.01,.6],atol=1e-8)

    def test_moving_base_and_large_offset_still_guarded(self):
        c=self.c
        c.n=79
        self.obs["base_twist_world"][1,0]=.03
        for _ in range(15): c(self.obs)
        self.assertEqual(c.phase,"align")
        c.targets[1][1]=.076
        np.testing.assert_array_equal(c(self.obs),0)
        self.assertEqual(c.phase,"failure")

    def test_collision_veto(self):
        c=self.c
        c.sweep_clear.return_value=False
        c.refresh=Mock()
        np.testing.assert_array_equal(c(self.obs),0)
        self.assertEqual(c.phase,"failure")
        self.assertIn("obstacle",c.result["reason"])
