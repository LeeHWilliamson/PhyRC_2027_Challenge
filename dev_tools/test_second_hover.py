"""Synthetic public observation tests for the second grasp hover decision."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from policy import calibration
from tabletop_second_grasp import SecondGrasp


class SecondHover(unittest.TestCase):
    def setUp(self):
        c=self.c=SecondGrasp(calibration())
        c.robot=0
        c.holder=1
        c.holder_floor=.6
        c.surface=[.6,.6]
        c.phase="g3_hover"
        c.targets=[np.array([.8,0,.6]),np.array([.4,0,.7])]
        c.result=dict(hem=dict(robot=1),surface_m=c.surface)
        c.holder_evidence=dict(closed=True,elevated_near_pixels=40)
        self.mid=np.array([.8,0,.8])
        self.obs=dict(base_pose_world=np.tile([0.,0,0,1,0,0,0],(2,1)),
                      controller_target=np.zeros((2,9)),grasp_pose_base=np.zeros((2,7)))
        self.obs["controller_target"][0,1]=.34
        c.measure=Mock(return_value=(np.array([[.8,0,.7],[.8,0,.9]]),self.mid,1.))
        c.geometry=Mock(return_value=.69)
        c.lower_finger_bounds=Mock(return_value=dict(lo_base_m=[.79,-.01,.69],hi_base_m=[.81,.01,.71]))
        c.estimate_table=Mock(return_value=(.59,{}))
        self.blue=np.tile([.8,0,.605],(20,1))
        self.band=np.tile([.76,0,.605],(20,1))
        c.cloth_world=lambda obs,blue_only=True:self.blue if blue_only else self.band
        c.choose_target=Mock(return_value=(np.array([.77345,.00924,.63]),
            dict(hem=dict(robot=0),target_support_points=41)))

    def test_camera_switch_preserves_reach_and_uses_local_height(self):
        c=self.c
        c.finish_hover(self.obs,self.mid)
        self.assertEqual(c.phase,"retract")
        self.assertEqual(c.insert_goal,.34)
        self.assertEqual(c.surface[0],.605)
        self.assertEqual(c.result["hem"]["robot"],1)
        np.testing.assert_allclose(c.targets[0],[.8,0,.6])
        check=c.result["hover_checks"][0]
        self.assertEqual(check["camera"],0)
        self.assertAlmostEqual(check["shift_m"],.02811,places=5)
        self.assertEqual(check["decision"],"acquire")

    def test_no_new_fit_with_local_fabric(self):
        self.c.choose_target.side_effect=ValueError("occluded")
        self.c.finish_hover(self.obs,self.mid)
        self.assertEqual(self.c.phase,"retract")

    def test_unsupported_recovery_is_bounded(self):
        self.blue[:,2]=.8  # lifted fold
        self.c.choose_target.return_value[0][0]=.70
        self.c.finish_hover(self.obs,self.mid)
        self.assertEqual(self.c.phase,"g3_raise")
        self.c.phase="g3_hover"
        self.c.finish_hover(self.obs,self.mid)
        self.assertEqual(self.c.phase,"failure")
        self.assertEqual(self.c.realignments,1)
        self.c.reset()
        self.assertEqual(self.c.realignments,0)

    def test_no_local_support_or_new_fit(self):
        self.blue[:,0]=.55
        self.c.choose_target.side_effect=ValueError("missing")
        self.c.finish_hover(self.obs,self.mid)
        self.assertEqual(self.c.phase,"failure")
        self.assertIn("supported fabric",self.c.result["reason"])

    def test_sparse_corridor(self):
        self.band=self.band[:14]
        self.c.finish_hover(self.obs,self.mid)
        self.assertEqual(self.c.phase,"failure")
        self.assertIn("corridor",self.c.result["reason"])

    def test_unreachable_edge(self):
        self.band[:,0]=.4
        self.c.finish_hover(self.obs,self.mid)
        self.assertEqual(self.c.phase,"failure")
        self.assertIn("retraction",self.c.result["reason"])

    def test_first_holder_occluded_at_handoff(self):
        c=self.c
        c.holder_stationary=Mock(return_value=True)
        c.holder_visual=Mock(return_value=dict(closed=True,elevated_near_pixels=0))
        c.original_start=self.obs["base_pose_world"].copy()
        c.original_start[1,0]=2.
        self.obs.update(base_pose_world=c.original_start,gripper_close_command=[[False],[True]])
        c.model.prepare=Mock()
        c.pending=Mock(return_value=np.zeros(2))
        c.ready=Mock(return_value=True)
        c.stable.update=Mock(return_value=True)
        for _ in range(19):
            self.assertFalse(c(self.obs).any())
            self.assertEqual(c.phase,"g3_hover")
        c(self.obs)
        self.assertEqual(c.phase,"failure")
        c.choose_target.assert_not_called()
