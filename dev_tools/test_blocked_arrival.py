"""Approach-only stationary handoff on a blocked final translation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from policy import calibration
from human_approach import HumanApproach


class ArrivalTests(unittest.TestCase):
    def setUp(self):
        self.c=c=HumanApproach(calibration())
        c.phase="g5_translate"
        c.pose0=np.array([[-1.,0,0,1,0,0,0],[1.,0,0,1,0,0,0]])
        c.m0=np.array([[-.25,0,1.],[.25,0,1.]])
        c.span=.5
        c.yaw0=np.zeros(2)
        c.center=c.leg_start=np.zeros(2)
        c.turn_center=np.array([.05,0.])
        c.waypoints=[c.turn_center]
        c.ctl0=np.zeros((2,9))
        c.local0=c.m0.copy()
        c.gap0=np.full(2,.04)
        self.obs=dict(base_pose_world=c.pose0,controller_target=c.ctl0,
            fingertip_origin_distance=c.gap0,base_twist_world=np.zeros((2,6)),
            gripper_close_command=np.ones(2,bool))
        self.m=c.m0.copy()
        self.counts=[20,20]
        c.measure=lambda obs:(self.m,c.local0,self.counts)
        c.hands.report=Mock(return_value=dict(status="provisional"))
        c.refresh=Mock()
        c.head=np.array([0.,1.3])
        c.keepout=1.1
        c.estimate=Mock(return_value=None)
        c.last_collision=dict(fraction=1.,point_count=95)
        c.record_collision=Mock(side_effect=lambda obs,a:not a.any())

    def test_inclusive_boundary_and_neutral_hold(self):
        c=self.c
        self.assertFalse(c(self.obs).any())
        self.assertEqual(c.phase,"blocked_arrival_hold")
        for _ in range(59):
            self.assertFalse(c(self.obs).any())
        self.assertEqual(c.phase,"blocked_arrival_hold")
        self.assertFalse(c(self.obs).any())
        self.assertEqual(c.status(self.obs),"success")
        self.assertEqual(c.result["blocked_arrival"]["settled_error_m"],.05)

    def test_rejections(self):
        for case in ("outside","partner","current","intermediate","hands","grasp"):
            with self.subTest(case=case):
                self.setUp()
                c=self.c
                if case=="outside": c.turn_center[0]=.05001
                if case=="partner": c.last_collision["partner_component"]="arm"
                if case=="current": c.last_collision["fraction"]=0.
                if case=="intermediate": c.waypoints.append(c.turn_center)
                if case=="hands": c.hands.report.return_value["status"]="uncertain"
                if case=="grasp": self.counts[1]=7
                self.assertFalse(c(self.obs).any())
                self.assertEqual(c.phase,"failure")

    def test_hold_rechecks(self):
        for case in ("drift","obstruction","hands","grip","keepout","orientation"):
            with self.subTest(case=case):
                self.setUp()
                c=self.c
                c(self.obs)
                if case=="drift": self.m[:,0]-=.001
                if case=="obstruction": c.record_collision=Mock(return_value=False)
                if case=="hands": c.hands.report.return_value["status"]="uncertain"
                if case=="grip": self.obs["gripper_close_command"][1]=False
                if case=="keepout": c.keepout=1.4
                if case=="orientation":
                    c.forward=np.array([0.,-1.])
                    c.estimate.return_value=(c.head,-c.forward)
                for _ in range(60):
                    self.assertFalse(c(self.obs).any())
                    if c.phase=="failure": break
                self.assertEqual(c.phase,"failure")


if __name__=="__main__":
    unittest.main()
