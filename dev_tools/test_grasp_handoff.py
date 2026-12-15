"""Offline G3 handoff and per-gripper lift verification."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"participant"))
from policy import calibration, SecondGrasp, BilateralLift


class Handoff(unittest.TestCase):
    def setUp(self):
        c=self.c=SecondGrasp(calibration())
        c.robot,c.holder=0,1
        c.phase="success"
        c.aligning=False
        c.original_start=np.zeros((2,7))
        c.original_start[:,3]=1
        c.holder_reference=np.zeros(6)
        self.obs=dict(base_pose_world=c.original_start.copy(),
                      gripper_close_command=np.ones((2,1),bool),
                      controller_target=np.zeros((2,6)))
        self.counts=[100,100]
        c.visual=lambda obs: dict(elevated_near_pixels=self.counts[0],table_height_pixels=500)
        c.holder_visual=lambda obs: dict(elevated_near_pixels=self.counts[1],closed=True)

    def test_weak_evidence_warns_once(self):
        self.counts=[7,0]
        for _ in range(2):
            self.assertEqual(self.c.status(self.obs),"success")
        self.assertEqual(len(self.c.result["grasp_warnings"]),2)

    def test_intent_required(self):
        self.obs["gripper_close_command"][0]=False
        self.assertEqual(self.c.status(self.obs),"failure")

    def test_drift_needs_strong_evidence(self):
        self.obs["base_pose_world"][1,0]=.036
        self.assertEqual(self.c.status(self.obs),"success")
        self.counts[0]=31
        self.assertEqual(self.c.status(self.obs),"failure")

    def test_hard_limit(self):
        self.obs["base_pose_world"][1,0]=.051
        self.assertEqual(self.c.status(self.obs),"failure")

    def test_target_change_stops(self):
        self.obs["controller_target"][1,0]=.021
        self.assertEqual(self.c.status(self.obs),"failure")


class Follow(unittest.TestCase):
    def test_fabric_on_table_and_moving_patch(self):
        b=BilateralLift(calibration())
        b.phase="g4_lift"
        b.table_z=.6
        b.m0=np.array([[0.,0.,.69],[.4,0.,.69]])
        obs=dict(fingertip_origin_distance=np.zeros(2))
        def frame(rise,missing):
            m=b.m0.copy()
            m[:,2]+=rise
            fabric=m.copy()
            fabric[missing,2]=b.table_z
            e=b.evidence(obs,m,np.repeat(fabric,50,axis=0))
            return b.check_follow(m,e)
        for _ in range(25):
            self.assertTrue(frame(.04,0))
        for _ in range(19):
            self.assertTrue(frame(.08,0))
        for _ in range(19):
            self.assertTrue(frame(.105,1))
        self.assertFalse(frame(.106,1))
        self.assertEqual(b.result["retention_loss"]["robots"],[1])


if __name__=="__main__":
    unittest.main()
