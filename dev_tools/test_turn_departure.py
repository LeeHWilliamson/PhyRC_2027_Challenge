"""Offline checks for the transport start gate. No private scene inputs."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"participant"))
from formation_turn import (FormationTurn, Grid, corners, held_fabric_returns,
                            reachable, start_hits)
from policy import calibration


def observation():
    poses=np.array([[0.,0.,0.,1.,0.,0.,0.],[2.,0.,0.,1.,0.,0.,0.]])
    return dict(base_pose_world=poses, gripper_close_command=np.ones((2,1),bool),
        fingertip_position_base=np.tile([.6,0.,1.],(2,2,1)),
        fingertip_origin_distance=np.full((2,1),.04),
        controller_target=np.zeros((2,9)), base_twist_world=np.zeros((2,6)),
        rgb=np.zeros((5,13,13,3),np.uint8), depth=np.ones((5,13,13,1)),
        depth_valid=np.ones((5,13,13,1),bool))


class HeldReturns(unittest.TestCase):
    def setUp(self):
        self.obs=observation()
        self.rgb=self.obs["rgb"][4]
        self.rgb[6,6]=[184,179,227]
        self.rgb[6,9:11]=[10,10,230]

    def removed(self,x=.6):
        return held_fabric_returns(self.obs,np.array([[x,0,1.]]),np.array([[4,6,6]]))[0]

    def test_only_near_closed_grasp(self):
        self.assertTrue(self.removed())
        self.assertFalse(self.removed(.74))
        self.obs["gripper_close_command"][0]=False
        self.assertFalse(self.removed())

    def test_color_and_depth_support(self):
        self.assertTrue(self.removed())
        self.obs["depth"][4,6,9,0]=1.05
        self.assertFalse(self.removed())
        self.obs["depth"][4,6,9,0]=1.
        self.obs["depth_valid"][4,6,9,0]=False
        self.assertFalse(self.removed())
        self.obs["depth_valid"][4,6,9,0]=True
        self.rgb[6,6]=[200,200,200]
        self.assertFalse(self.removed())

    def test_shadow_and_gold_require_matching_original_seeds(self):
        self.rgb[6,6]=[34,35,55]
        self.assertTrue(self.removed())
        self.rgb[6,6]=[210,205,170]
        self.assertFalse(self.removed())
        self.rgb[6,9:11]=[220,205,20]
        self.assertTrue(self.removed())
        self.rgb[6,9:11]=[210,205,170]
        self.assertFalse(self.removed())


class TurnStart(unittest.TestCase):
    def setUp(self):
        self.obs=observation()
        self.c=FormationTurn(dict(calibration(),turn_angle_deg=10,turn_search_radius_m=.5))
        mid=np.array([[.6,0,1.],[1.,0,1.]])
        self.c.measure=lambda obs:(mid,mid,[20,20])
        self.parts=[[("finger",corners([.55,-.04,.95],[.65,.04,1.05]))],[]]
        self.points=np.array([[.6,.085,1.]])
        def observe(grid,*args):
            grid.obstacle_points=self.points
            grid.obstacle_sources=np.tile([4,6,6],(len(self.points),1))
        for mock in (patch.object(Grid,"observe",observe),
                     patch("formation_turn.footprint",return_value=self.parts),
                     patch.object(self.c.mask,"prepare",return_value=None)):
            mock.start()
            self.addCleanup(mock.stop)

    def wait(self):
        for _ in range(21):
            self.assertFalse(self.c(self.obs).any())

    def test_padding_only_departure(self):
        self.wait()
        self.assertEqual(self.c.phase,"g5_translate")
        self.assertTrue(self.c.result["padding_only_start"])
        self.assertLess(self.c.waypoints[0][1],0)
        self.assertEqual(len(self.c.points),1)
        self.assertFalse(self.c.result["start_checks"][-1]["overlap"])

    def test_real_obstruction_stays_blocked(self):
        self.points[0,1]=.06
        self.wait()
        self.assertEqual(self.c.phase,"failure")
        self.assertEqual(self.c.last_collision["sources"],[[4,6,6]])
        self.assertEqual(self.c.last_collision["observation_steps"],[21])

    def test_transient_waits_for_expiry(self):
        self.points[0,1]=.06
        self.assertEqual(self.c.status(self.obs),"running")
        self.points=self.points[:0]
        self.wait()
        self.assertEqual(self.c.phase,"g6_rotate")
        self.assertEqual(self.c.memory.expired,1)

    def test_lost_grip_during_wait_stops_immediately(self):
        self.c(self.obs)
        self.obs["gripper_close_command"][0]=False
        self.assertFalse(self.c(self.obs).any())
        self.assertEqual(self.c.phase,"failure")

    def test_swept_first_edge_and_no_unchecked_exit(self):
        self.assertFalse(list(start_hits(self.points,self.parts,np.zeros(2),.03)))
        self.assertTrue(list(start_hits(self.points,self.parts,np.zeros(2),.03,[0,.05])))
        blocked=np.zeros((3,3),bool)
        dist,_=reachable(blocked,(1,1),.05,~blocked,lambda cell:False)
        self.assertEqual(set(dist),{(1,1)})


if __name__=="__main__":
    unittest.main()
