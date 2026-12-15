"""Public-observation regressions for turn planning, projected stops and recovery."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from policy import calibration, Sequence
from formation_turn import (FormationTurn, Grid, blocked_centers, column_hits,
                            corners, start_hits)


def mast(x,y):
    return ("column",corners([x-.18,y-.18,.24],[x+.18,y+.18,1.65]))


class TurnTests(unittest.TestCase):
    def setUp(self):
        self.c=c=FormationTurn(dict(calibration(),turn_angle_deg=10,turn_search_radius_m=.8))
        self.obs=dict(base_pose_world=np.array([[0.,0,0,1,0,0,0],[2.,0,0,1,0,0,0]]),
            gripper_close_command=np.ones((2,1),bool),base_twist_world=np.zeros((2,6)),
            fingertip_position_base=np.array([[[.8,0.,1.]]*2,[[-.8,0.,1.]]*2]),
            fingertip_origin_distance=np.full((2,1),.04),controller_target=np.zeros((2,9)),
            rgb=np.zeros((5,16,16,3),np.uint8))
        self.parts=[[mast(0.,0.)],[mast(2.,0.)]]
        self.points=np.empty((0,3))
        self.m=np.array([[.8,0.,1.],[1.2,0.,1.]])
        c.measure=lambda obs:(self.m,obs["fingertip_position_base"][:,0],[20,20])
        c.human_hint=lambda obs:np.array([1.,.4])
        def observe(grid,*args):
            grid.seen[:]=True
            grid.obstacle_points=self.points
            grid.obstacle_sources=np.tile([3,6,6],(len(self.points),1))
        for mock in (patch.object(Grid,"observe",observe),
                     patch("formation_turn.footprint",side_effect=lambda *a:self.parts),
                     patch.object(c.mask,"prepare",return_value=None)):
            mock.start()
            self.addCleanup(mock.stop)

    def test_seed49_corner_and_real_hit(self):
        c=self.c
        c.turn_active=True
        # Observed relative XY rounded from seed 49. Synthetic 5 mm
        # projected displacement into the former box corner.
        self.parts[1]=[mast(-.498157,-.297811)]
        self.obs["base_pose_world"][1,:2]=[-.498157,-.297811]
        c.points=np.array([[-.303008,-.105850,1.10813]])
        c.sources=np.array([[3,102,51]])
        c.source_steps=np.array([395])
        c.memory_rows=[dict(first=20,last=395,count=38,persistent=True,rgb=[241,239,240])]
        a=np.zeros((2,9)); a[1,:2]=.005/(.616*.15)
        self.assertTrue(c.record_collision(self.obs,a))
        self.assertIn("last_column_corner_clear",c.result)
        self.assertFalse(list(start_hits(c.points,self.parts,np.zeros(2),.012)))
        c.points[0,:2]=[-.498157+.191,-.297811]
        self.assertFalse(c.record_collision(self.obs,a))
        self.assertEqual(c.last_collision["component"],"column")
        self.assertEqual(c.last_collision["fraction"],0.)
        self.assertTrue(c.last_collision["point_evidence"][0]["persistent"])

    def test_padded_disk_covered_and_segment_checked(self):
        g=Grid([0,0],res=.01,half=.3)
        mask=blocked_centers(g,np.array([[0.,0.,1.]]),self.parts,np.zeros(2),0.,.012,True)
        xy=g.origin+np.moveaxis(np.indices(mask.shape),0,-1)*g.res
        self.assertTrue(mask[np.linalg.norm(xy,axis=2)<=.192].all())
        self.assertFalse(mask[g.cell([.19,.19])])
        self.assertTrue(column_hits(np.array([[.05,.19,1.]]),[0,0],.192,[.1,0])[0])
        self.assertFalse(column_hits(np.array([[.05,.193,1.]]),[0,0],.192,[.1,0])[0])

    def test_single_hand_changes_plan_without_fake_depth(self):
        c=self.c
        c.status(self.obs)
        old=c.turn_center.copy()
        c.reset()
        hand=dict(status="provisional",center_world_m=[0.,.40,1.1],cameras=[3],frames=6,spread_m=.03)
        c.turn_memory=Mock()
        c.turn_memory.consensus.return_value=dict(status="provisional",
            early_hands=dict(status="uncertain",hands=[hand]))
        c.status(self.obs)
        self.assertEqual(c.result["turn_human_estimates"][0]["kind"],"hand")
        self.assertGreater(np.linalg.norm(c.turn_center-old),.1)
        self.assertEqual(len(c.points),0)
        hand["status"]="uncertain"
        self.assertEqual(len(c.planning_points()),0)

    def begin_block(self):
        c=self.c
        self.assertEqual(c.status(self.obs),"running")
        self.assertEqual(c.phase,"g5_translate")
        self.points=np.array([[0.,.193,1.1]])
        c.last_map=-100
        np.testing.assert_array_equal(c(self.obs),0)

    def test_hold_replan_and_safe_exit(self):
        c=self.c
        self.begin_block()
        self.assertEqual(c.phase,"turn_replan")
        old=c.turn_center.copy()
        for _ in range(10):
            np.testing.assert_array_equal(c(self.obs),0)
        self.assertEqual(c.phase,"g5_translate",c.result)
        self.assertEqual(c.replans,1)
        self.assertEqual(c.result["replans"][0]["refreshed"]["robot"],0)
        self.assertGreater(np.linalg.norm(c.turn_center-old),.05)
        self.assertLess(c.waypoints[0][1],0.)
        self.assertEqual(len(c.points),1)
        self.assertLess(c(self.obs)[0,1],0.)

    def test_stop_on_contact_or_exhausted_budget(self):
        c=self.c
        c.replans=2
        self.begin_block()
        self.assertEqual(c.phase,"failure")
        c.reset()
        self.points=np.empty((0,3))
        c.status(self.obs)
        self.points=np.array([[0.,.18,1.1]])
        c.last_map=-100
        np.testing.assert_array_equal(c(self.obs),0)
        self.assertEqual(c.phase,"failure")
        self.assertEqual(c.replans,0)

    def test_no_grip_no_recovery(self):
        self.begin_block()
        self.obs["gripper_close_command"][1]=False
        np.testing.assert_array_equal(self.c(self.obs),0)
        self.assertEqual(self.c.result["reason"],"Grip intent lost")

    def test_partner_overlap_is_a_hard_stop(self):
        c=self.c
        c.status(self.obs)
        c.record_collision=Mock(return_value=False)
        c.last_collision=dict(component="arm",partner_component="wrist",fraction=.5)
        np.testing.assert_array_equal(c(self.obs),0)
        self.assertEqual(c.phase,"failure")
        self.assertEqual(c.replans,0)

    def test_no_plan_while_moving(self):
        self.begin_block()
        self.obs["base_twist_world"][1,0]=.03
        for _ in range(60):
            np.testing.assert_array_equal(self.c(self.obs),0)
        self.assertEqual(self.c.phase,"failure")
        self.assertIn("settle",self.c.result["reason"])

    def test_partial_rotation_keeps_signed_target(self):
        c=self.c
        c.status(self.obs)
        c.theta=-.05; c.target_theta=-c.angle
        c.plan_turn(self.obs,self.m,True)
        self.assertEqual(c.target_theta,-c.angle)
        self.assertEqual(c.theta,-.05)

    def test_sequence_supplies_episode_memory(self):
        seq=Sequence([("turn",lambda params:self.c,500)])
        with patch.object(seq.human_memory,"sample"):
            seq(self.obs)
        self.assertIs(self.c.turn_memory,seq.human_memory)
