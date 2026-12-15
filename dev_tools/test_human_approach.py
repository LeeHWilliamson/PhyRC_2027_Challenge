"""Cheap synthetic routing checks plus optional real snapshot planning audit."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from occupancy_nav import Grid
from human_approach import observation_route, grasp_anchored_cloud, departure_clear
from formation_turn import corners

class ApproachTests(unittest.TestCase):
    def plan(self, distance, fallback=None, wall=False):
        center=np.zeros(2)
        g=Grid(center,res=.1,half=4.)
        b=np.zeros((g.n,g.n),bool)
        if wall: b[g.cell([1.,0.])[0],:]=True
        info={}
        _,path,_,count=observation_route(g,b,~b,center,np.array([distance,1.3]),
            np.array([0.,-1.]),1.1,1.3,2.5,fallback_radius=fallback,diagnostics=info)
        return path,count,info

    def test_near_route_wins_even_if_farther_goal_is_more_accurate(self):
        path,count,info=self.plan(2.6,4.)
        self.assertTrue(path)
        self.assertEqual((path,count),self.plan(2.6)[:2])
        self.assertFalse(info["approach_fallback_used"])

    def test_extended_route_is_bounded_and_respects_obstacles(self):
        self.assertIsNone(self.plan(3.95)[0])
        path,count,info=self.plan(3.95,4.)
        self.assertTrue(path and count)
        self.assertTrue(info["approach_fallback_used"])
        self.assertEqual(info["approach_primary_candidates"],0)
        self.assertIsNone(self.plan(3.95,4.,wall=True)[0])
        self.assertIsNone(self.plan(4.3,4.)[0])

    def test_front_route_avoids_keepout(self):
        center=np.array([-1.6,0.]); head=np.zeros(2); f=np.array([0.,-1.])
        g=Grid(center,res=.05,half=2.5)
        b=np.zeros((g.n,g.n),bool)
        blocked,path,_,n=observation_route(g,b,~b,center,head,f,.95,1.15,2.5)
        self.assertGreater(n,0)
        self.assertIsNotNone(path)
        self.assertLess(np.linalg.norm(g.world(path[-1])-head-1.15*f),.22)
        for a,b in zip(path[:-1],path[1:]):
            x=np.linspace(g.world(a),g.world(b),101)
            self.assertGreaterEqual(np.linalg.norm(x-head,axis=1).min(),.95)

    def test_inside_keepout_cannot_plan(self):
        center=np.zeros(2); g=Grid(center,res=.05,half=2.)
        b=np.zeros((g.n,g.n),bool)
        _,path,n,_=observation_route(g,b,~b,center,center,np.array([0.,-1.]),.95,1.15,2.5)
        self.assertIsNone(path)
        self.assertEqual(n,0)

    def test_hand_floor_moves_goal_back(self):
        g=Grid([0,0],res=.05,half=1.6)
        mask=np.zeros_like(g.seen)
        for floor in (.25,.46):
            _,path,_,_=observation_route(g,mask,~mask,np.zeros(2),np.array([0.,1.5]),
                np.array([0.,-1.]),.8,.425,2.5,hand_mid=np.array([0.,1.]),hand_floor=floor)
            distance=1-g.world(path[-1])[1]
            self.assertGreaterEqual(distance,floor+.025+g.res/np.sqrt(2))
            if floor==.25: self.assertLessEqual(abs(distance-.425),.025001)

    def test_padded_departure_checks_entire_segment(self):
        g=Grid([0,0],res=.05,half=1.6)
        start=np.zeros(2)
        mask=np.zeros_like(g.seen)
        mask[31:34,31:34]=True
        parts=[[("base",corners([-.22,-.22,0],[.22,.22,.24]))]]
        def route(point,keepout=.5):
            def clear(cell):
                return departure_clear(np.array([point]),parts,start,g.world(cell))
            return observation_route(g,mask,~mask,start,np.array([1.5,0]),
                np.array([-1.,0]),keepout,1.,2.5,escape=clear)[1]
        self.assertIsNone(route([.23,0,.1]))
        self.assertIsNone(route([.24,0,.1],1.5))
        path=route([.24,0,.1])
        self.assertTrue(path)
        self.assertLessEqual(g.world(path[1])[0],0)

class GraspCloudTests(unittest.TestCase):
    def test_connected_extent_and_distant_blue_rejected(self):
        m=np.array([[-.2,0,1.1],[.2,0,1.1]])
        cloth=np.array([[x,0,1.1] for x in np.linspace(-.4,.4,41)])
        other=np.array([[1.5,0,1.1],[1.52,0,1.1]])
        p,counts=grasp_anchored_cloud(np.vstack((cloth,other)),m)
        np.testing.assert_allclose(p,cloth)
        self.assertGreater(min(counts),8)

    def test_no_false_connection_across_voxel_diagonal(self):
        m=np.array([[0,0,1.1],[.4,0,1.1]])
        p=np.array([[0,0,1.1],[.4,0,1.1],[.11,.07,1.1],[.15,.11,1.14]])
        # Last two points are not anchored or linked by a <=45 mm edge.
        q,counts=grasp_anchored_cloud(p,m)
        self.assertEqual(len(q),2)
        self.assertEqual(counts,[1,1])

    def test_missing_second_grasp_evidence(self):
        m=np.array([[0,0,1.1],[.4,0,1.1]])
        p=np.array([[0,0,1.1],[.02,0,1.1],[np.nan,0,1.1]])
        q,counts=grasp_anchored_cloud(p,m)
        self.assertEqual(len(q),2)
        self.assertEqual(counts,[2,0])

if __name__=="__main__":
    unittest.main()
