"""Cheap synthetic routing checks plus optional real snapshot planning audit."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from occupancy_nav import Grid
from human_approach import observation_route, grasp_anchored_cloud

class ApproachTests(unittest.TestCase):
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
