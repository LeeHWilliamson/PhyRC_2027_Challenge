from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"participant"))
from geometry import base_to_world, world_to_base, inside_box, optical_point, rot, yaw_from_pose
from occupancy_nav import supported_voxels
from insertion_alignment import frame


class Geometry(unittest.TestCase):
    def test_voxel_neighborhood(self):
        rng = np.random.default_rng(4)
        for n in (0,1,2,5,500):
            vox = rng.integers(-10,11,(n,3))
            if n>4:
                vox[:3] = [-10,10,10]
            expected = [np.all(abs(vox-v)<=1, axis=1).sum()>=3 for v in vox]
            np.testing.assert_array_equal(supported_voxels(vox), expected)

    def test_box_boundaries_and_order(self):
        p = np.random.default_rng(9).normal(size=(1000,3))
        lo, hi = np.array([-1.,-2.,0.]), np.array([2.,0.,1.])
        p[:2] = lo, hi
        np.testing.assert_array_equal(inside_box(p,lo,hi),np.all((p>=lo)&(p<=hi),1))

    def test_pose_and_optical_conventions(self):
        pose = np.array([2.,-3.,.2,1.,0.,0.,1.])
        x = np.array([.5,.3,.2])
        y = base_to_world(x,pose)
        np.testing.assert_allclose(y,[1.7,-2.5,.4])
        np.testing.assert_allclose(world_to_base(y,pose),x)
        np.testing.assert_allclose(rot(yaw_from_pose(pose))@x[:2],y[:2]-pose[:2])
        np.testing.assert_allclose(optical_point(127.5,127.5,2),[0,0,2])
        self.assertGreater(optical_point(255,255,2)[0],0)

    def test_hand_frame_depth_points_toward_head(self):
        hands = np.array([[.2,.4,1.],[.2,.8,1.02]])
        head = np.array([-.4,.6,1.])
        for pair in (hands,hands[::-1]):
            o,R = frame(pair,head)
            self.assertGreater((R@(head-o))[1],0)
            np.testing.assert_allclose((pair-o)@R.T@R+o,pair)

    def test_contact_direction_and_bounds(self):
        from contact_advance import advance_plan
        pair = [{"center_world_m":[x,.3,1.]} for x in [-.2,.2]]
        for hands in (pair,pair[::-1]):
            report = dict(status="provisional",hands=hands,head_proxy_world_m=[0,.9,1.1])
            direction, distance = advance_plan(report,np.array([0.,.08]))
            np.testing.assert_allclose(direction,[0,1])
            self.assertAlmostEqual(distance,.30)
            for center in ([0,.5],[.2,.08],[0,-.3]):
                with self.assertRaises(ValueError):
                    advance_plan(report,np.array(center))
