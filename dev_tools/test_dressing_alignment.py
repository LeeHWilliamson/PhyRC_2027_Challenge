import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from dressing_alignment import alignment_target
from rotate_garment import rot

class AlignmentTests(unittest.TestCase):
    def test_offset_and_normal(self):
        hands=np.array([[-.2,0,1.1],[.2,0,1.1]])
        center=np.array([0.,-.7,1.])
        rim=dict(axis_xy=[-1.,0.],center_world_m=[.05,-.74,1.02])
        theta,target,desired,normal=alignment_target(rim,hands,[0,.5,1.1],center)
        self.assertAlmostEqual(theta,0.)
        np.testing.assert_allclose(normal,[0,-1])
        np.testing.assert_allclose(desired,[0,-.22,1.1])
        np.testing.assert_allclose(target,[-.05,-.18,1.08])
    def test_signed_rotation(self):
        a=np.deg2rad(15.)
        rim=dict(axis_xy=[np.cos(a),np.sin(a)],center_world_m=[.1,-.7,1.])
        center=np.array([0.,-.7,1.])
        theta,target,desired,_=alignment_target(rim,[[-.2,0,1.],[.2,0,1.]],[0,.5,1.],center)
        self.assertAlmostEqual(theta,-a)
        np.testing.assert_allclose(target[:2]+rot(theta)@np.array([.1,0]),desired[:2])

if __name__=="__main__":
    unittest.main()
