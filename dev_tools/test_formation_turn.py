"""Run from repo root: python3 dev_tools/test_formation_turn.py."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from occupancy_nav import Grid
from formation_turn import corners, rotated_boxes, blocked_centers, reachable, simplify, transport_fabric_mask, ObstacleMemory

class FormationGeometryTests(unittest.TestCase):
    def setUp(self):
        self.grid=Grid([0.,0.],res=.05,half=2.)
        self.center=np.zeros(2)
        self.parts=[[("arm",corners([.4,-.1,.8],[.8,.1,1.]))],[]]

    def test_height_aware(self):
        # Table below arm does not block; the same point at arm height does.
        for z,expected in ((.55,False),(.9,True)):
            p=np.array([[.6,0.,z]])
            mask=blocked_centers(self.grid,p,self.parts,self.center,0.,0.)
            self.assertEqual(bool(mask[self.grid.cell(self.center)]),expected)

    def test_rotation(self):
        p=np.array([[0.,.6,.9]])
        for theta,expected in ((0.,False),(np.pi/2,True),(-np.pi/2,False)):
            mask=blocked_centers(self.grid,p,self.parts,self.center,theta,0.)
            self.assertEqual(bool(mask[self.grid.cell(self.center)]),expected)

    def test_raster_matches_direct_point_box_checks(self):
        rng=np.random.default_rng(12)
        p=rng.uniform([-1.3,-1.3,.4],[1.3,1.3,1.2],size=(40,3))
        theta=.63; margin=.035
        mask=blocked_centers(self.grid,p,self.parts,self.center,theta,margin)
        for cell in np.ndindex(mask.shape):
            xy=self.grid.world(cell)
            hit=False
            for _,_,lo,hi in rotated_boxes(self.parts,self.center,theta):
                a=lo+np.r_[xy,0.]-[margin,margin,.025]
                b=hi+np.r_[xy,0.]+[margin,margin,.025]
                hit |= bool(np.any(np.all((p>=a)&(p<=b),axis=1)))
            self.assertEqual(bool(mask[cell]),hit)

    def test_no_diagonal_corner_cutting(self):
        blocked=np.zeros((3,3),bool)
        blocked[0,1]=blocked[1,0]=True
        dist,_=reachable(blocked,(0,0),.05,np.ones_like(blocked))
        self.assertEqual(set(dist),{(0,0)})
        blocked[0,0]=True
        self.assertEqual(reachable(blocked,(0,0),.05,np.ones_like(blocked)),({},{}))

    def test_simplification_preserves_turn(self):
        path=[(0,0),(1,0),(2,0),(3,1),(4,2),(4,3)]
        self.assertEqual(simplify(path),[(0,0),(2,0),(4,2),(4,3)])

class FabricBoundaryTests(unittest.TestCase):
    def test_bounded_expansion(self):
        rgb=np.full((9,9,3),150,np.uint8); rgb[4,4]=[0,0,200]
        d=np.ones((9,9)); valid=np.ones_like(d,bool)
        m=transport_fabric_mask(rgb,d,valid)
        self.assertTrue(m[4,6])
        self.assertFalse(m[4,7])
        self.assertFalse(m[6,6])

    def test_depth_discontinuity_and_invalid(self):
        rgb=np.full((9,9,3),150,np.uint8); rgb[4,4]=[200,190,20]
        d=np.ones((9,9)); valid=np.ones_like(d,bool)
        d[4,5]=1.08; d[5,4]=.92; d[3,4]=np.nan; valid[4,3]=False
        m=transport_fabric_mask(rgb,d,valid)
        self.assertFalse(m[4,5]); self.assertFalse(m[5,4])
        self.assertFalse(m[3,4]); self.assertFalse(m[4,3])
        self.assertTrue(m[3,3])

    def test_no_chained_depth_drift(self):
        rgb=np.full((5,7,3),150,np.uint8); rgb[2,2]=[0,0,200]
        d=np.ones((5,7)); d[2,3]=1.02; d[2,4]=1.04
        m=transport_fabric_mask(rgb,d,np.ones_like(d,bool))
        self.assertTrue(m[2,3]); self.assertFalse(m[2,4])

    def test_no_image_wraparound(self):
        rgb=np.full((5,7,3),150,np.uint8); rgb[0,0]=[0,0,200]
        d=np.ones((5,7))
        m=transport_fabric_mask(rgb,d,np.ones_like(d,bool))
        self.assertTrue(m[0,2]); self.assertFalse(m[0,-1])
        self.assertFalse(m[-1,0])

class ObstacleMemoryTests(unittest.TestCase):
    def setUp(self):
        self.memory=ObstacleMemory()
        self.p=np.array([[.51,.51,.91]])
        self.s=np.array([[3,12,15]])
        self.poses=np.array([[0.,0.,0.,1.,0.,0.,0.],[1.,0.,0.,1.,0.,0.,0.]])

    def update(self,step,x=0.,visible=True):
        self.poses[0,0]=x
        self.memory.update(self.p if visible else self.p[:0],
                           self.s if visible else self.s[:0],self.poses,step)

    def test_single_return_expires(self):
        self.update(525)
        self.update(545,visible=False)
        self.assertEqual(len(self.memory.rows),1)
        self.update(550,visible=False)
        self.assertEqual(len(self.memory.rows),0)

    def test_stationary_camera_cannot_promote(self):
        for t in range(0,31,5): self.update(t)
        self.assertFalse(self.memory.arrays()[3].any())

    def test_stationary_world_return_promoted_with_camera_motion(self):
        for t in range(0,21,5): self.update(t,x=t*.005)
        self.assertTrue(self.memory.arrays()[3].all())
        self.update(100,visible=False)
        self.assertEqual(len(self.memory.rows),1)

    def test_same_frame_cannot_count_twice(self):
        for _ in range(6): self.update(0)
        self.assertEqual(self.memory.arrays()[4][0]["count"],1)

    def test_moving_world_return_expires(self):
        for t in range(0,31,5):
            self.p[0,0]=.51+t*.005
            self.update(t,x=t*.005)
        self.assertFalse(self.memory.arrays()[3].any())
        self.update(55,visible=False)
        self.assertEqual(len(self.memory.rows),0)

if __name__=="__main__":
    unittest.main()
