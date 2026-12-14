"""Run from repo root: python3 dev_tools/test_formation_turn.py."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from occupancy_nav import Grid
from formation_turn import corners, rotated_boxes, blocked_centers, reachable, simplify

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

if __name__=="__main__":
    unittest.main()
