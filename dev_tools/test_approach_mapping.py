import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from approach_mapping import shaded_fabric_mask, free_space_evidence, ClearingObstacleMemory

def observation(depth=2.):
    return dict(base_pose_world=np.array([[0,0,0,1,0,0,0]]*2,float),
                depth=np.full((5,21,21,1),depth,float),
                depth_valid=np.ones((5,21,21,1),bool))

class MappingTests(unittest.TestCase):
    def test_shaded_growth(self):
        rgb=np.full((21,21,3),100,np.uint8)
        rgb[10,3]=[5,0,200]
        rgb[10,4:12]=[1,0,8]
        rgb[10,12]=[0,0,0]
        z=np.ones((21,21))
        mask=shaded_fabric_mask(rgb,z,np.ones_like(z,bool))
        self.assertTrue(mask[10,11])
        self.assertFalse(mask[10,12])
        z[10,7:]=1.2
        mask=shaded_fabric_mask(rgb,z,np.ones_like(z,bool))
        self.assertFalse(mask[10,7])

    def test_depth_evidence(self):
        obs=observation()
        p=np.array([[0,0,1],[0,0,2],[0,0,3],[10,0,1]])
        np.testing.assert_array_equal(free_space_evidence(p,obs,np.eye(4),70),[True,False,False,False])
        obs["depth_valid"][3:5,10,10,0]=False
        self.assertFalse(free_space_evidence(p[:1],obs,np.eye(4),70)[0])

    def test_occlusion_and_patch_edges(self):
        obs=observation()
        obs["depth"][3:5,9,10,0]=.5
        self.assertFalse(free_space_evidence([[0,0,1]],obs,np.eye(4),70)[0])

    def test_persistent_clearing_requires_distinct_refreshes(self):
        m=ClearingObstacleMemory()
        p=np.array([[0.,0.,1.]])
        obs=observation()
        m.update(p,np.array([[3,10,10]]),obs["base_pose_world"],0)
        row=next(iter(m.rows.values())); row["persistent"]=True
        for step in (5,5,10):
            m.contradict(obs,np.eye(4),70,step,np.empty((0,3)))
        self.assertEqual(len(m.rows),1)
        m.contradict(obs,np.eye(4),70,15,np.empty((0,3)))
        self.assertEqual(len(m.rows),0)
        self.assertEqual(m.cleared,1)

    def test_current_occupancy_veto_and_occlusion_reset(self):
        m=ClearingObstacleMemory()
        p=np.array([[0.,0.,1.]])
        obs=observation()
        m.update(p,np.array([[3,10,10]]),obs["base_pose_world"],0)
        row=next(iter(m.rows.values())); row["persistent"]=True
        empty=np.empty((0,3))
        m.contradict(obs,np.eye(4),70,5,empty)
        m.contradict(obs,np.eye(4),70,10,p)
        self.assertEqual(row["clear_count"],0)
        m.contradict(obs,np.eye(4),70,15,empty)
        m.contradict(observation(.5),np.eye(4),70,20,empty)
        self.assertEqual(row["clear_count"],0)
        self.assertEqual(len(m.rows),1)

if __name__=="__main__":
    unittest.main()
