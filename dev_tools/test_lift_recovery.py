"""Exercise G4 with synthetic cloth observations and ideal lift tracking."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from policy import BilateralLift, calibration


class Recovery(unittest.TestCase):
    def setUp(self):
        b=self.b=BilateralLift(calibration())
        b.pose0=np.array([[-1.,0,0,1,0,0,0],[1.,0,0,1,0,0,0]])
        b.ctl0=np.zeros((2,9))
        b.m0=np.array([[-.2,0,.70],[.2,0,.69]])
        b.local0=b.m0.copy()
        b.table_z=.57
        b.span0=.4
        b.axis=np.array([1.,0])
        b.level_z=1.12
        b.goals=b.m0.copy()
        b.goals[:,2]=b.level_z
        b.expansion_progress=.02
        b.goals[:,0]+=[-.01,.01]
        b.result["initial_evidence"]=dict(gap_m=[.04,.04])
        b.change("g4_expand")
        self.obs=dict(controller_target=b.ctl0.copy(),base_pose_world=b.pose0,
            base_twist_world=np.zeros((2,6)),gripper_close_command=np.ones(2,bool),
            fingertip_origin_distance=np.full(2,.04))
        self.clearance=.03675
        self.sweeps=[]
        b.sweep=lambda obs,a:self.sweeps.append(a.copy()) is None
        b.measure=self.measure

    def measure(self,obs):
        m=self.b.goals.copy()
        points=np.repeat(m,60,axis=0)
        points[:4,2]=self.b.table_z+self.clearance
        return m,m,points

    def tick(self,n=1):
        for _ in range(n):
            self.obs["controller_target"][:,0]=self.b.goals[:,2]-self.b.m0[:,2]
            a=self.b(self.obs)
        return a

    def test_pause_and_resume(self):
        b=self.b
        xy=b.goals[:,:2].copy()
        self.tick(19)
        self.assertEqual(b.phase,"g4_expand")
        self.tick()
        self.assertEqual(b.phase,"g4_recover")
        self.assertAlmostEqual(b.level_z,1.16)
        self.clearance=.075
        for _ in range(60):
            a=self.tick()
            self.assertFalse(a[:,:2].any())
            np.testing.assert_allclose(b.goals[:,:2],xy)
            if b.phase!="g4_recover": break
        self.assertEqual(b.phase,"g4_expand")
        self.assertEqual(b.expansion_progress,.02)
        self.assertTrue(any(np.all(a[:,3]>0) for a in self.sweeps))
        self.tick()
        self.assertGreater(b.expansion_progress,.02)
        self.tick(110)
        self.assertEqual(b.phase,"success")

    def test_repeat_clip_and_stop(self):
        b=self.b
        b.max_lift=.48
        self.tick(140)
        self.assertEqual(b.phase,"failure")
        self.assertIn("bounded lift limit",b.result["reason"])
        np.testing.assert_allclose([x["rise_m"] for x in b.result["clearance_recoveries"]],[.04,.01])
        self.assertAlmostEqual(max(b.goals[:,2]-b.m0[:,2]),.48)

    def test_hold_restarts(self):
        b=self.b
        b.change("g4_hold")
        self.tick(20)
        self.clearance=.06
        for _ in range(60):
            self.tick()
            if b.phase=="g4_hold": break
        self.tick(59)
        self.assertEqual(b.phase,"g4_hold")
        self.tick()
        self.assertEqual(b.phase,"success")

    def test_transient(self):
        self.tick(19)
        self.clearance=.05
        self.tick()
        self.assertNotIn("clearance_recoveries",self.b.result)

    def test_obstruction(self):
        self.tick(20)
        self.b.sweep=lambda obs,a:False
        self.b.refresh=lambda obs:None
        self.assertFalse(self.tick().any())
        self.assertIn("obstruction",self.b.result["reason"])

    def test_missing_depth(self):
        self.b.measure=lambda obs:(self.b.goals,self.b.goals,np.empty((0,3)))
        self.tick(20)
        self.assertEqual(self.b.phase,"failure")
        self.assertNotIn("clearance_recoveries",self.b.result)

    def test_grip_loss(self):
        self.tick(20)
        self.obs["gripper_close_command"][0]=False
        self.assertFalse(self.tick().any())
        self.assertEqual(self.b.phase,"failure")


if __name__=="__main__":
    unittest.main()
