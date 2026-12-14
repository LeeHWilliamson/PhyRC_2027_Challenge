import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from hand_localization import fuse_proposals, propose_hands

def proposal(sign,xyz):
    return dict(side=sign,center_world_m=list(xyz),points=15,arm_support=20,cameras=[3])

class HandTests(unittest.TestCase):
    def test_repeated_bilateral(self):
        frames=[(str(i),[proposal(-1,[-.18,.5+i*.001,1.]),proposal(1,[.18,.5,1.])]) for i in range(4)]
        r=fuse_proposals(frames)
        self.assertEqual(r["status"],"provisional")
        self.assertAlmostEqual(r["hand_span_xy_m"],.36,places=4)

    def test_missing_and_ambiguous(self):
        frames=[(str(i),[proposal(-1,[-.18,.5,1.])]) for i in range(4)]
        self.assertEqual(fuse_proposals(frames)["status"],"uncertain")
        for _,ps in frames: ps.extend([proposal(1,[.18,.5,1.]),proposal(1,[.18,.8,1.])])
        self.assertEqual(fuse_proposals(frames)["status"],"uncertain")

    def test_duplicate_frame_not_extra_support(self):
        p=proposal(-1,[-.18,.5,1.])
        r=fuse_proposals([("same",[p,p,p])])
        self.assertEqual(r["hands"][0]["frames"],1)
        self.assertEqual(r["hands"][0]["status"],"uncertain")

    def test_face_not_hand(self):
        r=dict(points=np.array([[0.,0.,1.]]*10),sources=np.array([[3,0,0]]*10),
            colors=np.array([[200,180,170]]*10))
        self.assertEqual(propose_hands(r,[0,0,1],[0,1]),[])



class OnlineTests(unittest.TestCase):
    def scene(self):
        # Two skin patches with non-skin arm support along +X.
        points, colors = [], []
        for side in (-.18, .18):
            for x, n, color in [(.5, 10, [180,140,120]), (.4, 12, [30,30,30])]:
                points.extend([[x,side,1+i*.001] for i in range(n)])
                colors.extend([color]*n)
        return dict(geometry_hold=False, points=np.array(points), colors=np.array(colors),
                    sources=np.tile([3,0,0],(len(points),1)),
                    candidates=[dict(orientation=dict(status="provisional",
                        head_proxy_world_m=[0,0,1],forward_xy=[1,0]))])

    def test_cached_head_and_unique_ticks(self):
        from hand_localization import OnlineHands
        tracker = OnlineHands()
        r = self.scene()
        tracker.observe(0,r)
        r["candidates"] = []
        tracker.observe(0,r)
        tracker.observe(40,r)
        tracker.observe(80,dict(r,geometry_hold=True))
        self.assertEqual(tracker.report()["status"],"uncertain")
        tracker.observe(120,r)
        out = tracker.report()
        self.assertEqual(out["status"],"provisional")
        self.assertEqual(out["frame_count"],3)
        np.testing.assert_allclose(out["hand_midpoint_world_m"],[.5,0,1.0045])
        self.assertNotIn("indices",tracker.frames[0][0])

    def test_no_anchor_on_ambiguity(self):
        from hand_localization import OnlineHands
        tracker = OnlineHands()
        r = self.scene()
        r["candidates"] *= 2
        tracker.observe(0,r)
        self.assertEqual(tracker.report()["frame_count"],0)

if __name__=="__main__":
    unittest.main()
