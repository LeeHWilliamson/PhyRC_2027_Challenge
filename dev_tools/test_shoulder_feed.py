"""Kinematic checks only. No evidence of cloth capture."""
import unittest
import numpy as np

import test_right_entry
from shoulder_feed import make_controller, rotation_wxyz


class TestFeed(unittest.TestCase):
    def fixture(self, f=0):
        old, obs, grips = test_right_entry.TestRightEntry().setup_probe(f, z=1.185)
        grips[f] = [.01, .14, 1.185]
        grips[1-f] = [-.01, .077, 1.27]
        c = make_controller(old.cal)
        c.measure, c.refresh, c.sweep = old.measure, old.refresh, old.sweep
        return c, obs, grips

    def test_coupled(self):
        for f in (0, 1):
            c, obs, grips = self.fixture(f)
            initial = grips.copy()
            checks = 0
            for _ in range(300):
                if c.status(obs) != "running":
                    break
                a = c(obs)
                self.assertFalse(a[:,2:].any())
                if c.phase == "paired_check":
                    checks += 1
                    self.assertFalse(a.any())
                for i, pose in enumerate(obs["base_pose_world"]):
                    v = rotation_wxyz(pose[3:]) @ np.r_[a[i,:2]*.616, 0.]
                    self.assertTrue(0 <= v[1] <= .03001)
                    obs["base_twist_world"][i,:3] = v
                    pose[:3] += v*.05
                    grips[i] += v*.05
                self.assertAlmostEqual(grips[f,1]-grips[1-f,1], .063, places=5)
            self.assertEqual(c.phase, "unverified")
            self.assertGreaterEqual(checks, 20)
            self.assertEqual(len(c.milestones), 3)
            np.testing.assert_allclose(grips-initial, [[0,.15,0]]*2, atol=.003)

    def test_unequal_progress(self):
        c, obs, grips = self.fixture()
        c.status(obs)
        grips[1,1] += .01
        a = c(obs)
        self.assertFalse(a[1].any())
        self.assertTrue(a[0].any())
        grips[1,1] += .06
        self.assertFalse(c(obs).any())
        self.assertEqual(c.phase, "failure")

    def test_blocked(self):
        c, obs, _ = self.fixture()
        c.sweep = lambda o, a: not a.any()
        self.assertFalse(c(obs).any())
        self.assertEqual(c.phase, "failure")

    def test_lost_grasp(self):
        c, obs, _ = self.fixture()
        c.status(obs)
        obs["gripper_close_command"][1] = False
        self.assertFalse(c(obs).any())
        self.assertEqual(c.phase, "failure")

    def test_head_buffer(self):
        c, obs, _ = self.fixture()
        c.hands["head_proxy_world_m"][1] = .39
        c.status(obs)
        self.assertAlmostEqual(c.paired_goal, .07)


if __name__ == "__main__":
    unittest.main()
