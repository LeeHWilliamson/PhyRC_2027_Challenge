"""Synthetic 20 Hz motion tests without Isaac or fabric dynamics."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

PART = Path(__file__).resolve().parents[1] / "participant"
sys.path.insert(0, str(PART))
from right_entry import make_controller
from geometry import rotation_wxyz


class TestRightEntry(unittest.TestCase):
    def setup_probe(self, front=0, z=.98):
        model = PART / "stretch.json"
        params = json.loads(model.read_text())
        hands = [dict(side=i, center_world_m=[.19*i, 0., 1.14]) for i in (-1, 1)]
        params.update(collar_robot=front, robot_mask_model_path=str(model),
                      hand_reference=dict(status="provisional", hands=hands,
                                          head_proxy_world_m=[0., .6, 1.4]))
        c = make_controller(params)
        pose = np.tile([0., 0., 0., .8, 0., 0., .6], (2, 1))
        pose[front, 1] = -.9
        pose[1-front, 0] = -.8
        obs = dict(base_pose_world=pose, base_twist_world=np.zeros((2, 6)),
                   joint_position=np.zeros((2, 13)), controller_target=np.zeros((2, 9)),
                   gripper_close_command=np.ones((2, 1), bool),
                   fingertip_origin_distance=np.full((2, 1), .04))
        obs["joint_position"][:, 4:8] = .08
        grips = np.zeros((2, 3))
        grips[front] = [.02, 0., z]
        grips[1-front] = [-.26, .07, 1.07]
        c.measure = lambda o: (grips, None, [50, 50])
        c.refresh = lambda o: None
        c.sweep = lambda o, a: True
        return c, obs, grips

    def test_roles_and_settled_motion(self):
        for f in (0, 1):
            c, obs, grips = self.setup_probe(f)
            r = 1-f
            for _ in range(550):
                if c.status(obs) != "running":
                    break
                a = c(obs)
                self.assertTrue(np.isfinite(a).all())
                self.assertFalse(a[:, 8].any())
                self.assertLessEqual(np.count_nonzero(a.any(axis=1)), 1)
                dz = a[f, 3]*1.54*.05
                self.assertTrue(0 <= dz <= .00401)
                grips[f, 2] += dz
                obs["joint_position"][f, 3] += dz
                obs["controller_target"][f, 0] += dz
                pose = obs["base_pose_world"][r]
                v = rotation_wxyz(pose[3:]) @ np.r_[a[r, :2]*.616, 0.]
                obs["base_twist_world"][r, :3] = v
                if np.any(v):
                    self.assertGreater(grips[f, 2], 1.18)
                    self.assertAlmostEqual(v[0], 0., places=6)
                    self.assertTrue(0 <= v[1] <= .03001)
                grips[r] += v*.05
                pose[:3] += v*.05
            self.assertEqual(c.status(obs), "unverified", c.result)
            self.assertAlmostEqual(grips[f, 2], 1.185, delta=.004)
            self.assertAlmostEqual(grips[r, 1], .13, delta=.004)
            json.dumps(c.diagnostics(obs), allow_nan=False)

    def test_no_lowering(self):
        c, obs, _ = self.setup_probe(z=1.2)
        self.assertFalse(c(obs).any())
        self.assertEqual(c.target_z, 1.2)

    def test_one_off_lift_veto(self):
        for f in (0, 1):
            c, obs, grips = self.setup_probe(f)
            c.status(obs)
            # A small remaining gap makes the original command slower than
            # the reduced cap already. The retry should still halve it.
            grips[f, 2] = c.goal - .012
            frames = []
            c.refresh = lambda o: frames.append(c.total)
            def sweep(o, a):
                if a[f, 3] and c.total <= 18:
                    c.last_collision = dict(step=c.total)
                    return False
                return True
            c.sweep = sweep
            for _ in range(20):
                self.assertFalse(c(obs).any())
            a = c(obs)
            self.assertEqual(frames, list(range(1, 22)))
            self.assertEqual(np.count_nonzero(a), 1)
            self.assertAlmostEqual(a[f, 3]*1.54, .018)
            event = c.result["lift_recovery"][0]
            self.assertEqual(event["collision"]["step"], 1)
            self.assertEqual(event["resumed_step"], 21)
            c.reset()
            self.assertFalse(c.slow_lift)
            self.assertEqual(c.result["lift_recovery"], [])

    def test_motion_resets_clear_frames(self):
        c, obs, _ = self.setup_probe()
        c.sweep = lambda o, a: c.total != 1 or not a.any()
        for _ in range(3):
            self.assertFalse(c(obs).any())
        obs["controller_target"][0, 0] = .006
        self.assertFalse(c(obs).any())
        obs["controller_target"][0, 0] = 0.
        for _ in range(2):
            self.assertFalse(c(obs).any())
        self.assertGreater(c(obs)[0, 3], 0.)

    def test_coast_veto_is_terminal(self):
        c, obs, _ = self.setup_probe()
        c.sweep = lambda o, a: False
        self.assertFalse(c(obs).any())
        self.assertEqual(c.phase, "failure")
        self.assertFalse(c.lift_paused)

    def test_right_move_veto_is_terminal(self):
        c, obs, _ = self.setup_probe(z=1.2)
        c.sweep = lambda o, a: not a.any()
        for _ in range(11):
            self.assertFalse(c(obs).any())
        self.assertEqual(c.phase, "failure")
        self.assertFalse(c.lift_paused)

    def test_blocked(self):
        c, obs, _ = self.setup_probe()
        c.sweep = lambda o, a: not a.any()
        for _ in range(30):
            self.assertFalse(c(obs).any())
            self.assertEqual(c.status(obs), "running")
        self.assertFalse(c(obs).any())
        self.assertEqual(c.phase, "failure")

    def test_lost_grip(self):
        c, obs, _ = self.setup_probe()
        c.status(obs)
        obs["gripper_close_command"][0] = False
        self.assertFalse(c(obs).any())
        self.assertEqual(c.phase, "failure")

    def test_stalled_lift(self):
        c, obs, _ = self.setup_probe()
        for _ in range(85):
            self.assertFalse(c(obs)[1].any())
        self.assertEqual(c.phase, "failure")


if __name__ == "__main__":
    unittest.main()
