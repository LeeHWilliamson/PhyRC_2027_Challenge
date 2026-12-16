"""Synthetic 20 Hz kinematics. No simulator state or garment physics."""
from pathlib import Path
import json
import sys
import unittest

import numpy as np

PART = Path(__file__).resolve().parents[1]/"participant"
sys.path.insert(0, str(PART))
from side_regrasp import make_controller
from geometry import rotation_wxyz


def fixture(front=0):
    model = PART/"stretch.json"
    hands = [dict(side=s, center_world_m=[.19*s, 0., 1.14]) for s in (-1, 1)]
    params = json.loads(model.read_text())
    params.update(collar_robot=front, robot_mask_model_path=str(model),
                  hand_reference=dict(status="provisional", hands=hands,
                                      head_proxy_world_m=[0., .54, 1.08]))
    c = make_controller(params)
    i = 1-front
    p = np.zeros((2, 7))
    q = np.zeros((2, 13))
    for j, angle in ((front, np.pi/2), (i, -.33)):
        p[j, 3:] = [np.cos(angle/2), 0, 0, np.sin(angle/2)]
    p[front, :2] = [-.06, -.62]
    p[i, :2] = [-1.03, .63]
    q[front, 3], q[i, 3] = 1.005, .89
    q[front, 4:8], q[i, 4:8] = .075, .098
    q[i, 10] = -1.1
    q[:, 11:] = .103
    ctl = np.zeros((2, 9))
    ctl[:, 0], ctl[:, 1], ctl[:, 2:5] = q[:, 3], q[:, 4:8].sum(1), q[:, 8:11]
    obs = dict(base_pose_world=p, joint_position=q, controller_target=ctl,
               base_twist_world=np.zeros((2, 6)), gripper_close_command=np.ones((2, 1), bool),
               fingertip_origin_distance=np.full((2, 1), .04))
    c.measure = lambda o: (c.tip_fk(q, p), None, [30, 30])
    c.refresh = lambda o: None
    c.sweep = lambda *a, **k: True
    pts = np.array([[x, y, 1.17+.2*(x+.10)] for x in np.arange(-.15,.02,.01)
                    for y in np.arange(.24,.36,.01)])
    c.fabric = lambda o: (pts, np.tile([3, 120, 130, 1], (len(pts), 1)))
    return c, obs


def advance(obs, a):
    for i, p in enumerate(obs["base_pose_world"]):
        v = rotation_wxyz(p[3:]) @ np.r_[a[i, :2]*.616, 0.]
        obs["base_twist_world"][i, :3] = v
        p[:3] += v*.05
        ctl, q = obs["controller_target"][i], obs["joint_position"][i]
        ctl[:5] += a[i, 3:8]*[1.54, 1.21, 5.5, 5.5, 5.5]*.05
        q[3], q[4:8], q[8:11] = ctl[0], ctl[1]/4, ctl[2:5]
        if a[i, 8]:
            obs["gripper_close_command"][i] = a[i, 8] > 0
            q[11:] = .103 if a[i, 8] > 0 else .45


class TestSide(unittest.TestCase):
    def test_overarm(self):
        for front in (0, 1):
            c, obs = fixture(front)
            for _ in range(700):
                if c.status(obs) != "running":
                    break
                a = c(obs)
                self.assertFalse(a[:, 2].any())
                if c.transferring:
                    self.assertFalse(a[front].any())
                if c.phase in ("retention", "hold_patch"):
                    self.assertFalse(a.any())
                advance(obs, a)
            self.assertEqual(c.status(obs), "unverified", c.result)
            self.assertTrue(obs["gripper_close_command"].all())
            steps = {e["phase"]: e["step"] for e in c.history}
            self.assertEqual(steps["disengage"]-steps["retention"], 60)
            self.assertLess(steps["raise_side"], steps["over_cross"])
            self.assertLess(steps["descend"], steps["close_patch"])
            self.assertLess(c.result["side_offset_m"][0], .181)
            self.assertTrue(c.result["targets"][0]["blue"])
            self.assertFalse(c(obs).any())
            json.dumps(c.diagnostics(obs), allow_nan=False)

    def test_lost_support(self):
        c, obs = fixture()
        for _ in range(120):
            a = c(obs)
            advance(obs, a)
            if c.phase == "retention":
                break
        self.assertEqual(c.phase, "retention")
        obs["gripper_close_command"][c.front] = False
        self.assertFalse(c(obs).any())
        self.assertEqual(c.status(obs), "failure")

    def test_no_blind_close(self):
        c, obs = fixture()
        c.fabric = lambda o: (np.empty((0,3)), np.empty((0,4), int))
        for _ in range(400):
            a = c(obs)
            self.assertLessEqual(a[c.right, 8], 0.)
            advance(obs, a)
            if c.phase == "failure":
                break
        self.assertEqual(c.result["reason"], "No visible reachable upper patch")

    def test_no_release_when_unsafe(self):
        c, obs = fixture()
        c.sweep = lambda *a, **k: False
        self.assertFalse(c(obs).any())
        self.assertEqual(c.status(obs), "failure")
        self.assertTrue(obs["gripper_close_command"].all())


if __name__ == "__main__":
    unittest.main()
