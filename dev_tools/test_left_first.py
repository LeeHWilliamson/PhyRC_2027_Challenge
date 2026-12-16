"""Kinematic smoke tests. No simulated fabric or contact inference."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

PART = Path(__file__).resolve().parents[1] / "participant"
sys.path.insert(0, str(PART))
from left_first import make_controller
from bilateral_insertion import BilateralInsertion


class TestLeftFirst(unittest.TestCase):
    def exercise(self, left, error, blocked=False):
        path = PART / "stretch.json"
        params = json.loads(path.read_text())
        params.update(robot_mask_model_path=str(path), hand_reference={})
        probe = make_controller(params)
        probe.reset()
        c = probe.controller
        c.R = np.eye(3)
        c.origin = np.array([0., .16, 0.])
        c.hl = np.zeros((2, 3))
        c.yaw0 = np.zeros(2)
        c.side_order = [1-left, left]
        c.guard = lambda obs, **kwargs: True
        c.refresh = lambda obs: None
        c.measure = lambda obs: (np.zeros((2, 3)), None, None)
        c.entry_sample = lambda obs: []
        c.observe_rim = lambda obs: None if error is None else {
            "sides": [{"center_m": -error, "samples": 20}, None]}
        c.sweep = lambda obs, a: not blocked or not np.any(a)
        c.q0 = np.zeros((2, 13))
        obs = dict(base_pose_world=np.tile([0., 0., 0., 1., 0., 0., 0.], (2, 1)),
                   base_twist_world=np.zeros((2, 6)), joint_position=c.q0.copy(),
                   controller_target=np.zeros((2, 6)))
        with patch("contact_tolerant_insertion.ContactTolerantInsertion.begin_entry",
                   BilateralInsertion.start_advance):
            c.begin_entry(obs)
        for _ in range(200):
            if probe.status(obs) != "running":
                break
            a = probe(obs)
            self.assertTrue(np.isfinite(a).all() and np.max(abs(a)) <= 1.)
            self.assertTrue(np.all(a[:, 8] == 0))
            obs["base_twist_world"][:, :2] = a[:, :2]*.616
            obs["base_pose_world"][:, :2] += a[:, :2]*.616*.05
            obs["joint_position"][:, 3] += a[:, 3]*1.54*.05
            obs["controller_target"][:, 0] = obs["joint_position"][:, 3]
        if blocked:
            self.assertEqual(c.phase, "failure")
            self.assertFalse(np.any(obs["base_pose_world"][:, :2]))
            return
        self.assertEqual(probe.status(obs), "unverified")
        seq = c.result["sequential"]
        positions = {e["segment"]: e["travel_m"] for e in seq["events"]}
        at_pause = positions["inspect_right"]
        self.assertGreater(at_pause[left] - at_pause[1-left], .08)
        self.assertIn("finish", positions)
        self.assertEqual("trim_right" in positions, error is not None)
        self.assertLessEqual(abs(seq.get("right_height_delta_m", 0)), .02)
        self.assertFalse(c.result.get("advance_incomplete"))
        json.dumps(c.result, allow_nan=False)

    def test_assignment_zero(self):
        self.exercise(0, .035)

    def test_assignment_one_without_rim(self):
        self.exercise(1, None)

    def test_veto(self):
        self.exercise(1, -.01, True)


if __name__ == "__main__":
    unittest.main()
