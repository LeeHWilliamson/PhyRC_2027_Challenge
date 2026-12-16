"""Kinematic smoke tests. No simulated fabric or contact inference."""
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

PART = Path(__file__).resolve().parents[1] / "participant"
sys.path.insert(0, str(PART))
from wrist_retention import make_controller, RearNecklineGrasp
from bilateral_insertion import BilateralInsertion


class TestWrist(unittest.TestCase):
    def exercise(self, left, blocked=False, missing=False, stuck=False, deep=False, resumed=False,
                 relief=False, veto_partner=False, detour=False, inward=None, continuous=False):
        path = PART / "stretch.json"
        params = json.loads(path.read_text())
        params.update(robot_mask_model_path=str(path), hand_reference={})
        params["continuous_entry"] = continuous
        params["forearm_test"] = deep
        params["partner_relief"] = relief
        probe = make_controller(params)
        probe.reset()
        c = probe.advance
        c.R = np.eye(3)
        c.origin = np.array([0., -.116 if resumed else (.06 if inward else .16), 0.])
        if continuous:
            c.origin[1] = .37
        c.hl = np.zeros((2, 3))
        c.yaw0 = np.zeros(2)
        c.side_order = [1-left, left]
        c.guard = lambda obs, **kwargs: True
        c.refresh = lambda obs: None
        c.measure = lambda obs: (obs["base_pose_world"][:, :3] + obs["joint_position"][:, 3:4]*[0, 0, 1], None, [15, 15])
        c.entry_sample = lambda obs: []
        c.sweep = lambda obs, a: not blocked or not np.any(a)
        c.q0 = np.zeros((2, 13))
        obs = dict(gripper_close_command=np.ones((2, 1), bool), base_pose_world=np.tile([0., 0., 0., 1., 0., 0., 0.], (2, 1)),
                   base_twist_world=np.zeros((2, 6)), joint_position=c.q0.copy(),
                   controller_target=np.zeros((2, 6)))
        if relief:
            obs["base_pose_world"][left, 0] = .28
            obs["base_pose_world"][1-left, 0] = -.24
            if inward:
                def sweep(obs, a, **kw):
                    if probe.stage == "partner_inward":
                        return not a.any()
                    return probe.stage != "partner_settle" or inward != "unsafe"
                c.sweep = sweep
            if veto_partner:
                c.sweep = lambda obs, a, **kw: not a[1-left].any()
            if detour:
                def obstructed(obs, a, **kw):
                    if probe.stage != "partner_forward":
                        return sweep(obs, a, **kw) if inward else True
                    i = 1-left
                    if "base_offset" in kw:
                        x = obs["base_pose_world"][i, 0] + kw["base_offset"][i, 0]
                        return x <= -.275
                    # Simulate a transient measured-velocity veto after starting.
                    return not (probe.ticks == 3 and a[i, 1] > 0)
                c.sweep = obstructed
        with patch("contact_tolerant_insertion.ContactTolerantInsertion.begin_entry",
                   BilateralInsertion.start_advance):
            c.begin_entry(obs)

        def located(child, obs):
            child.grid = SimpleNamespace(include_fabric_obstacles=False)
            child.helper, child.holder = left, 1-left
            child.measure = c.measure
            child.refresh = c.refresh
            child.select = lambda obs: None if missing else c.measure(obs)[0][left]
            child.motion = lambda obs, goal: (np.zeros((2, 9)), np.zeros(3))
            child.sweep = c.sweep
            child.change("locate")

        with patch.object(RearNecklineGrasp, "initialize", located):
            for _ in range(400):
                if probe.status(obs) != "running":
                    break
                waiting = probe.stage == "after_release"
                moving = probe.stage in ("partner_forward", "partner_inward")
                settling = probe.stage == "partner_settle"
                if settling and inward == "drift":
                    obs["base_twist_world"][left, 0] = .02
                a = probe(obs)
                if settling:
                    self.assertFalse(a.any())
                if moving:
                    self.assertTrue(obs["gripper_close_command"].all())
                    self.assertFalse(a[:, 8].any())
                else:
                    self.assertFalse(np.any(a[1-left]))
                if waiting:
                    self.assertFalse(a.any())
                self.assertTrue(np.isfinite(a).all() and np.max(abs(a)) <= 1.)
                if a[left, 8] < 0:
                    self.assertGreaterEqual(c.depth(obs), .29 if deep else .125)
                if a[left, 8] and not stuck:
                    obs["gripper_close_command"][left] = a[left, 8] > 0
                obs["base_twist_world"][:, :2] = a[:, :2]*.616
                obs["base_pose_world"][:, :2] += a[:, :2]*.616*.05
                obs["joint_position"][:, 3] += a[:, 3]*1.54*.05
                obs["controller_target"][:, 0] = obs["joint_position"][:, 3]
        if inward in ("unsafe", "drift"):
            self.assertEqual(probe.stage, "failure")
            self.assertTrue(obs["gripper_close_command"].all())
            self.assertNotIn("release", [e["stage"] for e in probe.events])
            return
        if veto_partner:
            self.assertEqual(probe.reason, "Partner motion veto")
            self.assertTrue(obs["gripper_close_command"].all())
            return
        if blocked or missing or stuck:
            self.assertEqual(probe.status(obs), "failure", probe.events)
            self.assertEqual(probe.collar is None, blocked or stuck)
            return
        self.assertEqual(probe.status(obs), "unverified", probe.events)
        steps = {e["stage"]: e["step"] for e in probe.events}
        self.assertEqual(steps["collar"] - steps["after_release"], 60 if deep or relief else 20)
        if relief:
            release = next(e for e in probe.events if e["stage"] == "release")
            if detour:
                self.assertEqual(probe.recovery_log[0]["cause"], "measured_motion")
                self.assertAlmostEqual(probe.lane, .04)
                self.assertAlmostEqual(release["grip_xy_m"][1-left][0], -.28 if inward else -.22, delta=.009)
            self.assertLess(abs(release["lead_m"]), .03)
            if inward:
                self.assertEqual(release["fallback"], "inward_veto")
                self.assertEqual(steps["release"] - steps["partner_settle"], 5)
                self.assertLessEqual(release["span_reduction_m"], 0.)
            else:
                self.assertGreater(release["span_reduction_m"], .04)
            self.assertLess(steps["partner_forward"], steps["partner_inward"])
            self.assertLess(steps["partner_inward"], steps["release"])
        if deep:
            self.assertEqual([r["elapsed_s"] for r in probe.release_samples], [.5, 1., 1.5, 2., 2.5])
            self.assertAlmostEqual(c.distance, .184 if resumed else .46)
        self.assertGreater(probe.events[-1]["achieved_lift_m"], .16)
        self.assertFalse(probe(obs).any())
        json.dumps(probe.events, allow_nan=False)

    def test_settling_recoil(self):
        path = PART / "stretch.json"
        params = json.loads(path.read_text())
        params.update(robot_mask_model_path=str(path), hand_reference={})
        probe = make_controller(params)
        c = probe.advance
        c.left, c.right = 0, 1
        c.stationary_start = np.zeros(2)
        c.entry_sample = lambda obs: []
        c.depth = lambda obs: .123603
        obs = dict(gripper_close_command=np.ones((2, 1), bool),
                   base_pose_world=np.zeros((2, 7)), base_twist_world=np.zeros((2, 6)))
        probe.change("before_release", depth_m=.130537)
        for _ in range(10):
            self.assertFalse(probe(obs).any())
        self.assertEqual(probe.stage, "release")
        self.assertAlmostEqual(probe.events[-1]["recoil_m"], .006934)
        a = probe(obs)
        self.assertEqual(a[0, 8], -1)
        self.assertFalse(a[1].any())
        obs["gripper_close_command"][0] = False
        probe(obs)
        self.assertEqual(probe.stage, "after_release")

    def test_grip_lag(self):
        path = PART / "stretch.json"
        params = json.loads(path.read_text())
        params.update(robot_mask_model_path=str(path), hand_reference={})
        c = make_controller(params).advance
        c.phase = "advance"
        c.left, c.right = 0, 1
        c.advance_start = np.zeros((2, 2))
        c.R = np.eye(3)
        c.yaw0 = np.zeros(2)
        c.distance = .3135
        c.depth = lambda obs: .1277
        p = np.tile([0., 0., 0., 1., 0., 0., 0.], (2, 1))
        p[0, 1] = c.distance
        a = c.base_commands({"base_pose_world": p}, None, .25)
        self.assertGreater(a[0, 1], 0)
        self.assertFalse(a[1].any())

    def test_forearm_from_roll(self):
        self.exercise(0, deep=True)

    def test_forearm_from_partway(self):
        self.exercise(1, deep=True, resumed=True)

    def test_forearm_block(self):
        self.exercise(0, deep=True, blocked=True)

    def test_long_approach_from_roll(self):
        self.exercise(0, relief=True, continuous=True)

    def test_partner_relief(self):
        for left in (0, 1):
            self.exercise(left, relief=True)

    def test_coast_recovery_and_outward_leg(self):
        for left in (0, 1):
            self.exercise(left, relief=True, detour=True)

    def test_inward_veto_releases_after_settling(self):
        for left in (0, 1):
            self.exercise(left, relief=True, inward="blocked", detour=True)

    def test_unsafe_stationary_pose_prevents_release(self):
        self.exercise(0, relief=True, inward="unsafe")

    def test_continued_motion_prevents_release(self):
        self.exercise(1, relief=True, inward="drift")

    def test_partner_veto_prevents_release(self):
        self.exercise(0, relief=True, veto_partner=True)

    def test_left_zero(self):
        self.exercise(0)

    def test_left_one(self):
        self.exercise(1)

    def test_blocked(self):
        self.exercise(0, blocked=True)

    def test_no_collar(self):
        self.exercise(1, missing=True)

    def test_release_rejected(self):
        self.exercise(0, stuck=True)


if __name__ == "__main__":
    unittest.main()
