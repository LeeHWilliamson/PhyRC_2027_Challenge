"""V14 simulated kinematics and synthetic public camera sectors."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

PART = Path(__file__).resolve().parents[1] / "participant"
sys.path.insert(0, str(PART))
from hand_coverage import SECTORS
from sequential_entry import SequentialEntry, left_vote, verdict


def sample(top, bottom):
    states = ["unknown"] * 8
    states[0], states[4] = top, bottom
    return dict(status="sampled", sector_order=SECTORS,
                hands=[dict(side=-1, sections=[]),
                       dict(side=1, sections=[dict(proximal_offset_m=x, states=states)
                                              for x in (0., .05)])])


LOW = sample("sampled_free", "fabric")
HIGH = sample("fabric", "sampled_free")
OK = sample("fabric", "fabric")
HIDDEN = sample("unknown", "fabric")


class CheckEntry(unittest.TestCase):
    def test_unknown_is_not_free(self):
        self.assertEqual(left_vote(HIDDEN), "unknown")
        self.assertEqual(left_vote({"status": "unknown"}), "unknown")
        self.assertEqual(verdict(["raise", "raise", "raise", "lower"]), "unknown")
        self.assertEqual(verdict(["raise", "raise"]), "unknown")

    def exercise(self, first, later, left=0, blocked=False):
        path = PART / "stretch.json"
        seq = SequentialEntry(dict(json.loads(path.read_text()), hand_reference={},
                                   robot_mask_model_path=str(path)))
        w = seq.wrist
        c = w.advance
        c.left, c.right = left, 1-left
        c.R, c.origin, c.yaw0 = np.eye(3), np.zeros(3), np.zeros(2)
        c.phase = "advance"
        w.change("release")
        w.observer.freeze = lambda *args: None
        w.observer.sample = lambda *args: later if w.retried or w.looked else first
        c.guard = lambda obs: True
        c.refresh = lambda obs: None
        c.sweep = lambda obs, a: not blocked or not a.any()
        c.measure = lambda obs: (obs["base_pose_world"][:, :3] +
                                  obs["joint_position"][:, 3:4]*[0, 0, 1], None, [15, 15])
        obs = dict(gripper_close_command=np.ones((2, 1), bool),
                   base_pose_world=np.tile([0., .14, 0., 1., 0., 0., 0.], (2, 1)),
                   base_twist_world=np.zeros((2, 6)), joint_position=np.zeros((2, 13)),
                   controller_target=np.zeros((2, 6)))
        pos = obs["base_pose_world"]
        low = .14
        for _ in range(500):
            if seq.status(obs) != "running":
                break
            a = seq(obs)
            self.assertTrue(np.isfinite(a).all() and abs(a).max() <= 1)
            if a[:, 8].any():
                self.assertTrue(w.approved)
                self.assertEqual(a[left, 8], -1)
                self.assertEqual(a[1-left, 8], 0)
                self.assertTrue(np.allclose(pos[:, 1], .14, atol=.009))
                break
            pos[:, :2] += a[:, :2] * .616 * .05
            low = min(low, max(pos[:, 1]))
            obs["joint_position"][:, 3] += a[:, 3] * 1.54 * .05
            obs["controller_target"][:, 0] = obs["joint_position"][:, 3]
        else:
            self.fail("controller failed to terminate")
        self.assertEqual(obs["joint_position"][1-left, 3], 0)
        return seq, low, obs["joint_position"][left, 3]

    def test_direction_and_return(self):
        for first, sign, left in [(LOW, 1, 0), (HIGH, -1, 1)]:
            seq, low, dz = self.exercise(first, OK, left)
            self.assertTrue(seq.wrist.approved)
            self.assertLess(low, -.07)
            self.assertAlmostEqual(dz, sign*.04, delta=.003)

    def test_no_retry(self):
        seq, low, dz = self.exercise(OK, OK)
        self.assertTrue(seq.wrist.approved)
        self.assertEqual((low, dz), (.14, 0))

    def test_hold_after_retry_or_inspection(self):
        for case in (LOW, HIDDEN):
            seq, low, dz = self.exercise(case, case)
            self.assertEqual(seq.status({}), "unverified")
            self.assertIsNone(seq.right)
            self.assertFalse(seq.wrist.approved)
            self.assertAlmostEqual(dz, .04 if case is LOW else .01, delta=.003)
            self.assertEqual(sum(e["stage"] == "withdraw" for e in seq.wrist.events),
                             int(case is LOW))

    def test_veto(self):
        seq, low, dz = self.exercise(LOW, OK, blocked=True)
        self.assertEqual(seq.status({}), "failure")
        self.assertEqual((low, dz), (.14, 0))
