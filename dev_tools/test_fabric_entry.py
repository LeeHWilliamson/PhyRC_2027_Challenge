"""Offline checks for the insertion-only experiment."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

PART = Path(__file__).resolve().parents[1] / "participant"
sys.path.insert(0, str(PART))
from fabric_entry import FabricEntry, depth_plan, rim_gaps
from contact_tolerant_insertion import ContactTolerantInsertion


class DepthTest(unittest.TestCase):
    hands = np.array([[-.2, 0., 0.], [.2, 0., 0.]])

    def patch_points(self, depths):
        return np.array([[h[0] + x, -depth, z] for h, depth in zip(self.hands, depths)
                         for x in np.linspace(-.04, .04, 7) for z in (-.02, .02)])

    def test_direction_and_limit(self):
        for side, depths in enumerate(((.21, .16), (.16, .21))):
            plan = depth_plan([rim_gaps(self.patch_points(depths), self.hands)] * 3)
            self.assertEqual(plan["side"], side)
            self.assertAlmostEqual(plan["distance_m"], .02)

    def test_sparse_lower_trim(self):
        points = self.patch_points([.165, .108])
        # Only 1/6 of the samples below each hand. A quartile gate rejects both.
        upper = points[points[:, 2] > 0].copy()
        upper[:, 1] += .005
        points = np.vstack([points, *[upper] * 4])
        evidence = []
        gaps = rim_gaps(points, self.hands, evidence)
        self.assertEqual(evidence[0]["band_counts"][0], 7)
        np.testing.assert_allclose(np.array(gaps)[:, 0], [.165, .108])
        self.assertEqual(depth_plan([gaps] * 3)["side"], 0)
        self.assertIsNone(rim_gaps(upper, self.hands))

    def test_skip(self):
        self.assertIsNone(rim_gaps(self.patch_points([.18]), self.hands))
        for row in (None, [[.21, .17], [.17, .21]], [[.18, .18], [.18, .18]],
                    [[.06, .06], [.14, .14]]):
            self.assertNotIn("side", depth_plan([row] * 3))
        row = [[.18, .18], [.15, .15]]
        self.assertNotIn("side", depth_plan([row, row, row[::-1]]))

    def controller(self):
        path = PART / "stretch.json"
        params = json.loads(path.read_text())
        params.update(robot_mask_model_path=str(path), hand_reference={})
        c = FabricEntry(params)
        c.R = np.eye(3)
        c.hl = self.hands
        c.side_order = np.array([1, 0])
        c.guard = lambda obs: True
        c.refresh = lambda obs: None
        c.correction_clear = lambda obs, offset: (True, None)
        return c

    def check_frames(self, c, obs, depths):
        c.vertical_rows = []
        c.change("pre_entry_check")
        values = ({}, self.patch_points(depths), self.hands, self.hands[::-1])
        with patch("fabric_entry.measure_alignment", return_value=values):
            for _ in range(11):
                c(obs)

    def test_recheck_and_budget(self):
        obs = {"base_pose_world": np.zeros((2, 7))}
        c = self.controller()
        with patch.object(ContactTolerantInsertion, "begin_entry") as advance:
            for _ in range(2):
                self.check_frames(c, obs, [.21, .16])
                self.assertEqual(c.phase, "clearance_move")
                np.testing.assert_allclose(c.base_goal - obs["base_pose_world"][:, :2],
                                           [[0., 0.], [0., .02]])
                obs["base_pose_world"][:, :2] = c.base_goal
            advance.assert_not_called()
            self.check_frames(c, obs, [.21, .16])
            advance.assert_called_once()
            self.assertEqual(c.result["fabric_depth_checks"][-1]["reason"], "budget_or_block")
            json.dumps(c.result, allow_nan=False)

    def test_veto(self):
        c = self.controller()
        c.correction_clear = lambda obs, offset: (False, {"robot": 1})
        with patch.object(ContactTolerantInsertion, "begin_entry") as advance:
            self.check_frames(c, {"base_pose_world": np.zeros((2, 7))}, [.21, .16])
            advance.assert_called_once()
            self.assertEqual(c.depth_moves, 0)


if __name__ == "__main__":
    unittest.main()
