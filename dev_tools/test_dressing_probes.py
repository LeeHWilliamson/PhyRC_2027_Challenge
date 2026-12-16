"""Offline roll discovery, handoff and paired motion checks."""
import os
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "participant"))
from run_dressing_probes import rolls, paired_input, prepare_batch
from sequential_entry import SequentialEntry
from geometry import rotation_wxyz
import test_right_entry


class TestDressingProbes(unittest.TestCase):
    def fixture(self, front=0):
        return test_right_entry.TestRightEntry().setup_probe(front, z=1.19)

    def test_host_batch_allows_container_group(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"batch"
            old = os.umask(0o022)
            try:
                prepare_batch(root)
            finally:
                os.umask(old)
            self.assertEqual(root.stat().st_gid, os.getgid())
            self.assertEqual(root.stat().st_mode & 0o777, 0o770)
            self.assertFalse((root/"paired").exists())
            with self.assertRaises(FileExistsError):
                prepare_batch(root)

    def test_paired(self):
        for f in (0, 1):
            c, obs, grips = self.fixture(f)
            c.traverse = True
            obs["base_pose_world"][0, 3:] = [1., 0., 0., 0.]
            start = grips.copy()
            for _ in range(200):
                if c.status(obs) != "running":
                    break
                a = c(obs)
                if c.phase not in ("paired_150mm", "unverified"):
                    self.assertTrue(a.any(axis=1).all())
                self.assertFalse(a[:, 2:].any())
                for i, pose in enumerate(obs["base_pose_world"]):
                    v = rotation_wxyz(pose[3:]) @ np.r_[a[i, :2]*.616, 0.]
                    self.assertAlmostEqual(v[0], 0., places=6)
                    self.assertTrue(0 <= v[1] <= .03001)
                    obs["base_twist_world"][i, :3] = v
                    pose[:3] += v*.05
                    grips[i] += v*.05
            self.assertEqual(c.status(obs), "unverified")
            self.assertEqual([m["phase"] for m in c.milestones],
                             [f"paired_{i:03d}mm" for i in range(30, 151, 30)])
            np.testing.assert_allclose(grips[:, 1]-start[:, 1], .15, atol=.001)

    def test_v10_boundary_jitter(self):
        c, obs, grips = self.fixture()
        c.traverse = True
        c.status(obs)
        start = grips.copy()
        for i in range(100):
            grips[:, 1] = start[:, 1] + np.array([.036942, .037144])[::(-1)**i]
            self.assertTrue(c(obs).any(axis=1).all())
        self.assertEqual(c.phase, "paired_030mm")
        self.assertEqual(len(c.milestones), 1)

    def test_end_latches_despite_recoil(self):
        c, obs, grips = self.fixture()
        c.traverse = True
        c.status(obs)
        grips[:, 1] += .1495
        self.assertFalse(c(obs).any())
        grips[:, 1] -= .003
        for _ in range(10):
            self.assertFalse(c(obs).any())
        self.assertEqual(c.status(obs), "unverified")

    def test_paired_travel_budget(self):
        c, obs, _ = self.fixture()
        c.traverse = True
        c.status(obs)
        obs["base_pose_world"][0, 1] += .181
        self.assertFalse(c(obs).any())
        self.assertIn("partial_motion", c.result)

    def test_leader_waits_and_block_stops_both(self):
        c, obs, grips = self.fixture()
        c.traverse = True
        c.status(obs)
        grips[0, 1] += .01
        a = c(obs)
        self.assertFalse(a[0].any())
        self.assertTrue(a[1].any())
        c.sweep = lambda o, a: not a.any()
        self.assertFalse(c(obs).any())
        self.assertEqual(c.status(obs), "failure")

    def test_drift_is_recorded(self):
        c, obs, grips = self.fixture()
        c.status(obs)
        obs["base_pose_world"][0, 0] += .02025
        c(obs)
        self.assertAlmostEqual(c.result["front_travel_m"], .02025)
        self.assertEqual(c.status(obs), "running")

    def test_handoff(self):
        for f in (0, 1):
            c, obs, grips = self.fixture(f)
            seq = SequentialEntry(c.cal)
            self.assertTrue(seq.wrist.relief)
            seq.wrist.advance.left = f
            seq.wrist.stage = "done"
            with patch("sequential_entry.RightEntry", return_value=c) as init:
                self.assertEqual(seq.status(obs), "running")
                seq(obs)
                init.assert_called_once()
                self.assertEqual(init.call_args.args[0]["collar_robot"], f)
                self.assertTrue(seq.phase.startswith("right_"))
                json.dumps(seq.diagnostics(obs), allow_nan=False)

    def test_valid_roll_per_seed(self):
        c, _, _ = self.fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(4):
                slot = root/str(i)/"slot_roll.npz"
                slot.parent.mkdir()
                slot.write_bytes(b"fixture")
                state = dict(version=1, seed=[172,193,193,47][i], stage="roll",
                             hand_reference=c.hands, slot_sha256=hashlib.sha256(b"fixture").hexdigest())
                slot.with_name("state.json").write_text(json.dumps(state))
            slot.write_bytes(b"mismatch")
            self.assertEqual(set(rolls(root)), {172,193})

    def test_v8_requires_late_advance(self):
        c, _, _ = self.fixture()
        with TemporaryDirectory() as tmp:
            slot = Path(tmp)/"slot_failure.npz"
            d = dict(collar_robot=0, reason="Invalid measurement or base travel limit",
                     failed_phase="advance_128mm", clearance_m=.009, right_depth_m=.118,
                     start_depth_m=.068)
            r = dict(controller="right_entry.py", diagnostics=d, status="failure",
                     failure_checkpoint_saved=True, params=dict(hand_reference=c.hands))
            slot.with_name("report.json").write_text(json.dumps(r))
            self.assertEqual(paired_input(slot), (c.hands, 0))
            d["failed_phase"] = "raise_1027mm"
            slot.with_name("report.json").write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                paired_input(slot)


if __name__ == "__main__":
    unittest.main()
