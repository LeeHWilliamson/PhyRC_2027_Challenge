"""Exercise the real sweep routing with synthetic boxes and scene hits."""
import unittest
from unittest.mock import patch

import numpy as np

import test_right_entry


class TestProbeContact(unittest.TestCase):
    def setUp(self):
        self.c, self.obs, self.grips = test_right_entry.TestRightEntry().setup_probe()
        c = self.c
        c.status(self.obs)
        del c.sweep  # use InsertionWiden.sweep
        c.points = np.asarray([c.origin.copy()])
        c.sources = np.array([[4, 132, 96]])
        c.source_steps = np.array([0])
        c.persistent = np.array([False])
        c.memory_rows = [dict(rgb=[152,147,144], count=1, last=0)]
        self.tip = "gripper_fingertip_left_link"
        self.box = np.array([c.origin-.01, c.origin+.01])
        self.zero = np.zeros((2, 9), np.float32)

    def sweep(self, name, partner=False):
        boxes = [[(name, self.box)], [("arm", self.box)] if partner else []]
        with patch("insertion_widen.footprint", return_value=boxes), patch(
                "insertion_widen.distal_hits", return_value=np.array([True])):
            return self.c.sweep(self.obs, self.zero, horizons=[0., .15])

    def test_distal_only(self):
        self.assertTrue(self.sweep(self.tip))
        self.assertEqual(self.c.result["distal_sample_count"], 1)
        self.assertEqual(self.c.result["last_distal_sample"]["source"], [4,132,96])
        for name in ("arm", "base", "column", "wrist"):
            self.assertFalse(self.sweep(name))

    def test_partner_overlap(self):
        self.c.points = np.empty((0, 3))
        self.assertFalse(self.sweep(self.tip, True))
        self.assertEqual(self.c.last_collision["partner_component"], "arm")

    def test_outside_and_navigation(self):
        self.c.phase = "nav_route"
        self.assertFalse(self.sweep(self.tip))
        self.c.phase = "paired_000mm"
        self.box[:, 2] += .5
        self.c.points[:, 2] += .5
        self.assertFalse(self.sweep(self.tip))

    def test_progress(self):
        for moving in (True, False):
            self.setUp()
            self.c.sweep = lambda o, a: True
            for _ in range(21):
                self.c.contact_tick = self.c.total+1
                a = self.c(self.obs)
                if moving:
                    self.grips[0, 2] += a[0, 3]*.05*1.54
            if moving:
                self.assertEqual(self.c.status(self.obs), "running")
            else:
                self.assertFalse(a.any())
                self.assertEqual(self.c.status(self.obs), "failure")
                self.assertIn("blocked_motion", self.c.result)


if __name__ == "__main__":
    unittest.main()
