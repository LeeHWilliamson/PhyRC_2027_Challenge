"""Simulation probes only. No inference about forces or physical safety."""
import numpy as np

from dressing_collision import DISTAL
from geometry import rotation_wxyz


class ProbeContact:
    """Use insertion_widen's scene-point hook, never its inter-robot check."""

    def reset(self):
        super().reset()
        self.contact_seen = set()
        self.contact_tick = -1
        self.contact_motion = []
        self.last_motion_tick = -1
        self.result.update(distal_samples=[], distal_sample_count=0)

    def advisory_hand_hit(self, i, name, j, dt, prospective):
        # Preserve the prior controller's rules during preparation/planning.
        active = self.phase.startswith(("raise_", "advance_", "paired_")) or (
            self.phase == "advance" and self.cal.get("continuous_entry"))
        active = active or self.phase in getattr(self, "contact_phases", ())
        if not active or prospective:
            original = getattr(super(), "advisory_hand_hit", None)
            return bool(original and original(i, name, j, dt, prospective))
        if name not in DISTAL:
            return False
        point = self.points[j]
        x, y, z = (point-self.origin) @ self.R.T
        # Span of the hands plus the outboard grasps, from collar to forearms.
        if not (min(self.hl[:, 0])-.15 <= x <= max(self.hl[:, 0])+.15
                and -.15 <= y <= .35 and -.27 <= z <= .13):
            return False
        if self.contact_tick != self.total:
            self.contact_seen.clear()
            self.contact_tick = self.total
        key = (i, name, j)
        if key not in self.contact_seen:
            self.contact_seen.add(key)
            self.result["distal_sample_count"] += 1
            sample = dict(step=self.total, phase=self.phase, robot=int(i), component=name,
                          point_world_m=point.tolist(), horizon_s=float(dt),
                          source=self.sources[j].tolist(), observed_step=int(self.source_steps[j]),
                          rgb=self.memory_rows[j].get("rgb"))
            self.result["last_distal_sample"] = sample
            if len(self.result["distal_samples"]) < 40:
                self.result["distal_samples"].append(sample)
        return True

    def monitor_progress(self, obs, action):
        # Compare the preceding second of actual commands to the resulting
        # fingertip motion. Ignore holds and tiny endpoint corrections.
        if self.total != self.last_motion_tick + 1:
            self.contact_motion.clear()
        self.last_motion_tick = self.total
        if self.contact_tick < 0 or self.total-self.contact_tick > 20:
            self.contact_motion.clear()
            return action
        grips = self.measure(obs)[0]
        if len(self.contact_motion) == 20:
            expected = sum(delta for _, delta in self.contact_motion)
            distance = np.linalg.norm(expected, axis=1)
            actual = grips-self.contact_motion[0][0]
            progress = np.sum(actual*expected, axis=1)/np.maximum(distance, 1e-9)
            self.contact_motion.pop(0)
            if np.any((distance >= .01) & (progress < .002)):
                self.result["blocked_motion"] = dict(commanded_m=distance.tolist(),
                                                     projected_m=progress.tolist())
                self.fail("Sustained lack of grip progress after predicted contact")
                return np.zeros_like(action)
        delta = np.zeros((2, 3))
        for i, p in enumerate(obs["base_pose_world"]):
            local = np.r_[action[i, :2]*.616, action[i, 3]*1.54]
            local[0] += action[i, 4]*1.21
            delta[i] = rotation_wxyz(p[3:]) @ local * .05
        self.contact_motion.append((grips.copy(), delta))
        return action
