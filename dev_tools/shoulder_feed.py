"""Simulated coordinated shoulder approach from the side regrasp. No head pass."""
import numpy as np

from geometry import rotation_wxyz
from right_entry import RightEntry


class ShoulderFeed(RightEntry):
    def initialize(self, obs):
        super().initialize(obs)
        if self.phase == "failure":
            return
        # Preserve the ordering actually restored, without designating either
        # grip as the leader or trying to move one through the other.
        self.initial_pair = (self.m0[self.right]-self.m0[self.front]) @ self.R.T
        head = np.asarray(self.hands["head_proxy_world_m"], float)
        self.room = (head-self.m0) @ self.R[1] - .18
        if not np.isfinite(self.room).all() or min(self.room) <= 0:
            self.fail("No forward room before estimated head buffer")
            return
        self.paired_goal = min(.15, float(min(self.room)))
        self.target_depth = self.result["start_depth_m"] + self.paired_goal
        self.result.update(shoulder_feed=True, target_depth_m=self.target_depth,
                           travel_goal_m=self.paired_goal, pair_start_m=self.initial_pair.tolist(),
                           limitation="Grip motion only. Inspect fabric following and both arms.")
        self.change("paired_feed")

    def paired_step(self, obs, grips, p, still):
        zero = np.zeros((2, 9), np.float32)
        progress = (grips-self.m0) @ self.R[1]
        pair = (grips[self.right]-grips[self.front]) @ self.R.T
        remaining = self.room-progress
        self.result.update(grip_progress_m=progress.tolist(), pair_now_m=pair.tolist(),
                           base_progress_m=((p[:, :2]-self.pose0[:, :2]) @ self.R[1,:2]).tolist(),
                           grip_lead_m=float(np.ptp(progress)), head_buffer_remaining_m=remaining.tolist())
        if not np.isfinite(pair).all() or not np.isfinite(progress).all():
            self.fail("Invalid grasp geometry")
            return zero
        if self.initial_pair[1]*pair[1] < 0:
            self.fail("Longitudinal grip order changed")
            return zero
        if self.phase == "paired_stop":
            if self.stable.update(still):
                self.change("unverified")
            return zero
        if min(remaining) <= 0 or min(progress) >= self.paired_goal-.003:
            if min(progress) < self.paired_goal-.003:
                self.result["partial_motion"] = "Estimated head buffer reached"
            self.record(progress, pair, "paired_stop")
            return zero
        if max(self.result["front_travel_m"], self.result["right_travel_m"]) >= self.paired_goal+.03:
            self.result["partial_motion"] = "Base travel budget reached"
            self.record(progress, pair, "paired_stop")
            return zero
        if self.phase == "paired_check":
            if self.n >= 20 and still:
                self.change("paired_continue")
            return zero
        if self.phase == "paired_feed" and min(progress) >= .05:
            self.record(progress, pair, "paired_check")
            return zero
        if self.phase == "paired_continue" and min(progress) >= .10:
            self.record(progress, pair, "paired_100mm")

        # Relative feedback only slows the leading grip. Both motions are
        # forward translations in the same hand frame, with holding setpoints.
        a = zero.copy()
        cap = .02 if self.phase == "paired_feed" else .03
        for i in (0, 1):
            speed = max(0., min(cap-4.*(progress[i]-min(progress)),
                                4.*(self.paired_goal-progress[i]), 4.*remaining[i]))
            local = rotation_wxyz(p[i,3:]).T @ self.R[1]
            a[i,:2] = local[:2]*speed/.616
        if not self.sweep(obs, a):
            self.fail("Shoulder feed command veto")
            return zero
        return self.monitor_progress(obs, a)

    def record(self, progress, pair, phase):
        self.milestones.append(dict(step=self.total, phase=phase, grip_progress_m=progress.tolist(),
                                    pair_m=pair.tolist()))
        self.change(phase)


def make_controller(params):
    return ShoulderFeed(dict(params, paired_traversal=True))
