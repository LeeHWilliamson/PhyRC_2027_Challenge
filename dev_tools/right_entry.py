"""Post-collar probe. Public observations only. Completion measures motion."""
import numpy as np

from bilateral_insertion import BilateralInsertion
from controller import bounded_position
from geometry import rotation_wxyz


class RightEntry(BilateralInsertion):
    def __init__(self, params):
        self.front = int(params["collar_robot"])
        if self.front not in (0, 1):
            raise ValueError("Invalid collar robot")
        self.right = 1 - self.front
        super().__init__(params)

    def reset(self):
        super().reset()
        self.slow_lift = False
        self.lift_paused = False
        self.pause_ticks = self.clear_ticks = 0
        self.result["lift_recovery"] = []

    def depth(self, grips):
        return float((grips[self.right] - self.origin) @ self.R[1])

    def initialize(self, obs):
        super().initialize(obs)
        if self.phase == "failure":
            return
        # Same coarse vertical half-extent as the hand coverage diagnostic.
        top = float(self.origin[2] + max(self.hl[:, 2]) + .035)
        z = float(self.m0[self.front, 2])
        depth = self.depth(self.m0)
        if not np.isfinite([top, z, depth]).all() or depth < 0:
            self.fail("Invalid post-collar pose or right grip behind hand plane")
            return
        self.target_z = max(z, min(top + .01, z + .22))
        self.target_depth = max(depth, min(.14, depth + .06))
        self.result.update(collar_robot=self.front, right_robot=self.right,
                           estimated_hand_top_m=top, target_z_m=self.target_z,
                           start_z_m=z, start_depth_m=depth, target_depth_m=self.target_depth,
                           limitation="Grip targets only. Inspect fabric and both hands.")
        self.next_increment(z, True)

    def next_increment(self, start, lifting):
        self.pause_ticks = 0
        end = self.target_z if lifting else self.target_depth
        self.goal = min(end, start + (.05 if lifting else .02))
        self.change(("raise" if lifting else "advance") + "_%03dmm" % round(self.goal*1000))

    def status(self, obs):
        if self.phase == "init":
            self.initialize(obs)
        return self.phase if self.phase in ("failure", "unverified") else "running"

    def __call__(self, obs):
        zero = np.zeros((2, 9), np.float32)
        if self.status(obs) != "running":
            return zero
        self.total += 1
        self.n += 1
        if not self.guard(obs):
            return zero
        self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Post-collar FK mismatch")
            return zero
        f, r = self.front, self.right
        grips = self.measure(obs)[0]
        z, depth = float(grips[f, 2]), self.depth(grips)
        p = np.asarray(obs["base_pose_world"], float)
        v = np.asarray(obs["base_twist_world"], float)
        q = float(obs["joint_position"][f, 3])
        ctl = float(obs["controller_target"][f, 0])
        travel = float(np.linalg.norm(p[r, :2] - self.pose0[r, :2]))
        self.result.update(front_z_m=z, right_depth_m=depth, right_travel_m=travel,
                           clearance_m=z-self.result["estimated_hand_top_m"])
        if (not np.isfinite([z, depth, q, ctl, travel]).all() or not np.isfinite(v).all()
                or travel > .07 or np.linalg.norm(p[f, :2]-self.pose0[f, :2]) > .02):
            self.fail("Invalid measurement or base travel limit")
            return zero
        coast = zero.copy()
        for i in (0, 1):
            coast[i, :2] = (rotation_wxyz(p[i, 3:]).T @ v[i, :3])[:2] / .616
            coast[i, 2] = v[i, 5] / 2.86
        if not self.sweep(obs, coast):
            self.fail("Post-collar measured motion veto")
            return zero
        # Paused ticks have their own bounded budget per increment.
        if self.n - self.pause_ticks > 80 or self.total > 550:
            self.fail("Post-collar motion stalled")
            return zero
        lifting = self.phase.startswith("raise")
        if not lifting and z < self.target_z - .012:
            self.fail("Collar height lost")
            return zero
        still = (np.max(np.linalg.norm(v[:, :2], axis=1)) < .015
                 and np.max(abs(v[:, 5])) < .03 and abs(ctl-q) < .004)
        if self.phase == "observe":
            if self.stable.update(still):
                self.change("unverified")
            return zero
        gap = self.goal - (z if lifting else depth)
        a = zero.copy()
        if lifting:
            a[f, 3] = max(0., bounded_position(gap, ctl-q, 1.54, .08/1.54))
            if self.slow_lift:
                # Scale even the small proportional commands near a waypoint.
                a[f, 3] *= .5
        elif gap > .003:
            local = rotation_wxyz(p[r, 3:]).T @ self.R[1]
            a[r, :2] = local[:2] * min(.03, 4.*gap) / .616
        if lifting and self.lift_paused:
            # refresh() and the measured coast check run on every tick above.
            # Keep all map evidence. Allow time for normal 20-tick expiry of
            # unconfirmed returns, then require three consecutive clear frames.
            self.pause_ticks += 1
            clear = still and self.sweep(obs, zero) and self.sweep(obs, a)
            self.clear_ticks = self.clear_ticks + 1 if clear else 0
            if self.clear_ticks < 3:
                if self.pause_ticks >= 30:
                    self.fail("Collar lift did not settle or clear after veto")
                return zero
            self.lift_paused = False
            self.result["lift_recovery"][-1].update(resumed_step=self.total)
        elif not self.sweep(obs, a):
            if not lifting or a[f, 3] <= 0 or self.pause_ticks >= 30:
                self.fail("Post-collar command veto")
                return zero
            self.slow_lift = self.lift_paused = True
            self.clear_ticks = 0
            self.stable.update(False)
            self.result["lift_recovery"].append(dict(
                step=self.total, phase=self.phase, z_m=z, collision=self.last_collision))
            return zero
        if self.stable.update(gap <= .004 and still):
            self.milestones.append(dict(step=self.total, phase=self.phase, z_m=z, depth_m=depth))
            if lifting and self.goal < self.target_z:
                self.next_increment(self.goal, True)
            elif lifting:
                self.next_increment(depth, False)
            elif self.goal < self.target_depth:
                self.next_increment(self.goal, False)
            else:
                self.change("observe")
            return zero
        return a


def make_controller(params):
    return RightEntry(params)
