"""Vertical grasp retention experiment using public observations only.

Success means the requested lift and sustained visual retention evidence,
not proof that every portion of the garment is clear of the table.
"""
import numpy as np
from geometry import base_to_world, rotation_wxyz
from pickup_policy import cloud
from controller import bounded_position, Stable


class GraspRetention:
    def __init__(self, params):
        self.matrix = np.asarray(params["head_base_from_optical"], dtype=float)
        self.override = params.get("robot")
        self.lift = float(params.get("retention_lift_m", .40))
        self.hold_steps = int(round(float(params.get("hold_s", 3.0)) * 20))
        if self.matrix.shape != (4, 4) or not np.isfinite(self.matrix).all():
            raise ValueError("Expected static camera calibration")
        if not .10 <= self.lift <= .45 or not 20 <= self.hold_steps <= 200:
            raise ValueError("Invalid retention lift or hold duration")
        self.reset()

    def reset(self):
        self.phase = "init"
        self.robot = None
        self.result = {}
        self.n = 0
        self.stable = Stable(10)
        self.loss = Stable(20)
        self.hold = Stable(self.hold_steps)

    def fail(self, reason):
        self.result["failed_phase"] = self.phase
        self.result["reason"] = reason
        self.phase = "failure"

    def closed(self, obs, i):
        return bool(np.asarray(obs["gripper_close_command"][i]).item())

    def measure(self, obs):
        i = self.robot
        pose = np.asarray(obs["base_pose_world"][i], dtype=float)
        local = np.asarray(obs["grasp_pose_base"][i, :3], dtype=float)
        tips = np.array([base_to_world(t, pose)
                         for t in obs["fingertip_position_base"][i]])
        ctl = np.asarray(obs["controller_target"][i], dtype=float)
        return pose, local, tips.mean(axis=0), ctl

    def evidence(self, obs):
        _, _, mid, _ = self.measure(obs)
        p = cloud(obs, self.robot, self.matrix)
        # A tighter vertical band excludes cloth hanging far below the fingers.
        near = p[(np.linalg.norm(p[:, :2] - mid[:2], axis=1) < .20)
                 & (np.abs(p[:, 2] - mid[2]) < .10)]
        q = np.quantile(p[:, 2], [.02, .50, .98]).tolist() if len(p) else None
        return {"visible_blue_pixels": int(len(p)),
                "near_gripper_pixels": int(len(near)),
                "cloth_height_quantiles_m": q,
                "near_upper_m": float(np.quantile(near[:, 2], .98)) if len(near) else None}

    def initialize(self, obs):
        closed = [i for i in range(2) if self.closed(obs, i)]
        if self.override is None and len(closed) != 1:
            self.fail("Expected exactly one closed gripper or explicit robot selection")
            return
        i = int(closed[0] if self.override is None else self.override)
        if i not in (0, 1) or i not in closed:
            self.fail("Selected gripper is not commanded closed after restoration")
            return
        self.robot = i
        pose, local, mid, ctl = self.measure(obs)
        self.pose0 = pose.copy()
        self.up0 = rotation_wxyz(pose[3:])[:, 2]
        self.local0 = local.copy()
        self.mid0 = mid.copy()
        self.ctl0 = ctl.copy()
        self.result = {"robot": i, "initial_midpoint_world_m": mid.tolist(),
                       "requested_lift_m": self.lift,
                       "requested_hold_s": self.hold_steps / 20.,
                       "initial_evidence": self.evidence(obs)}
        self.phase = "inspect"

    def guard(self, obs):
        pose, local, mid, ctl = self.measure(obs)
        delta = pose[:3] - self.pose0[:3]
        tilt = float(np.degrees(np.arccos(np.clip(
            rotation_wxyz(pose[3:])[:, 2] @ self.up0, -1., 1.))))
        if abs(delta[2]) > .012 or np.linalg.norm(delta[:2]) > .035 or tilt > 3.:
            self.fail("Unexpected base movement during vertical retention test")
        elif np.max(np.abs(ctl[1:5] - self.ctl0[1:5])) > .015:
            self.fail("Arm or wrist target changed unexpectedly")
        elif not self.closed(obs, self.robot):
            self.fail("Gripper close command lost")
        return self.phase != "failure"

    def retained(self, obs):
        return self.evidence(obs)["near_gripper_pixels"] >= 25

    def status(self, obs):
        if self.phase == "init":
            self.initialize(obs)
        if self.phase == "success":
            if not self.guard(obs):
                return "failure"
            _, _, mid, _ = self.measure(obs)
            if not self.retained(obs) or abs(mid[2] - self.mid0[2] - self.lift) >= .015:
                self.fail("Retention evidence or lift height lost during settling")
        return self.phase if self.phase in ("success", "failure") else "running"

    def __call__(self, obs):
        a = np.zeros((2, 9), dtype=np.float32)
        if self.status(obs) != "running" or not self.guard(obs):
            return a
        i = self.robot
        a[i, 8] = 1.
        _, local, mid, ctl = self.measure(obs)
        self.n += 1
        actual = float(mid[2] - self.mid0[2])
        pending = float(ctl[0] - self.ctl0[0] - (local[2] - self.local0[2]))
        err = self.lift - actual
        visible = self.retained(obs)
        if self.phase == "inspect":
            if self.stable.update(visible):
                self.phase = "lift"
                self.n = 0
                self.stable = Stable(10)
            elif self.n >= 40:
                self.fail("No sustained near-gripper fabric evidence after restoration")
        elif self.phase == "lift":
            if self.loss.update(not visible):
                self.fail("Visual retention evidence lost during lift; slip or occlusion")
            elif abs(pending) > .035 or actual > self.lift + .025:
                self.fail("Lift tracking or travel budget exceeded")
            elif self.stable.update(abs(err) < .012 and abs(pending) < .012):
                self.phase = "hold"
                self.n = 0
                self.loss = Stable(20)
            elif self.n >= 240:
                self.fail("Lift did not converge; possible actuator travel limit")
            else:
                a[i, 3] = max(0., bounded_position(err, pending, 1.54, .06, 4.))
        elif self.phase == "hold":
            if self.loss.update(not visible):
                self.fail("Visual retention evidence lost during hold; slip or occlusion")
            elif self.hold.update(visible and abs(err) < .015 and abs(pending) < .015):
                self.phase = "success"
            elif self.n >= self.hold_steps + 80:
                self.fail("Could not sustain height and visual retention evidence")
        return a

    def diagnostics(self, obs):
        out = {**self.result, "phase": self.phase}
        if self.robot is not None:
            pose, local, mid, ctl = self.measure(obs)
            out.update(self.evidence(obs), tip_midpoint_world_m=mid.tolist(),
                       measured_lift_m=float(mid[2] - self.mid0[2]),
                       lift_target_m=float(ctl[0]),
                       lift_tracking_error_m=float(ctl[0] - self.ctl0[0] - (local[2] - self.local0[2])),
                       base_displacement_m=(pose[:3] - self.pose0[:3]).tolist(),
                       hold_consecutive_steps=self.hold.count)
        return out


def make_controller(params):
    return GraspRetention(params)
