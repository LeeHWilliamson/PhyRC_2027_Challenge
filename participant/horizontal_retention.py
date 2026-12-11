"""Local straight reverse transport test, using public observations only.

Not a collision-avoidance policy. Use a checkpoint with a clear reverse path.
Visual retention is a proxy for attachment, not ground truth.
"""
import numpy as np
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle
from grasp_retention import GraspRetention
from controller import Stable


class HorizontalRetention(GraspRetention):
    def __init__(self, params):
        super().__init__(params)
        self.distance = float(params.get("reverse_distance_m", .30))
        if not .10 <= self.distance <= .40:
            raise ValueError("Invalid reverse distance")

    def initialize(self, obs):
        super().initialize(obs)
        if self.phase == "failure":
            return
        forward = rotation_wxyz(self.pose0[3:])[:2, 0]
        self.forward = forward / np.linalg.norm(forward)
        self.left = np.array([-self.forward[1], self.forward[0]])
        self.yaw0 = yaw_from_pose(self.pose0)
        self.result.pop("requested_lift_m", None)
        self.result["requested_reverse_m"] = self.distance

    def travel(self, obs):
        pose, _, _, _ = self.measure(obs)
        delta = pose[:2] - self.pose0[:2]
        speed = float(np.linalg.norm(obs["base_twist_world"][self.robot, :3]))
        return float(-delta @ self.forward), float(delta @ self.left), speed

    def guard(self, obs):
        pose, local, mid, ctl = self.measure(obs)
        traveled, lateral, _ = self.travel(obs)
        tilt = float(np.degrees(np.arccos(np.clip(
            rotation_wxyz(pose[3:])[:, 2] @ self.up0, -1., 1.))))
        yaw_error = abs(wrap_angle(yaw_from_pose(pose) - self.yaw0))
        if (abs(pose[2] - self.pose0[2]) > .012 or tilt > 3.
                or abs(lateral) > .035 or yaw_error > np.deg2rad(5.)
                or traveled > self.distance + .035 or traveled < -.025):
            self.fail("Base departed straight reverse travel budget")
        elif np.max(np.abs(ctl[:5] - self.ctl0[:5])) > .015:
            self.fail("Lift, arm or wrist target changed unexpectedly")
        elif abs(mid[2] - self.mid0[2]) > .025 or np.linalg.norm(local - self.local0) > .035:
            self.fail("Unexpected gripper motion relative to base")
        elif not self.closed(obs, self.robot):
            self.fail("Gripper close command lost")
        return self.phase != "failure"

    def status(self, obs):
        if self.phase == "init":
            self.initialize(obs)
        if self.phase == "success":
            if not self.guard(obs):
                return "failure"
            traveled, _, speed = self.travel(obs)
            if not self.retained(obs) or abs(traveled - self.distance) >= .02 or speed >= .02:
                self.fail("Retention evidence or final position lost during settling")
        return self.phase if self.phase in ("success", "failure") else "running"

    def __call__(self, obs):
        a = np.zeros((2, 9), dtype=np.float32)
        if self.status(obs) != "running" or not self.guard(obs):
            return a
        i = self.robot
        a[i, 8] = 1.
        self.n += 1
        traveled, lateral, speed = self.travel(obs)
        err = self.distance - traveled
        visible = self.retained(obs)
        settled = abs(err) < .015 and speed < .012
        if self.phase == "inspect":
            if self.stable.update(visible and speed < .012):
                self.phase = "reverse"
                self.n = 0
                self.stable = Stable(10)
            elif self.n >= 40:
                self.fail("No sustained fabric evidence or settled base after restoration")
        elif self.phase == "reverse":
            if self.loss.update(not visible):
                self.fail("Visual retention evidence lost during transport; slip or occlusion")
            elif self.stable.update(settled):
                self.phase = "hold"
                self.n = 0
                self.loss = Stable(20)
            elif self.n >= 300:
                self.fail("Reverse motion did not converge")
            elif err > .008 and visible:
                # Negative base-forward command; slow down near the goal.
                a[i, 0] = -float(np.clip(1.5 * err / .616, 0., .12))
        elif self.phase == "hold":
            if self.loss.update(not visible):
                self.fail("Visual retention evidence lost during hold; slip or occlusion")
            elif self.hold.update(visible and settled):
                self.phase = "success"
            elif self.n >= self.hold_steps + 80:
                self.fail("Could not sustain final position and retention evidence")
        return a

    def diagnostics(self, obs):
        out = super().diagnostics(obs)
        if self.robot is not None and hasattr(self, "forward"):
            traveled, lateral, speed = self.travel(obs)
            out.update(measured_reverse_m=traveled, lateral_drift_m=lateral,
                       base_speed_m_s=speed,
                       gripper_displacement_world_m=(self.measure(obs)[2] - self.mid0).tolist())
        return out


def make_controller(params):
    return HorizontalRetention(params)
