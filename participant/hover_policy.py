"""Position the raised gripper over an RGB-D cloth target, without contact.

Development stage: start from a successful pregrasp probe checkpoint.
Only public observations and static camera calibration enter the controller.
"""
import numpy as np
from geometry import base_to_world, world_to_base, rotation_wxyz
from pregrasp_probe import cloth_target
from perception import best_head_detection
from controller import bounded_position, Stable


class HoverController:
    def __init__(self, params):
        self.matrix = np.asarray(params["head_base_from_optical"], dtype=float)
        if self.matrix.shape != (4,4) or not np.isfinite(self.matrix).all() or not np.allclose(self.matrix[:3,:3].T @ self.matrix[:3,:3], np.eye(3), atol=1e-4):
            raise ValueError("Expected rigid static calibration")
        self.clearance = float(params.get("clearance_m", .15))
        self.max_extension = float(params.get("max_extra_extension_m", .30))
        self.max_base_travel = float(params.get("max_base_travel_m", .20))
        self.robot_override = params.get("robot")
        if not .12 <= self.clearance <= .25 or not 0 < self.max_extension <= .40 or not 0 < self.max_base_travel <= .25:
            raise ValueError("Hover parameters outside conservative probe limits")
        self.reset()

    def reset(self):
        self.phase = "init"
        self.robot = None
        self.result = {}
        self.stable = Stable(12)

    def initialize(self, obs):
        d = best_head_detection(obs, min_pixels=100)
        if d is None:
            self.fail("No cloth visible")
            return
        self.robot = int(d["robot"] if self.robot_override is None else self.robot_override)
        i = self.robot
        if i not in (0,1):
            raise ValueError("robot must be 0 or 1")
        try:
            point, stats = cloth_target(obs, i, self.matrix)
        except ValueError as exc:
            self.fail(str(exc))
            return
        pose = np.asarray(obs["base_pose_world"][i], dtype=float)
        g = np.asarray(obs["grasp_pose_base"][i,:3], dtype=float)
        ctl = np.asarray(obs["controller_target"][i], dtype=float)
        self.target = base_to_world(point, pose)
        self.hover = self.target + np.array([0.,0.,self.clearance])
        self.start_pose = pose.copy()
        self.start_grasp = g.copy()
        self.start_ctl = ctl.copy()
        local = world_to_base(self.hover, pose)
        # Prefer arm extension over base motion. Cap requested incremental
        # extension; a separate travel budget prevents chasing unreachable goals.
        self.arm_delta = float(np.clip(local[0]-g[0], 0., self.max_extension))
        self.result = {**stats, "robot": i, "target_world_m": self.target.tolist(),
                       "hover_world_m": self.hover.tolist(),
                       "planned_extra_extension_m": self.arm_delta}
        if not .20 < point[2] < 1.25 or abs(local[2]-g[2]) > .06:
            self.fail("Checkpoint is not already at the expected hover height")
            return
        if bool(np.asarray(obs["gripper_close_command"][i]).item()):
            self.fail("Expected an open gripper")
            return
        self.phase = "align"

    def fail(self, reason):
        self.phase = "failure"
        self.result["reason"] = reason

    def measure(self, obs):
        i = self.robot
        pose = np.asarray(obs["base_pose_world"][i], dtype=float)
        g = np.asarray(obs["grasp_pose_base"][i,:3], dtype=float)
        ctl = np.asarray(obs["controller_target"][i], dtype=float)
        world = base_to_world(g, pose)
        error = world_to_base(self.hover, pose)-g
        tips = np.asarray(obs["fingertip_position_base"][i],dtype=float)
        tips_world = np.array([base_to_world(t,pose) for t in tips])
        travel = float(np.linalg.norm(pose[:2]-self.start_pose[:2]))
        speed = float(np.linalg.norm(obs["base_twist_world"][i,:3]))
        return g, ctl, error, world, tips_world, travel, speed

    def within(self, obs):
        g, ctl, error, world, tips, travel, speed = self.measure(obs)
        return bool(np.linalg.norm(error[:2]) < .015 and abs(error[2]) < .015
                    and speed < .012 and abs(ctl[1]-self.start_ctl[1]-(g[0]-self.start_grasp[0])) < .015
                    and abs(ctl[0]-self.start_ctl[0]-(g[2]-self.start_grasp[2])) < .015)

    def status(self, obs):
        if self.phase == "init":
            self.initialize(obs)
        if self.phase == "success":
            # Re-evaluate the physical criteria after the runner's neutral settle.
            return "success" if self.within(obs) else "running"
        return "failure" if self.phase == "failure" else "running"

    def __call__(self, obs):
        a = np.zeros((2,9), dtype=np.float32)
        if self.status(obs) != "running":
            return a
        if self.phase == "success":
            self.phase = "fine"
            self.stable = Stable(12)
        i = self.robot
        g, ctl, err, world, tips, travel, speed = self.measure(obs)
        if travel > self.max_base_travel:
            self.fail("Base travel budget exceeded")
            return a
        if min(world[2], float(tips[:,2].min())) < self.target[2]+.06:
            self.fail("Insufficient clearance above estimated cloth surface")
            return a
        lift_actual = g[2]-self.start_grasp[2]
        lift_pending = ctl[0]-self.start_ctl[0]-lift_actual
        a[i,3] = bounded_position(err[2], lift_pending, 1.54, .06, 4.)
        arm_actual = g[0]-self.start_grasp[0]
        arm_pending = ctl[1]-self.start_ctl[1]-arm_actual
        # First align laterally with base left (+Y) then extend the arm.
        if self.phase == "align":
            a[i,1] = np.clip(2.0*err[1], -.14, .14)
            if self.stable.update(abs(err[1]) < .012 and speed < .012):
                self.phase = "extend"
                self.stable = Stable(12)
                a[:] = 0
        elif self.phase == "extend":
            a[i,4] = bounded_position(self.arm_delta-arm_actual, arm_pending, 1.21, .16, 4.)
            if self.stable.update(abs(self.arm_delta-arm_actual)<.012 and abs(arm_pending)<.012):
                self.phase = "fine"
                self.stable = Stable(12)
                a[:] = 0
        elif self.phase == "fine":
            # Use base translation only for residual horizontal error after
            # arm extension. Public action 1 is left; backend handles sign.
            a[i,0] = np.clip(2.0*err[0], -.12, .12)
            a[i,1] = np.clip(2.0*err[1], -.12, .12)
            if self.stable.update(self.within(obs)):
                self.phase = "success"
                a[:] = 0
        return a

    def diagnostics(self, obs):
        out = {**self.result, "phase": self.phase}
        if self.robot is not None and hasattr(self,"hover"):
            g, ctl, error, world, tips, travel, speed = self.measure(obs)
            out.update(grasp_base_m=g.tolist(), grasp_world_m=world.tolist(),
                       residual_base_m=error.tolist(), fingertip_world_m=tips.tolist(),
                       base_travel_m=travel, base_speed_m_s=speed,
                       actual_extra_extension_m=float(g[0]-self.start_grasp[0]),
                       arm_target_delta_m=float(ctl[1]-self.start_ctl[1]))
        return out


def make_controller(params):
    return HoverController(params)
