"""Hem-relative base positioning from public RGB-D and measured base pose."""
import numpy as np
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle
from perception import best_head_detection
from hem_perception import estimate_hem
from controller import Stable


class HemAlignment:
    def __init__(self, params):
        self.matrix = np.asarray(params["head_base_from_optical"], dtype=float)
        self.override = params.get("robot")
        self.standoff = float(params.get("hem_standoff_m", .83))
        self.buffer = float(params.get("hem_turn_standoff_m", 1.05))
        self.hfov = float(params.get("horizontal_fov_deg", 70.))
        if not .75 <= self.standoff <= .95 or not self.standoff+.10 <= self.buffer <= 1.30:
            raise ValueError("Invalid hem alignment distances")
        self.reset()

    def reset(self):
        self.phase = "init"
        self.robot = None
        self.result = {}
        self.n = 0
        self.stable = Stable(12)

    def fail(self, reason):
        self.result["failed_phase"] = self.phase
        self.result["reason"] = reason
        self.phase = "failure"

    def change(self, phase):
        self.phase = phase
        self.n = 0
        self.stable = Stable(12)

    def initialize(self, obs):
        d = best_head_detection(obs, min_pixels=100)
        if d is None:
            self.fail("No visible garment")
            return
        self.robot = int(d["robot"] if self.override is None else self.override)
        i = self.robot
        if i not in (0, 1):
            raise ValueError("Invalid robot")
        try:
            hem = estimate_hem(obs, i, self.matrix, self.hfov)
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.fail(str(exc))
            return
        self.result["initial_hem"] = hem
        if not hem["confident"]:
            self.fail("Hem estimate not confident")
            return
        if bool(np.asarray(obs["gripper_close_command"][i]).item()):
            self.fail("Expected open gripper")
            return
        self.center = np.asarray(hem["center_world_m"][:2])
        self.normal = np.asarray(hem["inward_normal_world_xy"])
        self.normal /= np.linalg.norm(self.normal)
        self.tangent = np.array([-self.normal[1], self.normal[0]])
        self.goal = self.center - self.standoff*self.normal
        self.yaw_goal = float(np.arctan2(self.normal[1], self.normal[0]))
        self.pose0 = np.asarray(obs["base_pose_world"][i], dtype=float).copy()
        self.up0 = rotation_wxyz(self.pose0[3:])[:,2]
        self.ctl0 = np.asarray(obs["controller_target"][i], dtype=float).copy()
        self.result.update(robot=i, goal_world_xy_m=self.goal.tolist(),
                           goal_yaw_rad=self.yaw_goal, standoff_m=self.standoff)
        distance, lateral, yaw, speed = self.errors(obs)
        if distance < 0. or distance > 1.6 or abs(lateral) > 1.4:
            self.fail("Initial pose outside local alignment envelope")
            return
        if abs(distance-self.standoff)<.035 and abs(lateral)<.025 and abs(yaw)<np.deg2rad(3):
            self.change("verify")
        else:
            self.change("retreat")

    def errors(self, obs):
        pose = obs["base_pose_world"][self.robot]
        delta = pose[:2]-self.center
        distance = float(-delta@self.normal)
        lateral = float(delta@self.tangent)
        yaw = float(wrap_angle(self.yaw_goal-yaw_from_pose(pose)))
        speed = float(np.linalg.norm(obs["base_twist_world"][self.robot,:3]))
        return distance,lateral,yaw,speed

    def guard(self, obs):
        i=self.robot
        pose=obs["base_pose_world"][i]
        ctl=obs["controller_target"][i]
        tilt=float(np.degrees(np.arccos(np.clip(rotation_wxyz(pose[3:])[:,2]@self.up0,-1,1))))
        if abs(pose[2]-self.pose0[2])>.015 or tilt>3.:
            self.fail("Unexpected base height or tilt")
        elif np.linalg.norm(pose[:2]-self.pose0[:2])>2.2:
            self.fail("Local travel budget exceeded")
        elif np.max(np.abs(ctl[:5]-self.ctl0[:5]))>.015:
            self.fail("Manipulation target changed during alignment")
        elif np.linalg.norm(pose[:2]-obs["base_pose_world"][1-i,:2])<.48:
            self.fail("Other robot too close for local alignment")
        return self.phase!="failure"

    def translate(self, obs, a, world_delta):
        R=rotation_wxyz(obs["base_pose_world"][self.robot,3:])
        local=R.T@np.r_[world_delta,0.]
        a[self.robot,:2]=np.clip(2.*local[:2],-.20,.20)

    def verify(self, obs, settling=False):
        distance,lateral,yaw,speed=self.errors(obs)
        lateral_tol = .040 if settling else .025
        distance_tol = .050 if settling else .035
        angle_tol = 4. if settling else 3.
        if not (abs(distance-self.standoff)<distance_tol and abs(lateral)<lateral_tol
                and abs(yaw)<np.deg2rad(angle_tol) and speed<.015):
            return False
        try:
            hem=estimate_hem(obs,self.robot,self.matrix,self.hfov)
        except (ValueError,np.linalg.LinAlgError):
            return False
        self.result["final_hem"]=hem
        c=np.asarray(hem["center_world_m"][:2])
        n=np.asarray(hem["inward_normal_world_xy"])
        delta=obs["base_pose_world"][self.robot,:2]-c
        self.result["verified_lateral_error_m"] = float(delta@np.array([-n[1],n[0]]))
        self.result["verified_distance_m"] = float(-delta@n)
        return bool(hem["confident"] and hem["approach_angle_deg"]<angle_tol
                    and abs(self.result["verified_lateral_error_m"])<lateral_tol
                    and abs(self.result["verified_distance_m"]-self.standoff)<distance_tol
                    and np.linalg.norm(c-self.center)<.04)

    def status(self, obs):
        if self.phase=="init":
            self.initialize(obs)
        if self.phase=="success" and self.guard(obs) and not self.verify(obs, settling=True):
            self.result["settling_recoveries"] = self.result.get("settling_recoveries",0)+1
            if self.result["settling_recoveries"] > 3:
                self.fail("Alignment repeatedly lost during settling")
            else:
                self.change("approach")
        return self.phase if self.phase in ("success","failure") else "running"

    def __call__(self, obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running" or not self.guard(obs):
            return a
        self.n+=1
        distance,lateral,yaw,speed=self.errors(obs)
        if self.phase=="retreat":
            # Move away from hem before rotating or crossing laterally.
            if self.stable.update(distance>=self.buffer-.025 and speed<.015):
                self.change("turn")
            elif distance<self.buffer-.015:
                self.translate(obs,a,-self.normal*(self.buffer-distance))
        elif self.phase=="turn":
            if self.stable.update(abs(yaw)<np.deg2rad(2) and speed<.015):
                self.change("center")
            else:
                a[self.robot,2]=np.clip(1.2*yaw,-.18,.18)
        elif self.phase=="center":
            if self.stable.update(abs(lateral)<.012 and speed<.015):
                self.change("approach")
            else:
                self.translate(obs,a,-self.tangent*lateral-self.normal*(self.buffer-distance))
        elif self.phase=="approach":
            if self.stable.update(abs(distance-self.standoff)<.018 and abs(lateral)<.015
                                  and abs(yaw)<np.deg2rad(2) and speed<.015):
                self.change("verify")
            else:
                self.translate(obs,a,self.normal*(distance-self.standoff)-self.tangent*lateral)
                a[self.robot,2]=np.clip(1.2*yaw,-.12,.12)
        elif self.phase=="verify":
            if self.stable.update(self.verify(obs)):
                self.change("success")
        if self.phase not in ("success","failure") and self.n>600:
            self.fail("Alignment phase did not converge")
            a[:]=0
        return a

    def diagnostics(self, obs):
        out={**self.result,"phase":self.phase}
        if hasattr(self,"center") and hasattr(self,"pose0"):
            d,l,y,s=self.errors(obs)
            out.update(distance_to_hem_m=d,lateral_error_m=l,yaw_error_deg=float(np.degrees(y)),
                       base_speed_m_s=s,base_world_xy_m=obs["base_pose_world"][self.robot,:2].tolist())
        return out


def make_controller(params):
    return HemAlignment(params)
