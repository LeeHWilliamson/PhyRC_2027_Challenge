"""Local pre-grasp geometry and actuator calibration experiment.

Uses only public observations and static robot camera calibration. Raises
the gripper above a visually estimated cloth point and probes arm extension.
Does not rotate or translate the base, touch the cloth, or close the gripper.
"""
import numpy as np
from geometry import rotation_wxyz, base_to_world
from perception import blue_mask, best_head_detection
from controller import bounded_position, Stable

def cloth_target(obs, robot, matrix):
    i = robot+3
    z = np.asarray(obs["depth"][i])[...,0]
    valid = blue_mask(obs["rgb"][i]) & obs["depth_valid"][i,...,0] & np.isfinite(z) & (z>0)
    v,u = np.nonzero(valid)
    if len(u)<100:
        raise ValueError("Not enough valid cloth pixels for localization")
    h,w = z.shape
    f = w/(2*np.tan(np.deg2rad(35)))
    depth = z[v,u]
    optical = np.stack(((u-w/2)*depth/f,(v-h/2)*depth/f,depth),axis=1)
    base = optical @ matrix[:3,:3].T + matrix[:3,3]
    # Pick a real visible surface point from the near-side portion, rather
    # than combining independently computed median pixel and depth values.
    distance = np.linalg.norm(base[:,:2],axis=1)
    near = base[distance<=np.quantile(distance,.25)]
    center = np.median(near,axis=0)
    point = near[np.argmin(np.linalg.norm(near-center,axis=1))]
    return point, {"cloth_points":len(base), "cloth_z_quantiles_m":np.quantile(base[:,2],[.1,.5,.9]).tolist(),
                   "target_base_m":point.tolist()}

class PregraspProbe:
    def __init__(self, params):
        self.matrix=np.asarray(params["head_base_from_optical"],dtype=float)
        if self.matrix.shape!=(4,4) or not np.isfinite(self.matrix).all() or not np.allclose(self.matrix[:3,:3].T@self.matrix[:3,:3],np.eye(3),atol=1e-4):
            raise ValueError("Expected rigid static head calibration")
        self.robot_override=params.get("robot")
        self.clearance=float(params.get("clearance_m",.15))
        self.extension=float(params.get("extension_m",.08))
        if not .10<=self.clearance<=.25 or not .03<=self.extension<=.10:
            raise ValueError("Unsafe probe parameters")
        self.reset()

    def reset(self):
        self.phase="init"
        self.robot=None
        self.result={}
        self.stable=Stable(10)
        self.origin=None
        self.extension_start=None

    def initialize(self,obs):
        d=best_head_detection(obs,min_pixels=100)
        if d is None:
            self.phase="failure"
            self.result={"reason":"No garment in head camera"}
            return
        self.robot=int(d["robot"] if self.robot_override is None else self.robot_override)
        if self.robot not in (0,1):
            raise ValueError("Invalid robot")
        i=self.robot
        try:
            point, stats=cloth_target(obs,i,self.matrix)
        except ValueError as exc:
            self.phase="failure"
            self.result={"reason":str(exc)}
            return
        self.target_world=base_to_world(point,obs["base_pose_world"][i])
        self.result={**stats,"robot":i,"target_world_m":self.target_world.tolist()}
        self.origin=np.asarray(obs["grasp_pose_base"][i,:3],dtype=float).copy()
        self.lift_start=float(obs["controller_target"][i,0])
        self.lift_delta=float(point[2]+self.clearance-self.origin[2])
        self.result["desired_lift_delta_m"]=self.lift_delta
        # Broad plausibility check, not a known table position.
        if not .20<point[2]<1.25 or not 0<self.lift_delta<1.0:
            self.phase="failure"
            self.result["reason"]="Implausible target height or requested lift"
            return
        self.phase="raise"

    def status(self,obs):
        if self.phase=="init":
            self.initialize(obs)
        return self.phase if self.phase in ("success","failure") else "running"

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running":
            return a
        i=self.robot
        g=np.asarray(obs["grasp_pose_base"][i,:3],dtype=float)
        ctl=np.asarray(obs["controller_target"][i],dtype=float)
        if self.phase=="raise":
            actual=g[2]-self.origin[2]
            requested=ctl[0]-self.lift_start
            err=self.lift_delta-actual
            a[i,3]=bounded_position(err,requested-actual,1.54,.20,4.)
            if self.stable.update(abs(err)<.012 and abs(requested-actual)<.012):
                self.phase="extend"
                self.extension_start=g.copy()
                self.arm_start=ctl[1]
                self.stable=Stable(10)
                a[:]=0
        elif self.phase=="extend":
            requested=ctl[1]-self.arm_start
            displacement=g-self.extension_start
            actual=float(np.linalg.norm(displacement[:2]))
            a[i,4]=bounded_position(self.extension-actual,requested-actual,1.21,.10,4.)
            if self.stable.update(abs(actual-self.extension)<.012 and abs(requested-actual)<.012):
                if actual<.03 or abs(displacement[2])>.025:
                    self.phase="failure"
                    self.result["reason"]="Unexpected extension motion"
                else:
                    self.phase="success"
                    self.result["extension_displacement_base_m"]=displacement.tolist()
                    self.result["extension_direction_base_xy"]=(displacement[:2]/actual).tolist()
                a[:]=0
        return a

    def diagnostics(self,obs):
        out={**self.result,"phase":self.phase}
        if self.robot is not None:
            out["grasp_base_m"]=np.asarray(obs["grasp_pose_base"][self.robot,:3]).tolist()
        if self.extension_start is not None:
            out["extension_delta_m"]=(np.asarray(obs["grasp_pose_base"][self.robot,:3])-self.extension_start).tolist()
        return out

def make_controller(params):
    return PregraspProbe(params)
