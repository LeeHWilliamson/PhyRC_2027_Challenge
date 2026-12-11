"""Local single-robot pickup trial, using public observations only.

Start from a stable hover checkpoint. Pitch is probed before committing to
a downward wrist orientation; roll is optional. No attachment state is read.
"""
import numpy as np
from geometry import base_to_world, world_to_base
from perception import blue_mask, best_head_detection
from controller import bounded_position, Stable


def cloud(obs, robot, matrix):
    i = robot + 3
    z = np.asarray(obs["depth"][i])[...,0]
    valid = blue_mask(obs["rgb"][i]) & obs["depth_valid"][i,...,0] & np.isfinite(z) & (z>0)
    v,u = np.nonzero(valid)
    h,w = z.shape
    f = w/(2*np.tan(np.deg2rad(35)))
    d = z[v,u]
    p = np.stack(((u-w/2)*d/f,(v-h/2)*d/f,d),axis=1)
    p = p @ matrix[:3,:3].T + matrix[:3,3]
    pose = obs["base_pose_world"][robot]
    from geometry import rotation_wxyz
    return p @ rotation_wxyz(pose[3:]).T + pose[:3]


class Pickup:
    def __init__(self, params):
        self.matrix = np.asarray(params["head_base_from_optical"],dtype=float)
        if self.matrix.shape != (4,4) or not np.isfinite(self.matrix).all():
            raise ValueError("Expected static camera calibration")
        self.robot_override = params.get("robot")
        self.roll = float(params.get("roll_delta_rad",0.))
        self.contact = float(params.get("contact_clearance_m",.012))
        self.lift = float(params.get("pickup_lift_m",.22))
        if not 0 <= self.contact <= .035 or not .12 <= self.lift <= .30 or abs(self.roll)>1.58:
            raise ValueError("Invalid pickup parameters")
        self.reset()

    def reset(self):
        self.phase="init"
        self.robot=None
        self.result={}
        self.stable=Stable(10)
        self.n=0

    def fail(self, reason):
        self.phase="failure"
        self.result["reason"]=reason

    def change(self, phase):
        self.phase=phase
        self.n=0
        self.stable=Stable(10)

    def measure(self, obs):
        i=self.robot
        pose=np.asarray(obs["base_pose_world"][i],dtype=float)
        g=base_to_world(obs["grasp_pose_base"][i,:3],pose)
        tips=np.array([base_to_world(t,pose) for t in obs["fingertip_position_base"][i]])
        mid=tips.mean(axis=0)
        return pose,g,tips,mid,np.asarray(obs["controller_target"][i],dtype=float)

    def initialize(self, obs):
        d=best_head_detection(obs,min_pixels=100)
        if d is None:
            self.fail("No cloth visible")
            return
        self.robot=int(d["robot"] if self.robot_override is None else self.robot_override)
        if self.robot not in (0,1):
            raise ValueError("Invalid robot")
        pose,g,tips,mid,ctl=self.measure(obs)
        p=cloud(obs,self.robot,self.matrix)
        if len(p)<100:
            self.fail("Insufficient cloth points")
            return
        nearby=p[np.linalg.norm(p[:,:2]-g[:2],axis=1)<.06]
        if len(nearby)<10:
            self.fail("No visible cloth beneath existing hover point")
            return
        self.surface=float(np.median(nearby[:,2]))
        self.target=np.array([*g[:2],self.surface])
        self.baseline_upper=float(np.quantile(p[:,2],.98))
        self.base_start=pose[:2].copy()
        self.pitch0=float(ctl[3])
        self.roll0=float(ctl[4])
        self.initial_axis=mid-g
        self.result={"robot":self.robot,"target_world_m":self.target.tolist(),
                     "baseline_upper_m":self.baseline_upper,
                     "initial_tip_axis_world_m":self.initial_axis.tolist()}
        if not .09<g[2]-self.surface<.22 or bool(np.asarray(obs["gripper_close_command"][self.robot]).item()):
            self.fail("Expected open gripper at hover height")
            return
        if np.linalg.norm(self.initial_axis)<.008:
            self.fail("Fingertip midpoint cannot establish pointing direction")
            return
        self.change("pitch_probe")

    def angle_command(self, goal, current):
        return float(np.clip(4*(goal-current)/5.5,-.10,.10))

    def status(self, obs):
        if self.phase=="init":
            self.initialize(obs)
        if self.phase=="success":
            return "success" if self.evidence(obs)["elevated_near_gripper_pixels"]>=25 else "running"
        return "failure" if self.phase=="failure" else "running"

    def evidence(self, obs):
        pose,g,tips,mid,ctl=self.measure(obs)
        p=cloud(obs,self.robot,self.matrix)
        high=p[p[:,2]>max(self.surface+.08,self.baseline_upper+.06)]
        near=high[(np.linalg.norm(high[:,:2]-mid[:2],axis=1)<.22) & (np.abs(high[:,2]-mid[2])<.20)]
        return {"elevated_pixels":int(len(high)), "elevated_near_gripper_pixels":int(len(near)),
                "cloth_upper_m":float(np.quantile(p[:,2],.98)) if len(p) else None}

    def begin_position(self,obs):
        pose,g,tips,mid,ctl=self.measure(obs)
        self.ref_g=g.copy()
        self.ref_ctl=ctl.copy()
        self.ref_local=np.asarray(obs["grasp_pose_base"][self.robot,:3],dtype=float).copy()

    def position(self,obs,a,goal,limit):
        pose,g,tips,mid,ctl=self.measure(obs)
        err=world_to_base(goal,pose)-world_to_base(mid,pose)
        local=np.asarray(obs["grasp_pose_base"][self.robot,:3],dtype=float)
        pending=ctl[:2]-self.ref_ctl[:2]-np.array([local[2]-self.ref_local[2],local[0]-self.ref_local[0]])
        i=self.robot
        a[i,3]=bounded_position(err[2],pending[0],1.54,limit,4.)
        a[i,4]=bounded_position(err[0],pending[1],1.21,.06,4.)
        a[i,1]=np.clip(2*err[1],-.07,.07)
        speed=np.linalg.norm(obs["base_twist_world"][i,:3])
        return np.linalg.norm(err)<.012 and np.linalg.norm(pending)<.012 and speed<.012

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running":
            return a
        i=self.robot
        pose,g,tips,mid,ctl=self.measure(obs)
        self.n+=1
        if np.linalg.norm(pose[:2]-self.base_start)>.12:
            self.fail("Base travel budget exceeded")
            return a
        if self.phase in ("pitch_probe","orient","align") and tips[:,2].min()<self.surface+.045:
            self.fail("Insufficient fingertip clearance during orientation")
            return a
        if self.phase=="pitch_probe":
            goal=self.pitch0+.25
            a[i,6]=self.angle_command(goal,ctl[3])
            if self.stable.update(abs(goal-ctl[3])<.015):
                axis=mid-g
                dz=float(axis[2]-self.initial_axis[2])
                self.result["pitch_probe_tip_axis_world_m"]=axis.tolist()
                if abs(dz)<.003:
                    self.fail("Pitch probe did not reveal a downward pointing direction")
                else:
                    self.pitch_goal=self.pitch0+(-1 if dz>0 else 1)*np.pi/2
                    self.result["pitch_goal_rad"]=float(self.pitch_goal)
                    self.change("orient")
                a[:]=0
        elif self.phase=="orient":
            a[i,6]=self.angle_command(self.pitch_goal,ctl[3])
            a[i,7]=self.angle_command(self.roll0+self.roll,ctl[4])
            if self.stable.update(abs(self.pitch_goal-ctl[3])<.015 and abs(self.roll0+self.roll-ctl[4])<.015):
                axis=mid-g
                norm=np.linalg.norm(axis)
                self.result["oriented_tip_axis_world_m"]=axis.tolist()
                self.result["oriented_tip_height_difference_m"]=float(abs(tips[0,2]-tips[1,2]))
                if norm<.008 or axis[2]/norm>-.65 or abs(tips[0,2]-tips[1,2])>.035:
                    self.fail("Wrist did not achieve downward, approximately level pinch geometry")
                else:
                    self.begin_position(obs)
                    self.change("align")
                a[:]=0
        elif self.phase=="align":
            goal=self.target+np.array([0.,0.,.12])
            if self.stable.update(self.position(obs,a,goal,.07)):
                self.change("descend")
                a[:]=0
        elif self.phase=="descend":
            if tips[:,2].min()<self.surface-.012:
                self.fail("Fingertip origin passed estimated surface")
                return a
            goal=self.target+np.array([0.,0.,self.contact])
            if self.stable.update(self.position(obs,a,goal,.035)):
                self.result["contact_tip_midpoint_world_m"]=mid.tolist()
                self.change("close")
                a[:]=0
        elif self.phase=="close":
            a[i,8]=1.
            if self.n>=20:
                self.begin_position(obs)
                self.lift_goal=mid[2]+self.lift
                self.change("lift")
        elif self.phase=="lift":
            # Keep the base and arm fixed while carrying cloth.
            local=np.asarray(obs["grasp_pose_base"][i,:3],dtype=float)
            pending=ctl[0]-self.ref_ctl[0]-(local[2]-self.ref_local[2])
            err=self.lift_goal-mid[2]
            a[i,3]=bounded_position(err,pending,1.54,.10,4.)
            a[i,8]=1.
            if self.stable.update(abs(err)<.015 and abs(pending)<.015):
                self.change("verify")
                a[:]=0
        elif self.phase=="verify":
            e=self.evidence(obs)
            if self.stable.update(e["elevated_near_gripper_pixels"]>=25):
                self.change("success")
            elif self.n>=40:
                self.fail("No sufficient visible elevated cloth near gripper")
        if self.phase not in ("success","failure") and self.n>200:
            self.fail("Stage did not converge")
            a[:]=0
        return a

    def diagnostics(self,obs):
        out={**self.result,"phase":self.phase}
        if self.robot is not None and hasattr(self,"surface"):
            pose,g,tips,mid,ctl=self.measure(obs)
            out.update(grasp_world_m=g.tolist(),tip_midpoint_world_m=mid.tolist(),
                       fingertips_world_m=tips.tolist(), wrist_target_rad=ctl[2:5].tolist(),
                       **self.evidence(obs))
        return out


def make_controller(params):
    return Pickup(params)
