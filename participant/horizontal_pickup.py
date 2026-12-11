"""Local pickup experiment from the proven horizontal hover checkpoint.

Avoid the large reach loss caused by -90 degree pitch. Keep the base,
arm and wrist targets fixed; lower, close and lift using public feedback.
This is a feasibility test, not yet a dressing grasp strategy.
"""
import numpy as np
from geometry import rotation_wxyz
from controller import bounded_position
from pickup_policy import Pickup, cloud


class HorizontalPickup(Pickup):
    def initialize(self, obs):
        super().initialize(obs)
        if self.phase == "failure":
            return
        pose,g,tips,mid,ctl = self.measure(obs)
        p = cloud(obs,self.robot,self.matrix)
        # Preserve the existing horizontal wrist configuration and align the
        # target with the observed fingertip midpoint instead of moving base.
        nearby = p[np.linalg.norm(p[:,:2]-mid[:2],axis=1)<.045]
        if len(nearby)<10:
            self.fail("Insufficient visible fabric near projected fingertip midpoint")
            return
        self.surface = float(np.median(nearby[:,2]))
        self.target = np.array([mid[0],mid[1],self.surface])
        self.base_pose0 = pose.copy()
        self.up0 = rotation_wxyz(pose[3:])[:,2]
        self.fixed_ctl = ctl.copy()
        self.result.update(target_world_m=self.target.tolist(),
                           initial_tip_midpoint_world_m=mid.tolist(),
                           initial_fingertip_height_difference_m=float(abs(tips[0,2]-tips[1,2])),
                           strategy="horizontal wrist, vertical lift only")
        if abs(tips[0,2]-tips[1,2])>.025:
            self.fail("Fingertips are not approximately level")
            return
        self.begin_position(obs)
        self.change("descend")

    def lift_command(self, obs, a, mid_z, goal, limit):
        i=self.robot
        ctl=np.asarray(obs["controller_target"][i],dtype=float)
        local=np.asarray(obs["grasp_pose_base"][i,:3],dtype=float)
        actual=local[2]-self.ref_local[2]
        pending=ctl[0]-self.ref_ctl[0]-actual
        err=goal-mid_z
        a[i,3]=bounded_position(err,pending,1.54,limit,4.)
        return float(err),float(pending)

    def __call__(self, obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running":
            return a
        i=self.robot
        pose,g,tips,mid,ctl=self.measure(obs)
        self.n+=1
        base_delta=pose[:3]-self.base_pose0[:3]
        tilt=float(np.arccos(np.clip(rotation_wxyz(pose[3:])[:,2]@self.up0,-1,1)))
        if abs(base_delta[2])>.012 or np.linalg.norm(base_delta[:2])>.035 or tilt>np.deg2rad(3):
            self.fail("Unexpected base displacement or tilt; possible collision")
            return a
        if np.max(np.abs(ctl[1:5]-self.fixed_ctl[1:5]))>.012:
            self.fail("Arm or wrist target changed unexpectedly")
            return a
        if self.phase=="descend":
            if tips[:,2].min()<self.surface-.012:
                self.fail("Fingertip origin passed estimated surface")
                return a
            err,pending=self.lift_command(obs,a,mid[2],self.surface+self.contact,.035)
            if abs(pending)>.025:
                a[:]=0
                self.fail("Excessive lift tracking error during descent")
                return a
            if self.stable.update(abs(err)<.005 and abs(pending)<.006):
                self.result["contact_tip_midpoint_world_m"]=mid.tolist()
                self.change("close")
                a[:]=0
        elif self.phase=="close":
            a[i,8]=1.
            if self.n>=20:
                self.begin_position(obs)
                self.lift_goal=float(mid[2]+self.lift)
                self.change("lift")
        elif self.phase=="lift":
            err,pending=self.lift_command(obs,a,mid[2],self.lift_goal,.10)
            a[i,8]=1.
            if self.stable.update(abs(err)<.015 and abs(pending)<.015):
                self.change("verify")
                a[:]=0
        elif self.phase=="verify":
            if self.stable.update(self.evidence(obs)["elevated_near_gripper_pixels"]>=25):
                self.change("success")
            elif self.n>=40:
                self.fail("No sufficient visible elevated cloth near gripper")
        elif self.phase=="success":
            self.fail("Visual pickup evidence lost")
        if self.phase not in ("success","failure") and self.n>200:
            self.fail("Stage did not converge")
            a[:]=0
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        if hasattr(self,"base_pose0"):
            pose,g,tips,mid,ctl=self.measure(obs)
            out["base_displacement_m"]=(pose[:3]-self.base_pose0[:3]).tolist()
            out["base_tilt_change_deg"]=float(np.degrees(np.arccos(np.clip(rotation_wxyz(pose[3:])[:,2]@self.up0,-1,1))))
        return out


def make_controller(params):
    return HorizontalPickup(params)
