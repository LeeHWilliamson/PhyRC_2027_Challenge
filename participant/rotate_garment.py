"""Rotate a bilateral grasp formation about its measured center.
Only public observations. Keep wrist/arm targets and both grasp commands.
A rotation of the grasp pair is not proof of garment opening orientation.
"""
import numpy as np
from level_expand import LevelExpand
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle
from controller import Stable, bounded_position

def rot(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])

class RotateGarment(LevelExpand):
    def __init__(self,params):
        self.rotation_angle=np.deg2rad(float(params.get("rotation_deg",30.)))
        self.stall_steps=int(20*float(params.get("stall_s",5.)))
        if not 5<=abs(np.degrees(self.rotation_angle))<=180.000001 or not 20<=self.stall_steps<=400:
            raise ValueError("Invalid rotation or stall timeout")
        super().__init__(params)

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        self.width=self.horizontal0
        self.z=float(self.m0[:,2].mean())
        self.yaw0=np.array([yaw_from_pose(p) for p in self.pose0])
        self.theta=0.
        self.rotation_ramp=max(self.ramp,abs(np.degrees(self.rotation_angle))/3.75)
        radius=float(np.max(np.linalg.norm(self.pose0[:,:2]-self.center,axis=1)))
        self.rotation_travel_limit=max(.65,2*radius*np.sin(abs(self.rotation_angle)/2)+.12)
        self.best=0.
        self.last_progress=0
        self.result.update(target_horizontal_span_m=self.width,target_height_m=self.z,
                           requested_rotation_deg=float(np.degrees(self.rotation_angle)),
                           initial_base_yaw_deg=np.degrees(self.yaw0).tolist(),
                           rotation_ramp_s=self.rotation_ramp,base_displacement_limit_m=self.rotation_travel_limit)
        self.change("rotate")

    def targets(self,theta):
        goals=self.m0.copy()
        goals[:,:2]=self.center+(self.m0[:,:2]-self.center)@rot(theta).T
        goals[:,2]=self.z
        return goals,self.yaw0+theta

    def actual_angle(self,m):
        d=m[1,:2]-m[0,:2]
        return self.unwrap_near_reference(np.arctan2(d[1],d[0])-np.arctan2(self.axis[1],self.axis[0]))

    def unwrap_near_reference(self,angle):
        return float(self.theta+wrap_angle(angle-self.theta))

    def yaw_error(self,obs,theta):
        return np.array([wrap_angle(self.yaw0[i]+theta-yaw_from_pose(obs["base_pose_world"][i])) for i in (0,1)])

    def valid(self,obs,m,c):
        goals,_=self.targets(self.rotation_angle)
        return (super().valid(obs,m,c)
                and np.max(np.linalg.norm(m-goals,axis=1))<.025
                and abs(wrap_angle(self.actual_angle(m)-self.rotation_angle))<np.deg2rad(4)
                and np.max(abs(self.yaw_error(obs,self.rotation_angle)))<np.deg2rad(4)
                and np.max(abs(obs["controller_target"][:,1:5]-self.ctl0[:,1:5]))<.02)

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        a[:,8]=1.
        m,c=self.pair(obs)
        poses=np.asarray(obs["base_pose_world"])
        ctl=np.asarray(obs["controller_target"])
        local=np.mean(obs["fingertip_position_base"],axis=1)
        self.n+=1
        span=np.linalg.norm(m[1,:2]-m[0,:2])
        guards=[
            (not all(self.closed(obs,i) for i in (0,1)),"Gripper command lost"),
            (self.loss.update(min(c)<18),"Bilateral visual evidence lost"),
            (abs(span-self.width)>.075,"Excessive span change"),
            (np.linalg.norm(m[:,:2].mean(axis=0)-self.center)>.085,"Excessive center drift"),
            (np.max(np.linalg.norm(poses[:,:2]-self.pose0[:,:2],axis=1))>self.rotation_travel_limit,"Base travel limit"),
            (np.linalg.norm(poses[1,:2]-poses[0,:2])<.48,"Base proximity limit"),
            (np.max(abs(poses[:,2]-self.pose0[:,2]))>.025 or any(rotation_wxyz(p[3:])[2,2]<.995 for p in poses),"Base tilt or height guard"),
            (np.max(abs(ctl[:,1:5]-self.ctl0[:,1:5]))>.02,"Arm or wrist target changed")]
        for bad,reason in guards:
            if bad:
                self.fail(reason)
                a[:,:8]=0
                return a
        if self.phase=="rotate":
            goals,_=self.targets(self.theta)
            tracking=float(np.max(np.linalg.norm(m[:,:2]-goals[:,:2],axis=1)))
            yaw_tracking=float(np.max(abs(self.yaw_error(obs,self.theta))))
            # Advance a shared reference only while BOTH robots track it.
            # Keep yaw correction enabled even if translation lags.
            if tracking<.035 and yaw_tracking<np.deg2rad(7):
                increment=abs(self.rotation_angle)/(20*self.rotation_ramp)
                self.theta=np.sign(self.rotation_angle)*min(abs(self.rotation_angle),abs(self.theta)+increment)
        else:
            self.theta=self.rotation_angle
        goals,yaws=self.targets(self.theta)
        for i in (0,1):
            r=rotation_wxyz(poses[i,3:])
            # Translate toward the base pose implied by target grasp position
            # and target yaw, using the measured local fingertip offset.
            dyaw=wrap_angle(yaws[i]-yaw_from_pose(poses[i]))
            current_offset=(r@local[i])[:2]
            desired_offset=rot(dyaw)@current_offset
            base_goal=goals[i,:2]-desired_offset
            base_e=r.T@np.r_[base_goal-poses[i,:2],0.]
            tip_e=r.T@(goals[i]-m[i])
            # Blend base and tip feedback to avoid lag during coordinated yaw.
            a[i,:2]=np.clip(3.5*(.65*base_e[:2]+.35*tip_e[:2]),-.12,.12)
            a[i,2]=np.clip(1.2*dyaw,-.085,.085)
            pending=ctl[i,0]-self.ctl0[i,0]-(local[i,2]-self.local0[i,2])
            a[i,3]=bounded_position(tip_e[2],pending,1.54,.09,4.)
        if self.phase=="rotate":
            # Progress is limited by the least advanced of pair and base yaws.
            sign=np.sign(self.rotation_angle)
            actual=sign*self.actual_angle(m)
            body=[sign*self.unwrap_near_reference(yaw_from_pose(poses[i])-self.yaw0[i]) for i in (0,1)]
            progress=min(actual,*body)
            if progress>self.best+np.deg2rad(.75):
                self.best=progress
                self.last_progress=self.n
            if self.stable.update(abs(self.theta-self.rotation_angle)<1e-7 and self.valid(obs,m,c)):
                self.change("hold")
                self.stable=Stable(60)
            elif self.n-self.last_progress>=self.stall_steps and not self.valid(obs,m,c):
                self.fail("Rotation stalled: no shared angular progress")
            elif self.n>int(20*(self.rotation_ramp+15)):
                self.fail("Rotation convergence timeout")
        elif self.phase=="hold":
            if self.stable.update(self.valid(obs,m,c)):
                self.change("success")
            elif self.n>160:
                self.fail("Could not actively hold rotated geometry")
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        if hasattr(self,"theta"):
            m,_=self.pair(obs)
            goals,_=self.targets(self.theta)
            out.update(reference_rotation_deg=float(np.degrees(self.theta)),
                       actual_rotation_deg=float(np.degrees(self.actual_angle(m))),
                       base_rotation_deg=[float(np.degrees(self.unwrap_near_reference(yaw_from_pose(obs["base_pose_world"][i])-self.yaw0[i]))) for i in (0,1)],
                       target_base_yaw_error_deg=np.degrees(self.yaw_error(obs,self.theta)).tolist(),
                       grasp_tracking_error_m=np.linalg.norm(m-goals,axis=1).tolist(),
                       grasp_center_drift_m=float(np.linalg.norm(m[:,:2].mean(axis=0)-self.center)),
                       world_grasp_rotation_matrices=[(rotation_wxyz(obs["base_pose_world"][i,3:])@rotation_wxyz(obs["grasp_pose_base"][i,3:])).tolist() for i in (0,1)])
        return out

def make_controller(params):
    return RotateGarment(params)
