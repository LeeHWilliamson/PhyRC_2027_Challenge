"""Continuous bilateral translation through explicit world-frame waypoints.
Public observations only. Waypoints are development commands, not autonomous
obstacle planning. Keep both grasp commands and the original wrist/arm targets.
"""
import numpy as np
from level_expand import LevelExpand
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle
from controller import Stable, bounded_position

class TranslateGarment(LevelExpand):
    def __init__(self,params):
        self.legs=np.asarray(params.get("translation_legs_world_m",[]),float)
        self.speed=float(params.get("translation_speed_m_s",.07))
        self.stall_steps=int(20*float(params.get("stall_s",5.)))
        if self.legs.ndim!=2 or self.legs.shape[1]!=2 or not 1<=len(self.legs)<=5 or not np.all(np.isfinite(self.legs)):
            raise ValueError("Supply translation_legs_world_m as a list of world XY displacement pairs")
        self.lengths=np.linalg.norm(self.legs,axis=1)
        if np.any(self.lengths<.05) or np.any(self.lengths>1.5) or not .02<=self.speed<=.15 or not 20<=self.stall_steps<=400:
            raise ValueError("Invalid leg length, speed or stall timeout")
        super().__init__(params)

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        self.width=self.horizontal0
        self.z=float(self.m0[:,2].mean())
        self.yaw0=np.array([yaw_from_pose(p) for p in self.pose0])
        self.leg=0
        self.reference=np.zeros(2)
        self.leg_start=np.zeros(2)
        self.progress=0.
        self.best=0.
        self.last_progress=0
        self.result.update(target_horizontal_span_m=self.width,target_height_m=self.z,
                           translation_legs_world_m=self.legs.tolist(),
                           completed_legs=0,initial_base_yaw_deg=np.degrees(self.yaw0).tolist())
        self.change("translate")

    def goals(self,offset):
        g=self.m0.copy()
        g[:,:2]+=offset
        g[:,2]=self.z
        return g

    def yaw_error(self,obs):
        return np.array([wrap_angle(self.yaw0[i]-yaw_from_pose(obs["base_pose_world"][i])) for i in (0,1)])

    def at(self,obs,m,c,offset):
        return (all(self.closed(obs,i) for i in (0,1)) and min(c)>=18
                and np.max(np.linalg.norm(m-self.goals(offset),axis=1))<.025
                and abs(np.linalg.norm(m[1,:2]-m[0,:2])-self.width)<.025
                and abs(m[1,2]-m[0,2])<.025
                and np.max(abs(self.yaw_error(obs)))<np.deg2rad(4)
                and np.max(np.linalg.norm(obs["base_twist_world"][:,:3],axis=1))<.025
                and np.max(abs(obs["controller_target"][:,1:5]-self.ctl0[:,1:5]))<.02)

    def valid(self,obs,m,c):
        return self.at(obs,m,c,self.legs.sum(axis=0))

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        a[:,8]=1.
        m,c=self.pair(obs)
        poses=np.asarray(obs["base_pose_world"])
        ctl=np.asarray(obs["controller_target"])
        local=np.mean(obs["fingertip_position_base"],axis=1)
        self.n+=1
        span=float(np.linalg.norm(m[1,:2]-m[0,:2]))
        tracking=np.linalg.norm(m-self.goals(self.reference),axis=1)
        guards=[
            (not all(self.closed(obs,i) for i in (0,1)),"Gripper command lost"),
            (self.loss.update(min(c)<18),"Bilateral visual evidence lost"),
            (abs(span-self.width)>.075,"Excessive span change"),
            (abs(m[1,2]-m[0,2])>.06,"Excessive height difference"),
            (max(tracking)>.12,"Excessive grasp tracking error"),
            (np.linalg.norm(poses[1,:2]-poses[0,:2])<.48,"Base proximity limit"),
            (np.max(abs(poses[:,2]-self.pose0[:,2]))>.025 or any(rotation_wxyz(p[3:])[2,2]<.995 for p in poses),"Base tilt or height guard"),
            (np.max(abs(ctl[:,1:5]-self.ctl0[:,1:5]))>.02,"Arm or wrist target changed")]
        for bad,reason in guards:
            if bad:
                self.fail(reason)
                return a
        if self.phase=="translate":
            direction=self.legs[self.leg]/self.lengths[self.leg]
            if max(tracking)<.035 and np.max(abs(self.yaw_error(obs)))<np.deg2rad(6):
                self.progress=min(self.lengths[self.leg],self.progress+self.speed/20.)
            self.reference=self.leg_start+direction*self.progress
        goals=self.goals(self.reference)
        for i in (0,1):
            r=rotation_wxyz(poses[i,3:])
            e=r.T@(goals[i]-m[i])
            a[i,:2]=np.clip(3.5*e[:2],-.12,.12)
            a[i,2]=np.clip(1.2*self.yaw_error(obs)[i],-.065,.065)
            pending=ctl[i,0]-self.ctl0[i,0]-(local[i,2]-self.local0[i,2])
            a[i,3]=bounded_position(e[2],pending,1.54,.09,4.)
        if self.phase=="translate":
            endpoint=self.leg_start+self.legs[self.leg]
            remaining=float(np.max(np.linalg.norm(m[:,:2]-self.goals(endpoint)[:,:2],axis=1)))
            progress=self.lengths[self.leg]-remaining
            if progress>self.best+.005:
                self.best=progress
                self.last_progress=self.n
            arrived=self.progress>=self.lengths[self.leg]-1e-8 and self.at(obs,m,c,endpoint)
            if self.stable.update(arrived):
                self.result["completed_legs"]=self.leg+1
                if self.leg+1==len(self.legs):
                    self.change("hold")
                    self.stable=Stable(60)
                else:
                    self.leg+=1
                    self.leg_start=endpoint.copy()
                    self.progress=0.
                    self.best=0.
                    self.last_progress=0
                    self.change("translate")
            elif self.n-self.last_progress>=self.stall_steps and not arrived:
                self.fail("Translation stalled: no shared waypoint progress")
            elif self.n>int(20*(self.lengths[self.leg]/self.speed+20)):
                self.fail("Translation leg timeout")
        elif self.phase=="hold":
            if self.stable.update(self.valid(obs,m,c)):
                self.change("success")
            elif self.n>160:
                self.fail("Could not hold translated geometry")
        if self.phase=="failure":
            a[:,:8]=0
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        if hasattr(self,"reference"):
            m,_=self.pair(obs)
            d=m[1,:2]-m[0,:2]
            out.update(leg_index=self.leg,reference_displacement_world_m=self.reference.tolist(),
                       actual_displacement_world_m=(m[:,:2].mean(axis=0)-self.center).tolist(),
                       grasp_tracking_error_m=np.linalg.norm(m-self.goals(self.reference),axis=1).tolist(),
                       base_yaw_error_deg=np.degrees(self.yaw_error(obs)).tolist(),
                       formation_yaw_change_deg=float(np.degrees(wrap_angle(np.arctan2(d[1],d[0])-np.arctan2(self.axis[1],self.axis[0])))),
                       base_positions_world_m=obs["base_pose_world"][:,:3].tolist())
        return out

def make_controller(params):
    return TranslateGarment(params)
