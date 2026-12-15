"""Simulation-only forearm traversal and selective release development probe.
Public observations, normal action interface, unchanged simulator physics.
Completion is unverified shoulder placement, not an official score.
"""
from collections import deque
import numpy as np
from bilateral_insertion import BilateralInsertion
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle

class OperationFloof(BilateralInsertion):
    def __init__(self,params):
        super().__init__(params)
        self.speed=float(params.get("floof_speed_m_s",.25))
        self.stall_seconds=max(2.,float(params.get("floof_stall_seconds",2.0)))
        self.stall_distance=float(params.get("floof_stall_distance_m",.01))
        if not .03<=self.speed<=.616 or not 0<self.stall_distance<=.03:
            raise ValueError("Invalid traversal parameters")

    def reset(self):
        super().reset()
        self.samples=deque()
        self.release_robot=None
        self.release_time=None
        self.progress_log=[]
        self.low_cloth_since=[None,None]
        self.blocked_robot=None
        self.pose_warning_log=[]
        self.pose_warning_frames={"tilt":0,"yaw":0}
        self.pose_warning_active={"tilt":False,"yaw":False}

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        self.start_xy=np.asarray(obs["base_pose_world"],float)[:,:2].copy()
        self.start_time=float(obs["simulation_time_s"])
        self.result.update(stall_seconds=self.stall_seconds,stall_distance_m=self.stall_distance,
                           traversal_speed_m_s=self.speed,threading_assumed_from_development_checkpoint=True)
        self.change("traverse")

    def guard_traversal(self,obs,now):
        p=np.asarray(obs["base_pose_world"],float)
        gap=np.asarray(obs["fingertip_origin_distance"],float).reshape(2)
        closed=np.asarray(obs["gripper_close_command"],bool).reshape(2)
        _,_,counts=self.measure(obs)
        for i in (0,1):
            if i==self.release_robot: continue
            if getattr(self,"best_effort_dressing",False) and abs(gap[i]-self.gap0[i])>.025:
                self.result["retained_gap_drift_advisory"]=True
            if not closed[i] or (not getattr(self,"best_effort_dressing",False) and abs(gap[i]-self.gap0[i])>.025):
                self.fail("Retained gripper state lost"); return False
            if counts[i]<8:
                if self.low_cloth_since[i] is None: self.low_cloth_since[i]=now
                if now-self.low_cloth_since[i]>=1.:
                    if not getattr(self,"best_effort_dressing",False): self.fail("Prolonged retained cloth evidence loss"); return False
                    self.result["retained_cloth_visibility_advisory"]=True
            else: self.low_cloth_since[i]=None
        tilt=np.degrees(np.arccos(np.clip([rotation_wxyz(x[3:])[2,2] for x in p],-1.,1.)))
        yaw=np.degrees([wrap_angle(yaw_from_pose(p[i])-self.yaw0[i]) for i in (0,1)])
        for kind,values,threshold in (("tilt",tilt,float(np.degrees(np.arccos(.995)))),("yaw",yaw,8.)):
            active=bool(np.max(abs(values))>threshold)
            if active: self.pose_warning_frames[kind]+=1
            if active!=self.pose_warning_active[kind] or (active and self.total%5==0):
                self.pose_warning_log.append(dict(step=self.total,time_s=now,phase=self.phase,
                    kind=kind,active=active,values_deg=values.tolist(),threshold_deg=threshold))
            self.pose_warning_active[kind]=active
        if np.linalg.norm(p[1,:2]-p[0,:2])<.52:
            if not getattr(self,"best_effort_dressing",False): self.fail("Base proximity"); return False
            self.result["base_proximity_advisory"]=True
        return True

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="failure": return "failure"
        if self.phase=="complete": return "unverified"
        return "running"

    def traversal_velocity(self,obs,i,lateral):
        return self.speed*self.R[1,:2]-np.clip(3.*lateral[i],-.05,.05)*self.R[0,:2]

    def traversal_base_action(self,obs,i,lateral):
        p=np.asarray(obs["base_pose_world"],float)[i]
        v=self.traversal_velocity(obs,i,lateral)
        return np.r_[(rotation_wxyz(p[3:]).T@np.r_[v,0.])[:2]/.616,
                     np.clip(1.2*wrap_angle(self.yaw0[i]-yaw_from_pose(p)),-.04,.04)]

    def traversal_wrist(self,obs,i):
        return np.zeros(2,np.float32)

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        now=float(obs["simulation_time_s"])
        if not self.guard_traversal(obs,now): return a
        if self.total-self.last_map>=3: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        p=np.asarray(obs["base_pose_world"],float)
        forward=(p[:,:2]-self.start_xy)@self.R[1,:2]
        lateral=(p[:,:2]-self.start_xy)@self.R[0,:2]
        if self.phase=="settle":
            if now-self.settle_time>=1.:
                self.change("complete")
            return a
        # Hold the original sideways separation; each base can advance
        # independently. No lift, extension or wrist motion commanded.
        for i in (0,1):
            if i==self.release_robot: continue
            a[i,:3]=self.traversal_base_action(obs,i,lateral)
            a[i,5:7]=self.traversal_wrist(obs,i)
        a=np.clip(a,-1.,1.)
        # Only count time when a forward command was actually issued.
        if self.phase=="traverse":
            self.samples.append((now,forward.copy()))
            while len(self.samples)>1 and self.samples[1][0]<=now-self.stall_seconds:
                self.samples.popleft()
            elapsed=now-self.samples[0][0]
            delta=forward-self.samples[0][1]
            if self.n%5==0:
                self.progress_log.append(dict(step=self.total,time_s=now,forward_m=forward.tolist(),
                    window_s=elapsed,window_progress_m=delta.tolist()))
            if elapsed>=self.stall_seconds and np.all(abs(delta)<self.stall_distance):
                self.release_robot=int(np.argmin(delta))
                self.release_time=now
                self.result["release_trigger"]=dict(time_s=now,window_s=elapsed,progress_m=delta.tolist(),
                    forward_m=forward.tolist(),robot=self.release_robot)
                self.change("release_pull")
                a[self.release_robot]=0.
                a[self.release_robot,8]=-1.
            elif now-self.start_time>=20.:
                self.fail("Traversal time limit without bilateral physical stagnation"); return np.zeros_like(a)
        if self.phase=="release_pull":
            a[self.release_robot]=0.
            a[self.release_robot,8]=-1.
            if now-self.release_time>=2.:
                if bool(np.asarray(obs["gripper_close_command"]).reshape(2)[self.release_robot]):
                    self.fail("Selective release command not accepted"); return np.zeros_like(a)
                self.settle_time=now
                self.change("settle")
                return np.zeros_like(a)
        # Keep existing articulated collision checks. A software veto is
        # NOT counted as physical stagnation and cannot trigger release.
        if not self.sweep(obs,a):
            self.refresh(obs)
            if not self.sweep(obs,a):
                self.fail("Predicted rigid obstruction; physical stagnation not established")
                return np.zeros_like(a)
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out.update(progress_log=self.progress_log,release_robot=self.release_robot,
                   shoulder_placement_verified=False,pose_warning_log=self.pose_warning_log,
                   pose_warning_frames=self.pose_warning_frames)
        if hasattr(self,"start_xy"):
            out["traversal_forward_m"]=((np.asarray(obs["base_pose_world"])[:,:2]-self.start_xy)@self.R[1,:2]).tolist()
        return out

def make_controller(params):
    return OperationFloof(params)
