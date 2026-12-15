"""Simulation-only checkpoint experiment; no perception or route planning.

Robot 1 releases; robot 0 drives in its own forward direction. Observe
physical progress, lower once on stall, retry, then stop on second stall.
"""
from collections import deque
import numpy as np
from geometry import rotation_wxyz
from controller import bounded_position

class ForwardLowerRetry:
    def __init__(self,params):
        self.mover=int(params.get("forward_robot",0))
        if self.mover not in (0,1): raise ValueError("Invalid forward robot")
        self.release=1-self.mover
        self.speed=float(params.get("forward_command",.5))
        self.stall_distance=float(params.get("forward_stall_distance_m",.025))
        self.window=1.
        if not 0<self.speed<=1 or not 0<self.stall_distance<=.1:
            raise ValueError("Invalid motion parameters")
        self.reset()

    def reset(self):
        self.phase="init"
        self.total=0
        self.n=0
        self.samples=deque()
        self.events=[]
        self.progress=[]
        self.reason=None
        self.lower_goal=None
        self.lower_start=None
        self.initial_xy=None
        self.forward=None
        self.phase_start=0.
        self.attempt_start=None

    def change(self,phase,obs):
        self.phase=phase; self.n=0
        self.phase_start=float(obs["simulation_time_s"])
        self.samples.clear()
        self.events.append(dict(step=self.total,phase=phase,time_s=self.phase_start))

    def stop(self,obs,reason):
        self.reason=reason
        self.change("complete",obs)

    def status(self,obs):
        if self.phase=="init":
            pose=np.asarray(obs["base_pose_world"],float)[self.mover]
            self.initial_xy=pose[:2].copy()
            self.forward=rotation_wxyz(pose[3:])[:2,0].copy()
            self.forward/=np.linalg.norm(self.forward)
            if not bool(np.asarray(obs["gripper_close_command"]).reshape(2)[self.mover]):
                self.stop(obs,"Advancing gripper not closed at start")
            else:
                self.change("release",obs)
        return "unverified" if self.phase=="complete" else "running"

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        i=self.mover
        t=float(obs["simulation_time_s"])
        pose=np.asarray(obs["base_pose_world"],float)
        q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float)
        closed=np.asarray(obs["gripper_close_command"],bool).reshape(2)
        a[self.release,8]=-1.
        if not closed[i]:
            self.stop(obs,"Retained gripper opened"); return np.zeros_like(a)
        if self.phase=="release":
            if not closed[self.release] and t-self.phase_start>=.5:
                self.change("forward",obs)
                self.attempt_start=pose[i,:2].copy()
            elif t-self.phase_start>=3.:
                self.stop(obs,"Release intent not accepted"); return np.zeros_like(a)
            return a
        if self.phase=="pause_before_lower":
            if t-self.phase_start>=.5:
                self.lower_start=float(q[i,3])
                self.lower_goal=self.lower_start-.20
                self.change("lower",obs)
            return a
        if self.phase=="lower":
            height=float(q[i,3])
            a[i,3]=bounded_position(self.lower_goal-height,ctl[i,0]-height,1.54,.20,5.)
            if self.n%5==0:
                self.progress.append(dict(step=self.total,phase=self.phase,
                    lowered_m=float(self.lower_start-height),target_m=self.lower_goal))
            # If the lift hits a limit, retry with whatever lowering was achieved.
            if height-self.lower_goal<=.005 or t-self.phase_start>=5.:
                self.events.append(dict(step=self.total,event="lower_finished",
                    lowered_m=float(self.lower_start-height)))
                self.change("retry",obs)
                self.attempt_start=pose[i,:2].copy()
                a[i,3]=0.
            return a
        if self.phase in ("forward","retry"):
            # Pure native forward command: no strafe, yaw, arm or wrist corrections.
            pos=float((pose[i,:2]-self.initial_xy)@self.forward)
            self.samples.append((t,pos))
            while len(self.samples)>1 and self.samples[1][0]<=t-self.window+1e-6:
                self.samples.popleft()
            elapsed=t-self.samples[0][0]
            delta=pos-self.samples[0][1]
            if self.n%5==0:
                self.progress.append(dict(step=self.total,phase=self.phase,forward_m=pos,
                    window_s=float(elapsed),window_progress_m=float(delta),
                    admitted_forward_m_s=float(ctl[i,6])))
            if elapsed>=self.window-1e-5 and delta<self.stall_distance:
                self.events.append(dict(step=self.total,event="stall",phase=self.phase,
                    window_s=float(elapsed),forward_progress_m=float(delta)))
                if self.phase=="forward":
                    self.change("pause_before_lower",obs)
                else:
                    self.stop(obs,"Second forward stall after lowering")
                return a
            if t-self.phase_start>=10.:
                self.stop(obs,"Forward motion budget reached without stall")
                return np.zeros_like(a)
            a[i,0]=self.speed
            return a
        return a

    def diagnostics(self,obs):
        pose=np.asarray(obs["base_pose_world"],float)
        q=np.asarray(obs["joint_position"],float)
        return dict(phase=self.phase,steps=self.total,mover=self.mover,released=self.release,
            reason=self.reason,forward_command=self.speed,stall_window_s=self.window,
            stall_distance_m=self.stall_distance,requested_lower_m=.20,
            achieved_lower_m=None if self.lower_start is None else float(self.lower_start-q[self.mover,3]),
            forward_m=None if self.initial_xy is None else float((pose[self.mover,:2]-self.initial_xy)@self.forward),
            gripper_close_command=np.asarray(obs["gripper_close_command"],bool).reshape(2).tolist(),
            transitions=self.events,progress_log=self.progress,
            limitation="Open-loop simulator motion probe; no software collision veto, no verified grasp or dressing score")

def make_controller(params):
    return ForwardLowerRetry(params)
