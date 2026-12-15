"""Simulation-only probe: lift central grasp while partner holds stationary."""
import numpy as np
from controller import bounded_position

class CentralLiftProbe:
    def __init__(self,params):
        self.robot=int(params.get("lift_robot",0))
        self.distance=float(params.get("additional_lift_m",.30))
        if self.robot not in (0,1) or not 0<self.distance<=.30:
            raise ValueError("Invalid lift probe parameters")
        self.reset()

    def reset(self):
        self.result={}
        self.phase="init"
        self.start=None
        self.goal=None
        self.t0=None
        self.reason=None
        self.log=[]
        self.steps=0

    def status(self,obs):
        if self.phase=="init":
            self.start=float(obs["joint_position"][self.robot,3])
            self.goal=self.start+self.distance
            self.t0=float(obs["simulation_time_s"])
            self.phase="lift"
        return "unverified" if self.phase=="complete" else "running"

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.steps+=1
        i=self.robot
        t=float(obs["simulation_time_s"])
        h=float(obs["joint_position"][i,3])
        target=float(obs["controller_target"][i,0])
        if not np.all(np.asarray(obs["gripper_close_command"],bool)):
            self.reason="Gripper close intent lost"
            self.phase="complete"
            return a
        if self.steps%5==0:
            self.log.append(dict(step=self.steps,phase=self.phase,achieved_lift_m=h-self.start,
                measured_lift_m=h,controller_target_m=target))
        if self.phase=="lift":
            if self.goal-h<=.005 or t-self.t0>=6.:
                self.reason="Lift target reached" if self.goal-h<=.005 else "Lift budget reached"
                self.phase="hold"
                self.t0=t
            else:
                a[i,3]=bounded_position(self.goal-h,target-h,1.54,.12,3.)
        elif self.phase=="hold" and t-self.t0>=1.:
            self.phase="complete"
        return a

    def diagnostics(self,obs):
        return dict(phase=self.phase,steps=self.steps,robot=self.robot,reason=self.reason,
            requested_lift_m=self.distance,achieved_lift_m=None if self.start is None else
            float(obs["joint_position"][self.robot,3])-self.start,
            progress=self.log,limitation="Simulation-only lift probe; no software collision veto or dressing verification")

def make_controller(params):
    return CentralLiftProbe(params)
