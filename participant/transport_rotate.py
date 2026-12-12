"""Continuous bilateral translation followed by coordinated rotation.
Development waypoints are supplied externally. No private scene data is read.
"""
import numpy as np
from translate_garment import TranslateGarment
from rotate_garment import RotateGarment

class TransportRotate:
    def __init__(self,params):
        self.params=dict(params)
        self.start=str(params.get("start_stage","translate"))
        if self.start not in ("translate","rotate"):
            raise ValueError("start_stage must be translate or rotate")
        self.reset()

    def reset(self):
        self.stage=self.start
        self.child=self.make_child()
        self.child.reset()
        self.history=[]
        self.terminal=None
        self.steps=0
        self.phase=self.stage

    def make_child(self):
        return (TranslateGarment if self.stage=="translate" else RotateGarment)(self.params)

    def status(self,obs):
        if self.terminal=="success" and self.child.status(obs)!="success":
            self.terminal="failure"
            self.phase="failure"
        return self.terminal or "running"

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        a[:,8]=1.
        if self.status(obs)!="running": return a
        state=self.child.status(obs)
        if state=="success":
            self.history.append({"stage":self.stage,"steps":self.steps,
                                 "diagnostics":self.child.diagnostics(obs)})
            if self.stage=="rotate":
                self.terminal="success"
                self.phase="success"
                return a
            # Re-anchor rotation to the measured post-translation grasp geometry.
            # No neutral settling or checkpoint restore between stages.
            self.stage="rotate"
            self.child=self.make_child()
            self.child.reset()
            self.steps=0
            state=self.child.status(obs)
        if state=="failure":
            self.terminal="failure"
            self.phase="failure"
            return a
        self.steps+=1
        a=self.child(obs)
        self.phase=self.stage+"_"+self.child.phase
        return a

    def diagnostics(self,obs):
        return {"phase":self.phase,"stage":self.stage,"stage_steps":self.steps,
                "completed_stages":self.history,"child":self.child.diagnostics(obs)}

def make_controller(params):
    return TransportRotate(params)
