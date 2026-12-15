"""Central hem regrasp with a raised approach waypoint; public observations only."""
import numpy as np
from central_hem_regrasp import CentralHemRegrasp

class CentralHemOverarm(CentralHemRegrasp):
    def reset(self):
        super().reset()
        self.over_goal=None
        self.over_history=[]
        self.over_best=None
        self.over_best_step=0

    def __call__(self,obs):
        if self.phase not in ("over_raise","over_cross"):
            a=super().__call__(obs)
            if self.phase=="approach" and self.over_goal is None:
                m,_,_=self.measure(obs)
                self.over_goal=self.goal.copy()
                self.over_goal[2]=max(float(m[self.helper,2]),float(self.goal[2]),float(self.origin[2]))+.15
                self.change("over_raise")
                return np.zeros_like(a)
            return a
        a=np.zeros((2,9),np.float32)
        self.total+=1; self.n+=1
        if not bool(np.asarray(obs["gripper_close_command"]).reshape(2)[self.holder]):
            self.fail("Support grip lost"); return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        m,_,_=self.measure(obs)
        i=self.helper
        if self.phase=="over_raise":
            waypoint=m[i].copy()
            waypoint[2]=self.over_goal[2]
        else:
            waypoint=self.over_goal.copy()
        a,e=self.motion(obs,waypoint)
        if self.phase=="over_raise":
            a[i,:3]=0.; a[i,4:8]=0.
        error=float(np.linalg.norm(e))
        if self.over_best is None or error<self.over_best-.004:
            self.over_best=error; self.over_best_step=self.n
        if self.n%5==0:
            self.over_history.append(dict(step=self.total,phase=self.phase,
                waypoint_m=waypoint.tolist(),grasp_m=m[i].tolist(),error_m=error))
        if error<.025 or self.n>=120 or (self.n>=60 and self.n-self.over_best_step>=40):
            self.over_history.append(dict(step=self.total,phase=self.phase,event="waypoint_finished",error_m=error))
            if self.phase=="over_raise":
                # Cross at the actual achieved height if lift travel was limited.
                self.over_goal[2]=float(m[i,2])
                self.over_best=None; self.over_best_step=0
                self.change("over_cross")
            else:
                target=self.select(obs)
                if target is not None: self.goal=target.copy()
                self.best_error=None; self.best_step=0
                self.change("approach")
            return np.zeros_like(a)
        return self.checked(obs,a)

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out["overarm_history"]=self.over_history
        return out

def make_controller(params):
    return CentralHemOverarm(params)
