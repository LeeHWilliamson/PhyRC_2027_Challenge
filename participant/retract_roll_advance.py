"""Simulation-only checkpoint probe: retract 10 cm, roll 90 degrees, advance.
No perception, route planning, or software collision veto; unchanged physics.
"""
import numpy as np
from forward_lower_retry_v2 import ForwardLowerRetry
from controller import bounded_position

class RetractRollAdvance(ForwardLowerRetry):
    def __init__(self,params):
        super().__init__(params)
        self.roll_delta=np.deg2rad(float(params.get("probe_roll_deg",90.)))
        self.limits=np.deg2rad(np.asarray(params.get("wrist_roll_limits_deg",[-65.,245.]),float))

    def reset(self):
        super().reset()
        self.ext_start=None
        self.ext_goal=None
        self.roll_start=None
        self.roll_goal=None

    def status(self,obs):
        if self.phase=="init":
            super().status(obs)
            if self.phase!="complete":
                q=np.asarray(obs["joint_position"],float)
                self.ext_start=float(q[self.mover,4:8].sum())
                self.ext_goal=max(0.,self.ext_start-.10)
                self.change("retract",obs)
        return "unverified" if self.phase=="complete" else "running"

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        if self.phase=="retry":
            return super().__call__(obs)
        self.total+=1; self.n+=1
        i=self.mover
        a[self.release,8]=-1.
        t=float(obs["simulation_time_s"])
        q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float)
        if not bool(np.asarray(obs["gripper_close_command"]).reshape(2)[i]):
            self.stop(obs,"Retained gripper opened"); return np.zeros_like(a)
        if self.phase=="retract":
            ext=float(q[i,4:8].sum())
            a[i,4]=bounded_position(self.ext_goal-ext,ctl[i,1]-ext,1.21,.10,5.)
            if ext-self.ext_goal<=.004 or t-self.phase_start>=5.:
                self.events.append(dict(step=self.total,event="retract_finished",
                    achieved_m=float(self.ext_start-ext)))
                self.change("retract_settle",obs); a[i,4]=0.
        elif self.phase=="retract_settle":
            if t-self.phase_start>=.5:
                self.roll_start=float(q[i,10])
                target=self.roll_start+self.roll_delta
                alternate=self.roll_start-self.roll_delta
                if not self.limits[0]<=target<=self.limits[1] and self.limits[0]<=alternate<=self.limits[1]:
                    target=alternate
                self.roll_goal=float(np.clip(target,*self.limits))
                self.change("roll",obs)
        elif self.phase=="roll":
            roll=float(q[i,10])
            a[i,7]=bounded_position(self.roll_goal-roll,ctl[i,4]-roll,5.5,.08,4.)
            if abs(self.roll_goal-roll)<=.025 or t-self.phase_start>=7.:
                self.events.append(dict(step=self.total,event="roll_finished",
                    achieved_deg=float(np.rad2deg(roll-self.roll_start))))
                self.change("roll_settle",obs); a[i,7]=0.
        elif self.phase=="roll_settle":
            if t-self.phase_start>=.5:
                self.change("retry",obs)
        if self.n%5==0:
            self.progress.append(dict(step=self.total,phase=self.phase,
                extension_m=float(q[i,4:8].sum()),roll_deg=float(np.rad2deg(q[i,10]))))
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        q=np.asarray(obs["joint_position"],float)
        out.update(requested_retract_m=.10,
            achieved_retract_m=None if self.ext_start is None else float(self.ext_start-q[self.mover,4:8].sum()),
            requested_roll_deg=float(np.rad2deg(self.roll_delta)),
            achieved_roll_deg=None if self.roll_start is None else float(np.rad2deg(q[self.mover,10]-self.roll_start)),
            requested_lower_m=0.)
        if out["reason"]=="Second forward stall after lowering":
            out["reason"]="Forward stall after retract and roll"
        return out

def make_controller(params):
    return RetractRollAdvance(params)
