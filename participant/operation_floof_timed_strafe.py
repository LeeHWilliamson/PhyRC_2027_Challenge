"""Development-only V8 paired strafe tests; public observations only."""
import numpy as np
from operation_floof_direct_strafe import OperationFloofDirectStrafe

class OperationFloofTimedStrafe(OperationFloofDirectStrafe):
    def __init__(self,params):
        self.mode=params.get("floof_timing","continuous")
        if self.mode not in ("continuous","pulsed"):
            raise ValueError("floof_timing must be continuous or pulsed")
        super().__init__(params)

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        self.result.update(timing_mode=self.mode,initial_idle_ticks=4,
                           pulse_schedule_ticks=[[4,11],[15,17],[19,26],[27,33],[33,34]],
                           pulse_schedule_note="Last interval robot 0 only; after tick 45 resume continuous strafe")
        self.change("initial_idle")

    def _motion(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        if self.phase=="initial_idle":
            if self.n>=4:
                self.start_xy=np.asarray(obs["base_pose_world"],float)[:,:2].copy()
                self.start_time=float(obs["simulation_time_s"])
                self.samples.clear()
                self.change("traverse")
            else:
                self.total+=1; self.n+=1
                now=float(obs["simulation_time_s"])
                if not self.guard_traversal(obs,now): return a
                if self.total-self.last_map>=3: self.refresh(obs)
                if self.mask.runtime_hold:
                    self.fail("Runtime FK mismatch"); return a
                if not self.sweep(obs,a):
                    self.refresh(obs)
                    if not self.sweep(obs,a): self.fail("Predicted rigid obstruction during initial idle")
                return a
        return super()._motion(obs)

    def traversal_base_action(self,obs,i,lateral):
        a=super().traversal_base_action(obs,i,lateral)
        # total is incremented by the parent before this hook. Index is
        # zero-based from the first recorded action, including initial idle.
        k=self.total-1
        if self.mode=="pulsed" and self.phase=="traverse" and k<45:
            active=(4<=k<11 or 15<=k<17 or 19<=k<26 or 27<=k<33 or (33<=k<34 and i==0))
            if not active: return np.zeros(3,np.float32)
        return a

    def __call__(self,obs):
        # Do not count scheduled pauses toward the physical stall window.
        # Parent logic sees an empty history on each scripted tick, then
        # normal continuous traversal/release resumes after the demonstration.
        if self.mode=="pulsed" and self.total<45:
            self.samples.clear()
        return super().__call__(obs)

def make_controller(params):
    return OperationFloofTimedStrafe(params)
