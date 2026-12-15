"""Simulation-only probe from elevated central grasp checkpoint."""
import numpy as np
from forward_lower_retry_v2 import ForwardLowerRetry

class ElevatedForwardProbe(ForwardLowerRetry):
    def __init__(self,params):
        super().__init__({**params,"forward_command":.25})

    def __call__(self,obs):
        # Reuse release and single forward attempt; never lower or retry.
        a=super().__call__(obs)
        if self.phase=="pause_before_lower":
            self.stop(obs,"Forward stall with elevated central grasp")
            a[:]=0.
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out["requested_lower_m"]=0.
        out["limitation"]="Simulation-only quarter-speed forward probe; no software collision veto or dressing verification"
        return out

def make_controller(params):
    return ElevatedForwardProbe(params)
