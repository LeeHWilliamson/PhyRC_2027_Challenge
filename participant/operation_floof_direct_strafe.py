"""Simulation-only V7: V6 pure strafe without stationary wrist preparation."""
from operation_floof import OperationFloof
from operation_floof_strafe import OperationFloofStrafe

class OperationFloofDirectStrafe(OperationFloofStrafe):
    def initialize(self,obs):
        # Skip only OperationFloofYaw.initialize; preserve the original
        # traversal initialization, guards, and instrumented action path.
        OperationFloof.initialize(self,obs)
        if self.phase=="failure": return
        self.result["wrist_preparation"]="none"

def make_controller(params):
    return OperationFloofDirectStrafe(params)
