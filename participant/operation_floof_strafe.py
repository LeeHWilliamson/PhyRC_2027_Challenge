"""Simulation-only Floof V6: reproduce sideways teleoperation commands.
Reuse V3 wrist preparation, stagnation, selective release and collision guards.
"""
import numpy as np
from operation_floof_yaw import OperationFloofYaw
from geometry import rotation_wxyz

class OperationFloofStrafe(OperationFloofYaw):
    def __init__(self,params):
        params=dict(params)
        params["floof_speed_m_s"]=.616
        super().__init__(params)

    def reset(self):
        super().reset()
        self.strafe_sign=None

    def traversal_base_action(self,obs,i,lateral):
        if self.strafe_sign is None:
            poses=np.asarray(obs["base_pose_world"],float)
            # Public positive strafe is local left. Choose the direction
            # toward the shoulders once, then hold it like a teleop key.
            self.strafe_sign=[]
            for p in poses:
                f=rotation_wxyz(p[3:])[:2,0]
                left=np.array([-f[1],f[0]])
                self.strafe_sign.append(1. if left@self.R[1,:2]>=0 else -1.)
            self.result["strafe_sign"]=self.strafe_sign
            self.result["traversal_mode"]="fixed local strafe, no forward or base yaw command"
        return np.array([0.,self.strafe_sign[i],0.],np.float32)

def make_controller(params):
    return OperationFloofStrafe(params)
