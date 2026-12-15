"""Simulation-only Floof V4: preserve lateral base spacing under cloth tension.
Same yaw preparation, nominal forward speed, stall and collision guards as V3.
"""
import numpy as np
from operation_floof_yaw import OperationFloofYaw

class OperationFloofSeparation(OperationFloofYaw):
    def __init__(self,params):
        super().__init__(params)
        self.lateral_kp=float(params.get("floof_lateral_kp",8.))
        self.lateral_kd=float(params.get("floof_lateral_kd",.8))
        self.lateral_cap=float(params.get("floof_lateral_cap_m_s",.40))
        if not (0<self.lateral_kp<=20 and 0<=self.lateral_kd<=2 and .05<=self.lateral_cap<=.616):
            raise ValueError("Invalid Floof separation feedback parameters")

    def reset(self):
        super().reset()
        self.separation_trace=[]

    def traversal_velocity(self,obs,i,lateral):
        axis=self.R[0,:2]
        measured=float(np.asarray(obs["base_twist_world"],float)[i,:2]@axis)
        correction=float(np.clip(-self.lateral_kp*lateral[i]-self.lateral_kd*measured,
                                 -self.lateral_cap,self.lateral_cap))
        # Prioritize lateral correction inside the total base speed budget.
        forward=min(self.speed,float(np.sqrt(max(0.,.616**2-correction**2))))
        self.separation_trace.append(dict(step=self.total,robot=i,phase=self.phase,
            lateral_error_m=float(lateral[i]),measured_lateral_m_s=measured,
            commanded_lateral_m_s=correction,commanded_forward_m_s=forward))
        return forward*self.R[1,:2]+correction*axis

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out.update(separation_feedback=dict(kp=self.lateral_kp,kd=self.lateral_kd,
            cap_m_s=self.lateral_cap,reference="base positions at end of yaw settle"),
            separation_trace=self.separation_trace)
        return out

def make_controller(params):
    return OperationFloofSeparation(params)
