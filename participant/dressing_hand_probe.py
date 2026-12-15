"""Stationary public RGB-D hand reference probe for development checkpoints."""
import numpy as np
from human_localization import localize
from hand_localization import OnlineHands
from robot_mask_model import RobotMaskModel

class DressingHandProbe:
    def __init__(self,params):
        self.matrix=np.asarray(params["head_base_from_optical"],float)
        self.hfov=float(params.get("horizontal_fov_deg",70))
        self.model=RobotMaskModel.load(params["robot_mask_model_path"],.025)
        self.reset()
    def reset(self):
        self.n=0
        self.hands=OnlineHands()
    def status(self,obs):
        return "unverified" if self.n>=30 else "running"
    def __call__(self,obs):
        if self.n%5==0:
            self.hands.observe(self.n,localize(obs,self.matrix,self.hfov,self.model))
        self.n+=1
        return np.zeros((2,9),np.float32)
    def diagnostics(self,obs):
        return {"hand_reference":self.hands.report()}
def make_controller(params):
    return DressingHandProbe(params)
