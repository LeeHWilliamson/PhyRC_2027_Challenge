"""Development-only grasp and lift from a prepared front staging checkpoint."""
from rear_lower_center_grasp import RearLowerCenterGrasp
from hem_regrasp_lift import HemRegraspLift

class RearLowerCenterGraspOnly(RearLowerCenterGrasp):
    def initialize(self,obs):
        HemRegraspLift.initialize(self,obs)

def make_controller(params):
    return RearLowerCenterGraspOnly(params)
