"""Local smoke controller: raise one robot by a small measured displacement.

This checks runner mechanics, not garment pickup or competition scoring.
"""
import numpy as np

class LiftTest:
    def __init__(self, params):
        unknown = set(params) - {"robot", "height_m", "max_command", "tolerance_m"}
        if unknown:
            raise ValueError(f"Unknown parameters: {unknown}")
        self.robot = int(params.get("robot", 1))
        self.height = float(params.get("height_m", 0.08))
        self.limit = float(params.get("max_command", 0.15))
        self.tolerance = float(params.get("tolerance_m", 0.008))
        if self.robot not in (0,1) or not 0 < self.height <= 0.15 or not 0 < self.limit <= 0.3 or not 0 < self.tolerance < self.height:
            raise ValueError("Invalid smoke-test parameters")
        self.reset()

    def reset(self):
        self.start_z = None

    def error(self, obs):
        z = float(obs["grasp_pose_base"][self.robot,2])
        if self.start_z is None:
            self.start_z = z
        return self.start_z + self.height - z

    def status(self, obs):
        return "success" if abs(self.error(obs)) <= self.tolerance else "running"

    def __call__(self, obs):
        a = np.zeros((2,9), dtype=np.float32)
        a[self.robot,3] = np.clip(3*self.error(obs), -self.limit, self.limit)
        return a

    def diagnostics(self, obs):
        return {"robot": self.robot, "target_displacement_m": self.height,
                "error_m": self.error(obs)}

def make_controller(params):
    return LiftTest(params)
