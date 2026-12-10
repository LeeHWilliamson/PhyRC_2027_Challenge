"""First approach experiment: head-camera visual feedback, no privileged poses."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from perception import best_head_detection, detect_garments
from geometry import optical_point, yaw_from_pose, wrap_angle

class ApproachPolicy:
    def reset(self):
        self.robot = None
        self.scan_robot = 0
        self.scan_start = None
        self.scan_total = 0.
        self.last_yaw = None
        self.last_log = -100.
        self.state = "search"
        self.close_count = 0

    def __init__(self):
        self.reset()

    def __call__(self, obs):
        a = np.zeros((2,9),np.float32)
        t = float(obs["simulation_time_s"])
        heads = [d for d in detect_garments(obs) if d["camera"] in (3,4)]
        if self.state == "arrived":
            return a
        if self.robot is None and heads:
            self.robot = max(heads,key=lambda d:d["valid_count"])["robot"]
        d = next((d for d in heads if d["robot"]==self.robot),None)
        if d is None:
            self.state = "search"
            i = self.scan_robot if self.robot is None else self.robot
            yaw = yaw_from_pose(obs["base_pose_world"][i])
            if self.last_yaw is not None:
                self.scan_total += abs(wrap_angle(yaw-self.last_yaw))
            self.last_yaw = yaw
            if self.scan_total >= 2*np.pi:
                self.scan_total = 0.
                self.last_yaw = None
                self.robot = None
                self.scan_robot = 1-i
                return a
            a[i,2] = 0.18
            self.close_count = 0
        else:
            self.scan_total = 0.
            self.last_yaw = None
            i = self.robot
            p = optical_point(*d["center_uv"],d["median_depth_m"])
            bearing = np.arctan2(p[0],p[2])
            # Head camera faces approximately forward; image right implies clockwise.
            a[i,2] = np.clip(-1.5*bearing,-0.22,0.22)
            # Conservative optical depth stop, not a verified physical clearance.
            # Do not translate while substantially misaligned.
            if abs(bearing) < 0.14:
                a[i,0] = np.clip(0.35*(p[2]-1.35),0.,0.16)
            if p[2] <= 1.38 and abs(bearing)<0.14:
                self.close_count += 1
                if self.close_count >= 10:
                    self.state = "arrived"
                    a[:] = 0
            else:
                self.close_count = 0
            if self.state != "arrived":
                self.state = "approach"
        if t-self.last_log >= 1.0 or self.state=="arrived":
            print(f"[approach] t={t:.2f} state={self.state} robot={self.robot} detection={d} action={a.tolist()}",flush=True)
            self.last_log=t
        return a

def load_policy(checkpoint, observation_space, action_space):
    if tuple(action_space.shape)!=(2,9):
        raise ValueError("Unexpected action shape")
    return ApproachPolicy()
