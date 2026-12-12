"""First approach experiment: head-camera visual feedback, no privileged poses."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from perception import best_head_detection, detect_garments
from geometry import optical_point, yaw_from_pose, wrap_angle, base_to_world
from hem_perception import estimate_hem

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
        self.selection = None
        self.search_target = None

    def __init__(self, params=None):
        self.params = params or {}
        self.matrix = self.params.get('head_base_from_optical')
        self.reset()

    def select(self, obs, heads):
        d = max(heads, key=lambda d: d['valid_count'])
        observer = int(d['robot'])
        if self.matrix is None:
            return observer
        matrix = np.asarray(self.matrix, dtype=float)
        hfov = float(self.params.get('horizontal_fov_deg', 70.))
        p = optical_point(*d['center_uv'], d['median_depth_m'], hfov_deg=hfov)
        target = base_to_world(matrix[:3,:3]@p+matrix[:3,3], obs['base_pose_world'][observer])[:2]
        goal = target.copy()
        method = 'visual_centroid'
        # A partial garment at the image edge is sufficient for rough allocation,
        # but not necessarily for a reliable semantic hem estimate.
        try:
            hem = estimate_hem(obs, observer, matrix, hfov)
            if hem['confident']:
                c = np.asarray(hem['center_world_m'][:2])
                n = np.asarray(hem['inward_normal_world_xy'])
                goal = c - float(self.params.get('hem_standoff_m', .83))*n
                method = 'visual_hem_goal'
        except (ValueError, np.linalg.LinAlgError):
            pass
        if not np.isfinite(goal).all() or not np.isfinite(target).all():
            return observer
        costs = np.linalg.norm(obs['base_pose_world'][:,:2]-goal, axis=1)
        selected = int(np.argmin(costs))
        self.search_target = target
        self.selection = dict(observer=observer, selected=selected, method=method,
                              target_world_xy_m=target.tolist(), goal_world_xy_m=goal.tolist(),
                              distances_m=costs.tolist())
        print('[allocation]', self.selection, flush=True)
        return selected

    def __call__(self, obs):
        a = np.zeros((2,9),np.float32)
        t = float(obs["simulation_time_s"])
        heads = [d for d in detect_garments(obs) if d["camera"] in (3,4)]
        if self.state == "arrived":
            return a
        if self.robot is None and heads:
            self.robot = self.select(obs, heads)
        d = next((d for d in heads if d["robot"]==self.robot),None)
        if d is None:
            self.state = "search"
            i = self.scan_robot if self.robot is None else self.robot
            yaw = yaw_from_pose(obs["base_pose_world"][i])
            if self.search_target is not None and self.robot is not None:
                delta = self.search_target - obs['base_pose_world'][i,:2]
                error = wrap_angle(np.arctan2(delta[1],delta[0])-yaw)
                if abs(error) > .12:
                    a[i,2] = np.clip(1.5*error,-.22,.22)
                    self.close_count = 0
                    return a
                self.search_target = None
            if self.last_yaw is not None:
                self.scan_total += abs(wrap_angle(yaw-self.last_yaw))
            self.last_yaw = yaw
            if self.scan_total >= 2*np.pi:
                self.scan_total = 0.
                self.last_yaw = None
                self.robot = None
                self.search_target = None
                self.scan_robot = 1-i
                return a
            a[i,2] = 0.18
            self.close_count = 0
        else:
            self.search_target = None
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
