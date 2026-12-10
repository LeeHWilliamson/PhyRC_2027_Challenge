"""Public-observation diagnostic adapter; not a dressing policy."""
import json
from pathlib import Path
import numpy as np

ACTION_NAMES = ("base_forward", "base_left", "base_yaw", "lift",
                "arm_extension", "wrist_yaw", "wrist_pitch", "wrist_roll", "gripper")
CAMERAS = ("overview", "robot_0_wrist", "robot_1_wrist", "robot_0_head", "robot_1_head")
SHAPES = {"joint_position": (2,13), "joint_velocity": (2,13),
          "base_pose_world": (2,7), "base_twist_world": (2,6),
          "grasp_pose_base": (2,7), "fingertip_position_base": (2,2,3),
          "fingertip_origin_distance": (2,1), "controller_target": (2,9),
          "gripper_close_command": (2,1), "simulation_time_s": (),
          "rgb": (5,256,256,3), "depth": (5,256,256,1),
          "depth_valid": (5,256,256,1), "previous_action": (2,9)}

class DiagnosticPolicy:
    def __init__(self):
        self.episode = -1
        self.reset()

    def reset(self):
        self.step = 0
        self.episode += 1
        self.start_time = None
        self.saved = set()

    def snapshot(self, obs, label):
        folder = Path("/output/participant_diagnostics") / f"episode_{self.episode:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        data = {k: np.asarray(obs[k]) for k in SHAPES}
        np.savez_compressed(folder / (label + ".npz"), **data)
        # Portable RGB images, no extra dependencies.
        for name, rgb in zip(CAMERAS, data["rgb"]):
            with (folder / f"{label}_{name}.ppm").open("wb") as f:
                f.write(f"P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n".encode())
                f.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        report = {k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                  for k,v in data.items()}
        report["state"] = {k: v.tolist() for k,v in data.items()
                           if k not in ("rgb", "depth", "depth_valid")}
        report["valid_depth_fraction"] = data["depth_valid"].mean(axis=(1,2,3)).tolist()
        (folder / (label + ".json")).write_text(json.dumps(report, indent=2))
        print(f"[participant] saved {folder / label}", flush=True)

    def __call__(self, obs):
        for key, shape in SHAPES.items():
            if key not in obs or np.shape(obs[key]) != shape:
                raise ValueError(f"Public observation {key}: expected {shape}, got {np.shape(obs.get(key))}")
        now = float(obs["simulation_time_s"])
        if self.start_time is None:
            self.start_time = now
        t = now - self.start_time
        action = np.zeros((2,9), dtype=np.float32)
        # Deliberately small lift-only pulse on robot 0; no base motion.
        if 0.5 <= t < 1.5:
            action[0,3] = 0.25
        for threshold, label in ((0.0,"initial"), (2.0,"after_lift")):
            if t >= threshold and label not in self.saved:
                self.snapshot(obs, label)
                self.saved.add(label)
        self.step += 1
        return action

def load_policy(checkpoint, observation_space, action_space):
    if tuple(action_space.shape) != (2,9):
        raise ValueError(f"Unexpected action space: {action_space.shape}")
    return DiagnosticPolicy()
