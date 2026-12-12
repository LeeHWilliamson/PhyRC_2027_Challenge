"""Continuous public-observation pickup and presentation state machine."""
import json
from pathlib import Path
import numpy as np
from navigation_policy import ApproachPolicy
from pregrasp_probe import PregraspProbe
from hover_policy import HoverController
from rolling_pickup import RollingPickup
from grasp_retention import GraspRetention
from horizontal_retention import HorizontalRetention
from hem_alignment import HemAlignment

STAGES = [
    ("navigate", ApproachPolicy, 1200),
    ("pregrasp", PregraspProbe, 350),
    ("hover", HoverController, 450),
    ("pickup", RollingPickup, 600),
    ("lift", GraspRetention, 500),
    ("transport", HorizontalRetention, 500),
]
DEFAULTS = dict(scoop_distance_m=.15, close_delay_m=.08,
                lower_tip_clearance_m=0., retention_lift_m=.40,
                reverse_distance_m=.30, hold_s=3.0)


class PickupPipeline:
    def __init__(self, params):
        self.params = {**DEFAULTS, **params}
        self.start_stage = self.params.get("start_stage", "navigate")
        self.stages = list(STAGES)
        if self.params.get("hem_alignment", False) or self.start_stage == "align_hem":
            self.stages.insert(1, ("align_hem", HemAlignment, 1800))
        if self.start_stage not in ("navigate", "pregrasp", "align_hem"):
            raise ValueError("Invalid start_stage")
        self.reset()

    def reset(self):
        self.index = next(i for i, stage in enumerate(self.stages) if stage[0] == self.start_stage)
        self.robot = None
        self.history = []
        self.result = {}
        self.terminal = None
        self.settle = 0
        self.steps = 0
        self.child = None
        self.phase = self.start_stage
        self.enter()

    def enter(self):
        name, cls, _ = self.stages[self.index]
        self.child = cls(self.params) if name == "navigate" else cls(
            {**self.params, **({"robot": self.robot} if self.robot is not None else {})})
        self.phase = name
        self.steps = 0
        self.settle = 0

    def child_status(self, obs):
        if self.index == 0:
            return "success" if self.child.state == "arrived" else "running"
        return self.child.status(obs)

    def child_diagnostics(self, obs):
        if self.index == 0:
            return {"state": self.child.state, "robot": self.child.robot, "allocation": self.child.selection}
        return self.child.diagnostics(obs)

    def fail(self, obs, reason):
        self.result = {"reason": reason, "failed_stage": self.stages[self.index][0],
                       "failed_phase": self.phase}
        self.terminal = "failure"
        self.phase = "failure"

    def status(self, obs):
        if self.terminal == "success" and self.child_status(obs) != "success":
            self.fail(obs, "Final retention lost after pipeline completion")
        return self.terminal or "running"

    def __call__(self, obs):
        a = np.zeros((2, 9), dtype=np.float32)
        if self.status(obs) != "running":
            if self.robot is not None and bool(np.asarray(obs["gripper_close_command"][self.robot]).item()):
                a[self.robot, 8] = 1.
            return a
        name, _, budget = self.stages[self.index]
        state = self.child_status(obs)
        selected = getattr(self.child, "robot", None)
        if selected is not None:
            if self.index == 0 or self.robot is None:
                self.robot = int(selected)
            elif selected != self.robot:
                self.fail(obs, "Robot identity changed across stages")
                return a
        if state == "failure":
            self.fail(obs, "Child controller failed")
            return a
        self.steps += 1
        if self.steps > budget + 40:
            self.fail(obs, "Stage step budget exhausted")
            return a
        if state == "success":
            # Reproduce the original neutral settling interval, without reset.
            self.settle += 1
            self.phase = name + "_settle"
            if self.settle >= 20:
                speed = float(np.linalg.norm(obs["base_twist_world"][:, :3], axis=1).max())
                if speed <= .05:
                    record = {"stage": name, "steps": self.steps,
                              "diagnostics": self.child_diagnostics(obs)}
                    self.history.append(record)
                    print("[pipeline]", json.dumps(record, allow_nan=False), flush=True)
                    if self.index == len(self.stages) - 1:
                        self.terminal = "success"
                        self.phase = "present"
                    else:
                        self.index += 1
                        self.enter()
            return a
        self.settle = 0
        self.phase = name + "_" + str(getattr(self.child, "phase", getattr(self.child, "state", "")))
        a = self.child(obs)
        selected = getattr(self.child, "robot", None)
        if selected is not None and (self.index == 0 or self.robot is None):
            self.robot = int(selected)
        return a

    def diagnostics(self, obs):
        return {**self.result, "phase": self.phase, "robot": self.robot,
                "stage": self.stages[self.index][0], "stage_steps": self.steps,
                "completed_stages": self.history,
                "child": self.child_diagnostics(obs)}


def make_controller(params):
    return PickupPipeline(params)


def load_policy(checkpoint, observation_space, action_space):
    if tuple(action_space.shape) != (2, 9):
        raise ValueError("Unexpected action shape")
    # Checkpoint is a JSON configuration containing static camera calibration.
    with Path(checkpoint).open() as f:
        params = json.load(f)
    if params.get("start_stage", "navigate") != "navigate":
        raise ValueError("Full policy must start at navigation")
    return PickupPipeline(params)
