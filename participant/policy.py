"""Fresh-reset RGB-D policy. A completed sequence means pre-insertion only."""
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dual_tabletop_navigation import DualTabletopNavigation
from dual_tabletop_pregrasp import DualTabletopPregrasp
from tabletop_first_grasp import FirstGrasp
from tabletop_second_grasp import SecondGrasp
from tabletop_bilateral_lift import BilateralLift
from formation_turn import FormationTurn
from human_approach import HumanApproach
from dressing_alignment import DressingAlignment
from opening_roll import OpeningRoll
from insertion_widen import InsertionWiden
from contact_advance import InsertionProbe

# Per-stage action caps. Official evaluator enforces the separate overall budget.
STAGES = (
    ("nav", DualTabletopNavigation, 5000),
    ("pregrasp", DualTabletopPregrasp, 3200),
    ("first_grasp", FirstGrasp, 2200),
    ("second_grasp", SecondGrasp, 2200),
    ("lift", BilateralLift, 1800),
    ("turn", FormationTurn, 3600),
    ("approach", HumanApproach, 2400),
    ("alignment", DressingAlignment, 2400),
    ("roll", OpeningRoll, 2200),
    ("widen", InsertionWiden, 1200),
)


def calibration():
    path = HERE / "stretch.json"
    data = json.loads(path.read_text())
    return dict(head_base_from_optical=data["head_base_from_optical"],
                horizontal_fov_deg=data["horizontal_fov_deg"],
                wrist_roll_limits_deg=data["wrist_roll_limits_deg"],
                robot_mask_model_path=str(path), track_hands=True)


class Sequence:
    def __init__(self, stages=STAGES):
        self.stages = stages
        self.reset()

    def reset(self):
        self.params = calibration()
        self.index = self.ticks = self.actions = self.settling = 0
        self.inference = 0.
        self.child = None
        self.outcome = "running"
        self.events = []

    @property
    def phase(self):
        if self.outcome != "running":
            return self.outcome
        state = "settle" if self.settling else getattr(self.child, "phase", "init")
        return self.stages[self.index][0] + "_" + state

    def status(self, obs):
        return self.outcome

    def event(self, label, **extra):
        row = dict(stage=self.stages[self.index][0], tick=self.ticks, event=label,
                   actions=self.actions, prior_inference_s=round(self.inference, 3), **extra)
        self.events.append(row)
        print("[sequence]", json.dumps(row), flush=True)

    def fail(self, why):
        self.outcome = "failure"
        self.event("failure", reason=str(why), phase=getattr(self.child, "phase", None))
        return np.zeros((2, 9), np.float32)

    def diagnostics(self, obs):
        return dict(events=self.events, phase=self.phase, inference_s=self.inference,
                    hands=self.params.get("hand_reference"),
                    controller=getattr(self.child, "result", {}),
                    collision=getattr(self.child, "last_collision", None))

    def __call__(self, obs):
        # Zero velocity preserves the previous grip intent and queued setpoints.
        if self.outcome != "running":
            return np.zeros((2, 9), np.float32)
        start = time.perf_counter()
        try:
            return self.step(obs)
        except Exception as exc:
            # Preserve already earned awards. Record the fault once, never
            # silently skip a controller or retry with malformed evidence.
            return self.fail(f"{type(exc).__name__}: {exc}")
        finally:
            self.inference += time.perf_counter() - start
            self.ticks += 1

    def step(self, obs):
        neutral = np.zeros((2, 9), np.float32)
        while True:
            name, factory, cap = self.stages[self.index]
            if self.child is None:
                self.child = factory(dict(self.params))
                self.event("start")
            child = self.child
            # Match stage_runner: 20 neutral actions, then recheck against
            # the new measured state. Do not double-count visual evidence.
            if 0 < self.settling < 20:
                self.settling += 1
                return neutral
            status = child.status(obs)
            if status == "failure":
                return self.fail(child.result.get("reason", "stage rejected observation"))
            if status == "running" and not self.settling:
                if self.actions >= cap:
                    return self.fail("stage action limit")
                a = np.asarray(child(obs), dtype=np.float32)
                if child.phase == "failure":
                    return self.fail(child.result.get("reason", "controller stopped"))
                if a.shape != (2, 9) or not np.isfinite(a).all() or np.any(abs(a) > 1):
                    return self.fail("invalid action")
                self.actions += 1
                return a
            if status != "success":
                return self.fail(f"unexpected status {status} during handoff")
            if not self.settling:
                self.settling = 1
                return neutral
            speeds = np.linalg.norm(obs["base_twist_world"][:, :3], axis=1)
            if not np.all(speeds <= .05):
                return self.fail("base motion after settling")
            if name == "approach":
                report = child.hands.report()
                self.event("hands", frames=report["frame_count"], status=report["status"])
                if report["status"] != "provisional":
                    return self.fail("no unambiguous bilateral hand estimate")
                self.params["hand_reference"] = report
            self.event("settled")
            if self.index + 1 == len(self.stages):
                self.outcome = "success"
                return neutral
            self.index += 1
            self.child = None
            self.actions = self.settling = 0
            # Initialize next stage on this exact observation, with no
            # intervening step, saved state, or inherited command array.


CONTACT_STAGES = STAGES + (("contact", InsertionProbe, 500),)


def load_policy(checkpoint, observation_space, action_space):
    # Explicit build variant only. No data or targets read from the marker.
    return Sequence(CONTACT_STAGES if (HERE / "experimental_contact.flag").is_file() else STAGES)


def make_controller(params):
    """Fresh-start diagnostic runner. Never accept external hand estimates."""
    return Sequence(CONTACT_STAGES if params.get("contact_probe") is True else STAGES)
