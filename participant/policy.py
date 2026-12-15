"""Fresh-reset RGB-D policy. Operation Floof completes with dressing unverified."""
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
from human_memory import HumanMemory
from dressing_alignment import DressingAlignment
from opening_roll import OpeningRoll
from insertion_widen import InsertionWiden
from contact_advance import InsertionProbe
from dressing_pipeline import DRESSING_STAGES, MOTION_STAGES, handoff

# Per-stage action caps. Official evaluator enforces the separate overall budget.
SHARED_STAGES = (
    ("nav", DualTabletopNavigation, 5000),
    ("pregrasp", DualTabletopPregrasp, 3200),
    ("first_grasp", FirstGrasp, 2200),
    ("second_grasp", SecondGrasp, 2200),
    ("lift", BilateralLift, 1800),
    ("turn", FormationTurn, 3600),
    ("approach", HumanApproach, 2400),
    ("alignment", DressingAlignment, 2400),
    ("roll", OpeningRoll, 2200),
)
STAGES = SHARED_STAGES + DRESSING_STAGES
WIDEN_STAGES = SHARED_STAGES + (("widen", InsertionWiden, 1200),)


def calibration():
    path = HERE / "stretch.json"
    data = json.loads(path.read_text())
    return dict(head_base_from_optical=data["head_base_from_optical"],
                horizontal_fov_deg=data["horizontal_fov_deg"],
                wrist_roll_limits_deg=data["wrist_roll_limits_deg"],
                robot_mask_model_path=str(path), track_hands=True)


def diagnostic_values(value):
    """Stage runner writes strict JSON, including on a numerical fault."""
    if isinstance(value, dict):
        return {str(k): diagnostic_values(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [diagnostic_values(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return diagnostic_values(value.tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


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
        self.human_memory = HumanMemory(self.params)
        self.localization_s = 0.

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
        row = diagnostic_values(row)
        self.events.append(row)
        print("[sequence]", json.dumps(row), flush=True)

    def fail(self, why):
        self.outcome = "failure"
        self.event("failure", reason=str(why), phase=getattr(self.child, "phase", None))
        return np.zeros((2, 9), np.float32)

    def diagnostics(self, obs):
        child = self.child
        details = dict(result=getattr(child, "result", {}))
        for key in ("last_collision", "last_sweep", "partner_sweep_rejection", "milestones"):
            if hasattr(child, key):
                details[key] = getattr(child, key)
        if isinstance(child, DualTabletopNavigation):
            details["recent_route_events"] = child.history[-2:]
        if isinstance(child, HumanApproach):
            details["current_hands"] = child.hands.report()
        return diagnostic_values(dict(events=self.events, phase=self.phase,
            inference_s=self.inference, estimated_budget_s=self.inference+.05*self.ticks,
            early_human=self.human_memory.report(), early_localization_s=self.localization_s,
            hands=self.params.get("hand_reference"), controller=details))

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
        for key in ("base_pose_world", "grasp_pose_base"):
            if key in obs:
                poses = np.asarray(obs[key])
                if (poses.shape != (2,7) or not np.isfinite(poses).all()
                        or np.any(np.linalg.norm(poses[:,3:], axis=1)<1e-6)):
                    return self.fail(f"invalid {key}")
        # Passive: no extra control ticks, camera commands or planner hints.
        stage = self.stages[self.index][0]
        period = {"nav":10,"pregrasp":40,"first_grasp":40,"second_grasp":40,
                  "lift":40,"turn":10}.get(stage)
        if period and self.ticks % period == 0 and "rgb" in obs:
            before = time.perf_counter()
            self.human_memory.sample(obs,stage,self.ticks)
            self.localization_s += time.perf_counter()-before
        while True:
            name, factory, cap = self.stages[self.index]
            if self.child is None:
                if name in ("front","regrasp","central_lift","overarm"):
                    helper = self.params.get("lift_robot")
                    closed = np.asarray(obs["gripper_close_command"], bool).reshape(2)
                    if helper not in (0,1):
                        return self.fail("Missing helper assignment")
                    if name in ("front","regrasp"):
                        if closed[helper] or not closed[1-helper]:
                            return self.fail("Unexpected helper grip state")
                    elif not closed.all():
                        return self.fail("Missing bilateral closure before support transfer")
                self.child = factory(dict(self.params))
                if name == "turn" and isinstance(self.child, FormationTurn):
                    self.child.turn_memory = self.human_memory
                if isinstance(self.child, HumanApproach):
                    reference = self.human_memory.consensus()
                    self.event("early_human", status=reference["status"], views=reference["view_counts"])
                    if reference["status"] == "provisional":
                        self.child.early_reference = reference
                self.event("start")
            child = self.child
            # Match stage_runner: 20 neutral actions, then recheck against
            # the new measured state. Do not double-count visual evidence.
            if 0 < self.settling < 20:
                self.settling += 1
                return neutral
            track_grasp = name in ("second_grasp","lift")
            prior_grasp = len(child.result.get("grasp_warnings",[])) if track_grasp else 0
            status = child.status(obs)
            if track_grasp:
                for warning in child.result.get("grasp_warnings",[])[prior_grasp:]:
                    self.event("grasp_warning", **warning)
                prior_grasp = len(child.result.get("grasp_warnings",[]))
            if isinstance(child, HumanApproach) and self.actions == 0:
                self.event("orientation", source=child.result.get("orientation_source","unavailable"),
                           reasons=child.result.get("entry_reasons",[]))
            if status == "failure":
                return self.fail(child.result.get("reason", "stage rejected observation"))
            if status == "running" and not self.settling:
                if self.actions >= cap:
                    return self.fail("stage action limit")
                watch = name in ("pregrasp","second_grasp")
                if watch:
                    prior = len(child.result.get("alignment_warnings",[]))
                turning = name == "turn" and isinstance(child, FormationTurn)
                if turning:
                    prior_phase = child.phase
                a = np.asarray(child(obs), dtype=np.float32)
                if track_grasp:
                    for warning in child.result.get("grasp_warnings",[])[prior_grasp:]:
                        self.event("grasp_warning", **warning)
                if turning and prior_phase != child.phase:
                    if child.phase == "turn_replan":
                        self.event("replan_stop", attempt=child.replans,
                                   component=child.last_collision["component"])
                    elif prior_phase == "turn_replan":
                        self.event("replan_result", attempt=child.replans, outcome=child.phase,
                                   center=child.result["replans"][-1].get("new_center_world_xy"))
                if watch:
                    for warning in child.result.get("alignment_warnings",[])[prior:]:
                        self.event("alignment_warning", **warning)
                if child.phase == "failure":
                    return self.fail(child.result.get("reason", "controller stopped"))
                # Navigation has its own bounded FK wait. Some legacy
                # manipulation stages only log a broken wrist chain. Never
                # forward their motion when the mask itself is unreliable.
                for key in ("model", "mask"):
                    model = getattr(child, key, None)
                    if getattr(model, "runtime_hold", False) is True:
                        return self.fail("grasp FK inconsistent with public pose")
                if a.shape != (2, 9) or not np.isfinite(a).all() or np.any(abs(a) > 1):
                    return self.fail("invalid action")
                self.actions += 1
                return a
            # Floof probes already hold or settle internally. Only accept their
            # designated motion endpoints, never a generic unverified result.
            if name in MOTION_STAGES:
                if status != "unverified":
                    return self.fail(f"unexpected dressing status {status}")
                evidence = handoff(name, child, obs, self.params)
                self.event("motion_complete", verification="unverified", **evidence)
                if self.index + 1 == len(self.stages):
                    self.outcome = "unverified"
                    return neutral
                self.index += 1
                self.child = None
                self.actions = self.settling = 0
                continue
            if status != "success":
                return self.fail(f"unexpected status {status} during handoff")
            if not self.settling:
                self.settling = 1
                return neutral
            speeds = np.linalg.norm(obs["base_twist_world"][:, :3], axis=1)
            if not np.all(speeds <= .05):
                if name not in ("alignment","roll","front"):
                    return self.fail("base motion after settling")
                if self.settling<60:
                    self.settling+=1
                    return neutral
                self.event("settle_advisory",speeds_m_s=speeds.tolist())
            if name == "front":
                handoff(name, child, obs, self.params)
            if name == "approach":
                report = child.hands.report()
                self.event("hands", frames=report["frame_count"], status=report["status"])
                if report["status"] != "provisional":
                    return self.fail("no unambiguous bilateral hand estimate")
                self.params["hand_reference"] = report
            if name == "turn" and isinstance(child, FormationTurn):
                self.event("turn_summary", replans=child.replans,
                    human_estimates=child.result.get("turn_human_estimates",[]),
                    last_corner_clear=child.result.get("last_column_corner_clear"))
            self.event("settled")
            if self.index + 1 == len(self.stages):
                self.outcome = "success"
                return neutral
            self.index += 1
            self.child = None
            self.actions = self.settling = 0
            # Initialize next stage on this exact observation, with no
            # intervening step, saved state, or inherited command array.


CONTACT_STAGES = WIDEN_STAGES + (("contact", InsertionProbe, 500),)


def load_policy(checkpoint, observation_space, action_space):
    # Explicit build variant only. No data or targets read from the marker.
    return Sequence(CONTACT_STAGES if (HERE / "experimental_contact.flag").is_file() else STAGES)


def make_controller(params):
    """Fresh-start diagnostic runner. Never accept external hand estimates."""
    if params.get("contact_probe") is True:
        return Sequence(CONTACT_STAGES)
    return Sequence(WIDEN_STAGES if params.get("widen_only") is True else STAGES)
