"""Dev-only continuous roll to right-entry probe, without intermediate resets."""
import numpy as np
from bilateral_insertion import BilateralInsertion
from controller import bounded_position
from geometry import rotation_wxyz
from hand_coverage import HandCoverage
from right_entry import RightEntry
from wrist_retention import WristRetention


def left_vote(sample):
    """+1 is the human left in WristAdvance's sorted hand frame."""
    hand = next((h for h in sample.get("hands", []) if h["side"] == 1), None)
    if not hand or sample.get("status") != "sampled":
        return "unknown"
    sections = [dict(zip(sample["sector_order"], s["states"]))
                for s in hand["sections"] if s["proximal_offset_m"] in (0., .05)]
    if len(sections) != 2:
        return "unknown"

    def seen(s, edge):
        return any(s[edge + suffix] == "fabric" for suffix in ("", "_left", "_right"))

    if any(seen(s, "top") and seen(s, "bottom") for s in sections):
        return "compatible"
    for missing, present, correction in (("top", "bottom", "raise"),
                                         ("bottom", "top", "lower")):
        if (all(not seen(s, missing) and s[missing] == "sampled_free" for s in sections)
                and any(seen(s, present) for s in sections)):
            return correction
    return "unknown"


def verdict(votes):
    # Require repeated observations and no contradictory directional evidence.
    recent = votes[-5:]
    known = set(recent) - {"unknown"}
    if len(known) == 1 and recent.count(next(iter(known))) >= 3:
        return next(iter(known))
    return "unknown"


class CheckedWrist(WristRetention):
    """Only the continuous experiment uses this pre-release intervention."""
    def reset(self):
        super().reset()
        self.observer = HandCoverage(self.params)
        self.votes = []
        self.last_sample_phase = None
        self.retried = self.looked = self.approved = False

    def change(self, stage, **details):
        # Intercept both normal relief and the settled inward-veto fallback.
        if stage == "release" and not self.approved:
            stage = "check_entry"
        super().change(stage, **details)

    def observe(self, obs):
        sample = self.observer.sample(obs, self.params["hand_reference"])
        self.votes.append(left_vote(sample))

    def decide(self, obs):
        choice = verdict(self.votes)
        self.events.append(dict(step=self.step, stage="coverage_check", verdict=choice,
                                votes=self.votes[-5:], retried=self.retried,
                                depth_m=self.advance.depth(obs)))
        self.votes.clear()
        if choice == "compatible":
            self.approved = True
            self.change("release")
        elif choice == "unknown" and not self.looked:
            self.looked = True
            self.set_lift(obs, .01, "inspect_lift")
        elif choice in ("raise", "lower") and not self.retried:
            self.retried = True
            self.correction = .04 if choice == "raise" else -.04
            self.return_depth = self.advance.depth(obs)
            self.start_xy = self.advance.measure(obs)[0][:, :2].copy()
            self.change("withdraw", correction_m=self.correction)
        else:
            self.reason = "Left entry unresolved after coverage check"
            self.change("hold_unverified", reason=self.reason)

    def set_lift(self, obs, dz, stage):
        c = self.advance
        self.z_goal = float(c.measure(obs)[0][c.left, 2]) + dz
        self.change(stage, target_z_m=self.z_goal)

    def __call__(self, obs):
        if self.stage == "hold_unverified":
            return np.zeros((2, 9), np.float32)
        if self.step == 0:
            self.observer.freeze(obs, self.params["hand_reference"])
        if self.stage in ("before_release", "partner_forward", "partner_inward", "partner_settle"):
            if self.step % 10 == 0 or self.phase != self.last_sample_phase:
                self.last_sample_phase = self.phase
                self.observe(obs)
        if self.stage not in ("check_entry", "inspect_lift", "withdraw", "correct_height", "readvance"):
            return super().__call__(obs)

        self.step += 1
        self.ticks += 1
        c = self.advance
        c.total += 1
        zero = np.zeros((2, 9), np.float32)
        if not c.guard(obs):
            return self.stop(c.result.get("reason", "Grip lost during retry"))
        c.refresh(obs)
        if c.mask.runtime_hold:
            return self.stop("Retry FK mismatch")
        p = np.asarray(obs["base_pose_world"], float)
        v = np.asarray(obs["base_twist_world"], float)
        grips = c.measure(obs)[0]
        l = c.left
        q = float(obs["joint_position"][l, 3])
        ctl = float(obs["controller_target"][l, 0])
        if not all(np.isfinite(x).all() for x in (p, v, grips, q, ctl)):
            return self.stop("Invalid retry measurement")
        coast = zero.copy()
        for i in (0, 1):
            coast[i, :2] = (rotation_wxyz(p[i, 3:]).T @ v[i, :3])[:2] / .616
            coast[i, 2] = v[i, 5] / 2.86
        if not c.sweep(obs, coast):
            return self.stop("Retry measured motion veto")
        still = np.max(np.linalg.norm(v[:, :2], axis=1)) < .015
        if self.stage == "check_entry":
            if self.ticks in (1, 5, 9, 13, 17):
                self.observe(obs)
            if self.ticks == 17 or (self.ticks == 1 and verdict(self.votes) != "unknown"):
                self.decide(obs)
            return zero
        if self.ticks > 160:
            return self.stop("Retry motion stalled during " + self.stage)
        if self.stage in ("withdraw", "readvance"):
            # Back both tips to 8 cm in front of the hand plane, preserving
            # their post-relief stagger. Return to the measured release pose.
            target = self.start_xy.copy()
            if self.stage == "withdraw":
                target -= (self.return_depth + .08) * c.R[1, :2]
            err = target - grips[:, :2]
            if still and np.max(np.linalg.norm(err, axis=1)) < .008:
                if self.stage == "withdraw":
                    self.set_lift(obs, self.correction, "correct_height")
                else:
                    self.change("check_entry", depth_m=c.depth(obs))
                return zero
            a = BilateralInsertion.base_commands(c, obs, p[:, :2] + err, .07)
        else:
            gap = self.z_goal - grips[l, 2]
            if still and abs(gap) < .003 and abs(ctl-q) < .003:
                self.change("readvance" if self.stage == "correct_height" else "check_entry",
                            actual_z_m=float(grips[l, 2]))
                return zero
            a = zero.copy()
            a[l, 3] = bounded_position(gap, ctl-q, 1.54, .05/1.54)
        if not c.sweep(obs, a):
            return self.stop("Retry command veto during " + self.stage)
        a = c.monitor_progress(obs, a)
        if c.phase == "failure":
            return self.stop(c.result["reason"])
        return a


class SequentialEntry:
    def __init__(self, params):
        self.params = dict(params, partner_relief=True, continuous_entry=True)
        self.reset()

    def reset(self):
        self.wrist = CheckedWrist(self.params)
        self.right = None

    @property
    def phase(self):
        if self.right is None:
            return "wrist_" + self.wrist.phase
        return "right_" + self.right.phase

    def status(self, obs):
        if self.right is None:
            if self.wrist.stage == "hold_unverified":
                return "unverified"
            status = self.wrist.status(obs)
            if status != "unverified":
                return status
            self.right = RightEntry(dict(self.params, collar_robot=self.wrist.advance.left,
                                         insertion_speed_m_s=.03))
        return self.right.status(obs)

    def __call__(self, obs):
        self.status(obs)
        return (self.right or self.wrist)(obs)

    def diagnostics(self, obs):
        if self.right is None:
            d = self.wrist.diagnostics(obs)
            if self.wrist.reason:
                d["reason"] = self.wrist.reason
            if self.wrist.stage == "hold_unverified":
                d["partial_motion"] = self.wrist.reason
        else:
            d = self.right.diagnostics(obs)
            d["wrist_events"] = self.wrist.events
        d["insertion_contact"] = {k: v for k, v in self.wrist.advance.result.items()
                                  if k in ("distal_sample_count", "distal_samples",
                                           "last_distal_sample", "blocked_motion")}
        d["entry_checks"] = [e for e in self.wrist.events if e["stage"] == "coverage_check"]
        d["sequence_phase"] = self.phase
        return d


def make_controller(params):
    return SequentialEntry(params)
