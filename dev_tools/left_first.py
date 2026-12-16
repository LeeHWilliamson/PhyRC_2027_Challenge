"""Development replay only. Stagger contact while retaining the insertion sweeps."""
import numpy as np

from contact_tolerant_insertion import ContactTolerantInsertion
from controller import bounded_position


class LeftFirst(ContactTolerantInsertion):
    def reset(self):
        super().reset()
        self.segment = "approach"
        self.trim = None
        self.errors = []

    def begin_entry(self, obs):
        super().begin_entry(obs)
        # side +1 is left of the person's estimated forward vector.
        self.right, self.left = map(int, self.side_order)
        self.lead = max(0., self.distance - .04)
        self.staging = max(0., self.lead - .10)
        self.result["sequential"] = dict(
            left_robot=self.left, right_robot=self.right, staging_m=self.staging,
            lead_m=self.lead, finish_m=self.distance, events=[])
        self.mark(obs, "approach")

    def mark(self, obs, segment):
        self.segment = segment
        self.segment_start = self.n
        p = np.asarray(obs["base_pose_world"])[:, :2]
        self.result["sequential"]["events"].append(dict(
            step=self.total, segment=segment,
            travel_m=((p-self.advance_start) @ self.R[1, :2]).tolist(),
            hands=self.entry_sample(obs)))

    def base_commands(self, obs, goal, cap, feed=None):
        if self.phase != "advance":
            return super().base_commands(obs, goal, cap, feed)
        # Parent applies measured-velocity and command sweeps AFTER this hook.
        # Use the same final travel and the same stall/timeout checks.
        direction = self.R[1, :2]
        p = np.asarray(obs["base_pose_world"])[:, :2]
        travel = (p-self.advance_start) @ direction
        velocity = np.asarray(obs["base_twist_world"])[:, :2]
        settled = np.max(np.linalg.norm(velocity, axis=1)) < .025
        if self.segment == "approach" and min(travel) >= self.staging - .008:
            self.mark(obs, "left_lead")
        if self.segment == "left_lead" and travel[self.left] >= self.lead - .009 and settled:
            self.mark(obs, "inspect_right")
        i = self.right
        q = float(obs["joint_position"][i, 3])
        queued = float(obs["controller_target"][i, 0])
        if self.segment == "inspect_right" and (self.n-self.segment_start) % 3 == 0:
            metrics = self.observe_rim(obs)
            side = metrics["sides"][0] if metrics is not None else None
            error = None
            if side and side["samples"] >= 8:
                error = float(self.hl[0, 2] - side["center_m"])
            self.errors.append(error)
            if len(self.errors) == 3:
                log = self.result["sequential"]
                log["right_height_errors_m"] = self.errors
                if all(e is not None and np.isfinite(e) for e in self.errors):
                    delta = float(np.median(self.errors))
                    if abs(delta) > .005 and np.ptp(self.errors) <= .01:
                        target = q + float(np.clip(delta, -.02, .02))
                        if abs(target - self.q0[i, 3]) <= .12:
                            self.trim = target
                            log["right_height_delta_m"] = self.trim - q
                self.mark(obs, "trim_right" if self.trim is not None else "right_follow")
        if self.segment == "trim_right":
            if abs(self.trim-q) < .004 or self.n-self.segment_start >= 18:
                self.mark(obs, "right_follow")
        if self.segment == "right_follow" and travel[i] >= self.lead - .009:
            self.mark(obs, "finish")

        target = np.full(2, self.staging)
        if self.segment != "approach":
            target[self.left] = self.lead
        if self.segment == "right_follow":
            target[i] = self.lead
        if self.segment == "finish":
            target[:] = self.distance
        a = super().base_commands(obs, self.advance_start + target[:, None]*direction,
                                  min(cap, .15))
        if self.segment == "trim_right":
            a[i, 3] = bounded_position(self.trim-q, queued-q, 1.54, .04, 4.)
        return a


class DebugStages:
    """Expose intermediate stages to stage_runner's existing camera trigger."""
    def __init__(self, controller):
        self.controller = controller

    @property
    def phase(self):
        c = self.controller
        return c.segment if c.phase == "advance" else c.phase

    def __getattr__(self, name):
        return getattr(self.controller, name)

    def __call__(self, obs):
        return self.controller(obs)


def make_controller(params):
    return DebugStages(LeftFirst(params))
