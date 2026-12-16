"""Dev-only continuous roll to right-entry probe, without intermediate resets."""
from wrist_retention import WristRetention
from right_entry import RightEntry


class SequentialEntry:
    def __init__(self, params):
        self.params = dict(params, partner_relief=True, continuous_entry=True)
        self.reset()

    def reset(self):
        self.wrist = WristRetention(self.params)
        self.right = None

    @property
    def phase(self):
        if self.right is None:
            return "wrist_" + self.wrist.phase
        return "right_" + self.right.phase

    def status(self, obs):
        if self.right is None:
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
        else:
            d = self.right.diagnostics(obs)
            d["wrist_events"] = self.wrist.events
        d["insertion_contact"] = {k: v for k, v in self.wrist.advance.result.items()
                                  if k in ("distal_sample_count", "distal_samples",
                                           "last_distal_sample", "blocked_motion")}
        d["sequence_phase"] = self.phase
        return d


def make_controller(params):
    return SequentialEntry(params)
