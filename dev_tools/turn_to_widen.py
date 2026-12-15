"""Development replay from a settled bilateral lift, with empty episode memory."""
from policy import Sequence, STAGES


def make_controller(params):
    start = next(i for i, stage in enumerate(STAGES) if stage[0] == "turn")
    return Sequence(STAGES[start:])
