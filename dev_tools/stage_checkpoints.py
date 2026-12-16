"""Local sequence handoffs. Only the simulator reads slot contents."""
import hashlib
import json
import time
from pathlib import Path


SHARED = ("nav", "pregrasp", "first_grasp", "second_grasp",
              "lift", "turn", "approach", "alignment", "roll")
MILESTONES = SHARED + ("insertion", "inchworm", "front", "regrasp", "central_lift")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_handoff(seq, event, folder, save, report):
    """Called after policy returns but BEFORE env.step applies the next action."""
    from policy import diagnostic_values
    start = time.monotonic()
    stage = event["stage"]
    i = next(i for i, row in enumerate(seq.stages) if row[0] == stage)
    remaining = [row[0] for row in seq.stages[i+1:]]
    root = folder / "checkpoints"
    root.mkdir(exist_ok=True)
    pending = root / ("." + stage + ".pending")
    pending.mkdir()
    if not save(pending, stage):
        raise RuntimeError(f"Simulator could not save {stage}")
    slot = pending / f"slot_{stage}.npz"
    memory = seq.human_memory
    state = dict(version=1, stage=stage, remaining=remaining, tick=event["tick"],
                 prior_inference_s=event["prior_inference_s"],
                 early_localization_s=seq.localization_s,
                 hand_reference=seq.params.get("hand_reference"), lift_robot=seq.params.get("lift_robot"),
                 memory={k:getattr(memory,k) for k in
                         ("groups","samples","reasons","last_tick","last","partial")},
                 slot_sha256=digest(slot), source_commit=report["source_commit"],
                 seed=report["seed"], trial=report["trial"])
    (pending / "state.json").write_text(json.dumps(diagnostic_values(state),allow_nan=False))
    dest = root / stage
    pending.rename(dest)
    info = dict(stage=stage, tick=event["tick"], folder=str(dest),
                save_s=round(time.monotonic()-start,3))
    print("[checkpoint]", json.dumps(info), flush=True)
    return info


def read_handoff(slot):
    state = json.loads((slot.parent / "state.json").read_text())
    if (state["version"] != 1 or state["stage"] not in MILESTONES or
            slot.name != f"slot_{state['stage']}.npz" or digest(slot) != state["slot_sha256"]):
        raise ValueError("Checkpoint and policy memory do not match")
    return state


def restore(seq, state):
    import numpy as np
    names = [row[0] for row in seq.stages]
    index = names.index(state["stage"]) + 1
    # Previous default runs ended with widen. Only migrate that exact suffix
    # at a shared checkpoint, before any widening commands were issued.
    from policy import STAGES
    legacy = (state["stage"] in SHARED and names == [s[0] for s in STAGES]
              and state["remaining"] == list(SHARED[index:]) + ["widen"])
    if not names[index:] or (names[index:] != state["remaining"] and not legacy):
        raise ValueError("Incompatible sequence after checkpoint")
    seq.index = index
    seq.ticks = state["tick"]
    seq.inference = state["prior_inference_s"]
    seq.localization_s = state["early_localization_s"]
    hands = state["hand_reference"]
    if state["stage"] in MILESTONES[MILESTONES.index("approach"):]:
        if not hands or hands.get("status") != "provisional":
            raise ValueError("Missing bilateral hand evidence")
        seq.params["hand_reference"] = hands
    if state["stage"] in ("inchworm","front","regrasp","central_lift"):
        if state.get("lift_robot") not in (0,1):
            raise ValueError("Missing release role in dressing checkpoint")
        seq.params["lift_robot"] = state["lift_robot"]
    m = seq.human_memory
    data = state["memory"]
    m.samples.update(data["samples"])
    m.reasons.update(data["reasons"])
    m.last_tick, m.last, m.partial = data["last_tick"], data["last"], data["partial"]
    for group in data["groups"]:
        rows = []
        for row in group:
            view = {int(k):np.asarray(v,float) for k,v in row["views"].items()}
            rows.append(dict(row, views=view, **{k:np.asarray(row[k],float)
                                                 for k in ("head","torso","f")}))
        m.groups.append(rows)
