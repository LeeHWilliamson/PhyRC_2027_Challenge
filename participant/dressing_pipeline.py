"""Operation Floof. Motion handoffs use only the current episode's public state."""
import numpy as np

from contact_tolerant_insertion import ContactTolerantInsertion
from operation_floof_alternating import OperationFloofAlternating
from rear_navigation_only import RearNavigationOnly
from rear_lower_center_grasp_only import RearLowerCenterGraspOnly
from central_lift_probe import CentralLiftProbe
from central_hem_overarm import CentralHemOverarm


DRESSING_STAGES = (
    ("insertion", ContactTolerantInsertion, 1600),
    ("inchworm", OperationFloofAlternating, 600),
    ("front", RearNavigationOnly, 1500),
    ("regrasp", RearLowerCenterGraspOnly, 500),
    ("central_lift", CentralLiftProbe, 200),
    ("overarm", CentralHemOverarm, 1000),
)
MOTION_STAGES = {name for name, _, _ in DRESSING_STAGES if name != "front"}


def handoff(name, child, obs, params):
    """Check the batch's motion gates before handing off on the same observation."""
    closed = np.asarray(obs["gripper_close_command"], bool).reshape(2)
    details = {}
    if name == "inchworm":
        trigger = child.result.get("release_trigger")
        if not trigger or trigger.get("robot") not in (0, 1):
            raise ValueError("Traversal ended without selective release")
        helper = int(trigger["robot"])
        if closed[helper] or not closed[1-helper]:
            raise ValueError("Release disagrees with measured grip intent")
        params["lift_robot"] = helper
        details["release_trigger"] = trigger
    elif name == "front":
        helper = params["lift_robot"]
        if child.helper != helper or closed[helper] or not closed[1-helper]:
            raise ValueError("Helper or retained grip changed during staging")
    elif not closed.all():
        raise ValueError("Both grippers must remain closed at handoff")
    if name == "insertion":
        details["hand_entry"]=child.result.get("hand_entry",[])
        details["vertical_entry_state"]=child.result.get("vertical_entry_state","uncertain")
    if name in ("regrasp", "central_lift"):
        helper = params["lift_robot"]
        if name == "regrasp":
            if child.helper != helper:
                raise ValueError("Unexpected helper assignment")
            mid, _, _ = child.measure(obs)
            rise = None if child.lift_start is None else float(mid[helper, 2] - child.lift_start[2])
        else:
            if child.robot != helper or child.reason == "Gripper close intent lost":
                raise ValueError("Central support lost")
            rise = float(obs["joint_position"][helper, 3]) - child.start
        if rise is None or not np.isfinite(rise) or rise <= .05:
            details["lift_advisory"]="Measured lift incomplete or unavailable; retention unverified"
        details.update(achieved_lift_m=rise, support_robot=helper)
    if name == "overarm":
        if child.helper != 1-params["lift_robot"]:
            raise ValueError("Unexpected partner assignment")
        details.update(helper=child.helper, closure_error_m=child.result.get("closure_error_m"))
    return details
