"""Run one lower side regrasp or staggered pull from its matching saved endpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from run_dressing_probes import ROOT, OUTPUT, prepare_batch, valid_hands


def restore_original_reference(slot, d, params):
    side = 1-int(d["collar_robot"])
    # These are public observation snapshots, not simulator state slots.
    with np.load(slot.with_name("initial.npz"), allow_pickle=False) as initial:
        fingers = initial["joint_position"][side,11:13].astype(float)
    with np.load(slot.with_name("final.npz"), allow_pickle=False) as final:
        p = final["base_pose_world"][side,:3].astype(float)
    release = p - np.asarray(d["side_offset_m"],float) @ np.asarray(d["hand_frame_world"],float)
    if not np.isfinite(np.r_[fingers,release,d["old_side_grip_m"]]).all():
        raise ValueError("Invalid saved public release reference")
    params.update(previous_closed_fingers=fingers.tolist(),
                  previous_side_grip=d["old_side_grip_m"],
                  previous_release_base=release.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slot", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pull", action="store_true", help="Resume a completed lower regrasp")
    mode.add_argument("--resume", action="store_true", help="Retry patch selection from failed V2 transfer")
    mode.add_argument("--reposition", action="store_true", help="Advance open side from V3 selection failure")
    mode.add_argument("--early", action="store_true", help="Regrasp directly from completed V12 side closure, before shoulder feed")
    mode.add_argument("--rear", action="store_true", help="Release collar and route behind human from staggered pull")
    args = parser.parse_args()
    args.resume = args.resume or args.reposition
    slot = args.slot.resolve(strict=True)
    rel = slot.relative_to(OUTPUT)
    report = json.loads(slot.with_name("report.json").read_text())
    d = report["diagnostics"]
    hands = report["params"]["hand_reference"]
    expected = ("lower_side_pull.py" if args.pull or args.resume or args.rear else
                "side_regrasp.py" if args.early else "shoulder_feed.py")
    if (slot.name != ("slot_failure.npz" if args.resume else "slot_unverified.npz")
        or report["status"] != ("failure" if args.resume else "unverified")
        or not report.get("failure_checkpoint_saved" if args.resume else "unverified_checkpoint_saved")
        or Path(report["controller"]).name != expected or d.get("partial_motion")
        or not valid_hands(hands) or d.get("collar_robot") not in (0,1)
        or (args.rear and d.get("experiment") != "staggered side-first pull")
        or (args.early and not d.get("closure_grips_m"))
        or (args.pull and (not d.get("closure_grips_m") or d.get("experiment") != "lower side regrasp only"))):
        parser.error("Expected matching completed side closure, shoulder feed or lower regrasp endpoint")
    params = dict(report["params"], collar_robot=d["collar_robot"],
                  paired_traversal=True, staggered_pull=args.pull, resume_lower=args.resume, reposition_lower=args.reposition,
                  insertion_speed_m_s=.03, early_lower=args.early or bool(report["params"].get("early_lower")))
    if args.resume:
        if (d.get("reason") != "No visible reachable upper patch"
            or d.get("experiment") != "lower side regrasp only"
            or bool(d.get("resume_lower")) != args.reposition or d.get("targets")):
            parser.error("Expected matching V2 or V3 patch selection failure")
        if args.reposition:
            for key in ("previous_closed_fingers","previous_side_grip","previous_release_base"):
                if key not in params or not np.isfinite(np.asarray(params[key],float)).all():
                    parser.error("Missing original release reference")
        else:
            restore_original_reference(slot, d, params)
    root = OUTPUT/"experiments"/f"lower_side_{time.time_ns()}"
    prepare_batch(root)
    folder = root/("rear" if args.rear else "pull" if args.pull else "regrasp")
    print("Output:",folder,flush=True)
    subprocess.run(["./run.sh","python","/project/dev_tools/stage_runner.py",
        "--controller","/project/dev_tools/rear_handoff.py" if args.rear else "/project/dev_tools/lower_side_pull.py",
        "--slot",str(Path("/output")/rel),
        "--output",str(Path("/output")/folder.relative_to(OUTPUT)),
        "--params",json.dumps(params,separators=(",",":")),
        "--steps","1500" if args.rear else "550" if args.pull else "1200","--repeats","1",
        "--settle-steps","0","--debug-views","--log-every","10",
        "--save-failure","--hand-coverage"],cwd=ROOT,check=True)


if __name__ == "__main__":
    main()
