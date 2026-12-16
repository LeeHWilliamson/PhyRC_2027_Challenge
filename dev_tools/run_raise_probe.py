#!/usr/bin/env python3
"""Run the active hand-entry raise probe from a bilateral-grip checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slot", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    slot = args.slot.resolve(strict=True)
    rel = slot.relative_to((ROOT/"output").resolve())
    if slot.name == "slot_insertion.npz":
        state = json.loads(slot.with_name("state.json").read_text())
        if state.get("stage") != "insertion":
            parser.error("Expected an insertion milestone")
        hands = state["hand_reference"]
    elif slot.name in ("slot_unverified.npz", "slot_failure.npz"):
        prior = json.loads(slot.with_name("report.json").read_text())
        flag = "unverified_checkpoint_saved" if slot.name == "slot_unverified.npz" else "failure_checkpoint_saved"
        if not prior.get(flag):
            parser.error("Expected a saved experiment endpoint")
        hands = prior.get("params", {}).get("hand_reference") or prior.get("diagnostics", {}).get("hands")
    else:
        parser.error("Expected slot_insertion.npz or a saved standalone experiment endpoint")
    if not hands or hands.get("status") != "provisional" or len(hands.get("hands", [])) != 2:
        parser.error("Missing same-episode public hand reference")
    data = json.loads((ROOT/"participant/stretch.json").read_text())
    params = {k:data[k] for k in ("head_base_from_optical","horizontal_fov_deg","wrist_roll_limits_deg")}
    params.update(robot_mask_model_path="/project/participant/stretch.json",hand_reference=hands)
    folder = Path("output/experiments")/f"raise_probe_{time.time_ns()}"
    cmd = ["./run.sh","python","/project/dev_tools/stage_runner.py",
           "--controller","/project/dev_tools/raise_probe.py",
           "--slot",str(Path("/output")/rel),"--output","/"+str(folder),
           "--params",json.dumps(params,separators=(",",":")),
           "--steps","320","--repeats","1","--settle-steps","0",
           "--debug-views","--log-every","10","--save-failure","--hand-coverage"]
    print("Input",rel,"Output",folder,flush=True)
    if args.dry_run:
        return
    subprocess.run(cmd,cwd=ROOT,check=True)
    trial=ROOT/folder/"trial_0000"
    report=json.loads((trial/"report.json").read_text())
    d=report.get("diagnostics",{})
    print("Status",report["status"],"Report",trial/"report.json")
    for key in ("slack_outcome","actual_slack_inward_m","lift_outcome","actual_lift_m","reason"):
        print(key,d.get(key))
    print("Coverage",trial/"hand_coverage.jsonl")


if __name__=="__main__":
    main()
