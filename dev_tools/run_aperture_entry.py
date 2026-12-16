#!/usr/bin/env python3
"""Run the single-hand aperture entry probe from an aperture endpoint."""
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
    slot = args.slot.resolve()
    if not slot.is_file():
        parser.error(f"Checkpoint not found: {slot}")
    try:
        rel = slot.relative_to((ROOT/"output").resolve())
    except ValueError:
        parser.error("Checkpoint must be under this checkout's output directory")
    prior = json.loads(slot.with_name("report.json").read_text())
    if (slot.name != "slot_unverified.npz" or prior.get("status") != "unverified"
            or not prior.get("unverified_checkpoint_saved")
            or Path(prior.get("controller","")).name != "aperture_probe.py"
            or prior.get("diagnostics",{}).get("restored_configuration",{}).get("outcome") != "target reached"):
        parser.error("Expected completed aperture probe endpoint with adjacent report.json")
    hands = prior.get("params",{}).get("hand_reference")
    if not hands or hands.get("status")!="provisional" or len(hands.get("hands",[]))!=2:
        parser.error("Missing same-episode public hand reference")
    data = json.loads((ROOT/"participant/stretch.json").read_text())
    params = {k:data[k] for k in ("head_base_from_optical","horizontal_fov_deg","wrist_roll_limits_deg")}
    params.update(robot_mask_model_path="/project/participant/stretch.json",hand_reference=hands,target_side_index=1)
    folder = Path("output/experiments")/f"aperture_entry_{time.time_ns()}"
    cmd = ["./run.sh","python","/project/dev_tools/stage_runner.py",
           "--controller","/project/dev_tools/aperture_entry.py",
           "--slot",str(Path("/output")/rel),"--output","/"+str(folder),
           "--params",json.dumps(params,separators=(",",":")),
           "--steps","2400","--repeats","1","--settle-steps","0",
           "--debug-views","--log-every","50","--save-failure","--probe-checkpoints","--hand-coverage"]
    print("Input",rel,"Output",folder,flush=True)
    if args.dry_run:
        return
    subprocess.run(cmd,cwd=ROOT,check=True)
    trial=ROOT/folder/"trial_0000"
    report=json.loads((trial/"report.json").read_text())
    d=report.get("diagnostics",{})
    print("Status",report["status"],d.get("reason"),"Report",trial/"report.json")
    for row in d.get("aperture_entry_samples",[]):
        print(row["step"],row["label"],"pocket error m",row.get("pocket_error_local_m"),
              "formation drift m",row["formation_drift_m"])
    print("Requested/actual entry m",d.get("requested_entry_m"),d.get("actual_entry_m"))
    print("Snapshots and slots:",trial/"probe_samples")


if __name__=="__main__":
    main()
