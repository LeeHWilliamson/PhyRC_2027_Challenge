#!/usr/bin/env python3
"""Run the standalone aperture shape sweep from a roll checkpoint."""
import argparse
import hashlib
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
    state = json.loads(slot.with_name("state.json").read_text())
    if slot.name != "slot_roll.npz" or state.get("stage") != "roll":
        parser.error("Expected roll milestone with adjacent state.json")
    if state.get("slot_sha256") and hashlib.sha256(slot.read_bytes()).hexdigest()!=state["slot_sha256"]:
        parser.error("Checkpoint hash mismatch")
    hands = state.get("hand_reference")
    if not hands or hands.get("status")!="provisional" or len(hands.get("hands",[]))!=2:
        parser.error("Missing same-episode public hand reference")
    data = json.loads((ROOT/"participant/stretch.json").read_text())
    params = {k:data[k] for k in ("head_base_from_optical","horizontal_fov_deg","wrist_roll_limits_deg")}
    params.update(robot_mask_model_path="/project/participant/stretch.json",hand_reference=hands)
    folder = Path("output/experiments")/f"aperture_probe_{time.time_ns()}"
    cmd = ["./run.sh","python","/project/dev_tools/stage_runner.py",
           "--controller","/project/dev_tools/aperture_probe.py",
           "--slot",str(Path("/output")/rel),"--output","/"+str(folder),
           "--params",json.dumps(params,separators=(",",":")),
           "--steps","4000","--repeats","1","--settle-steps","0",
           "--debug-views","--log-every","50","--save-failure","--probe-checkpoints"]
    print("Input",rel,"Output",folder,flush=True)
    if args.dry_run:
        return
    subprocess.run(cmd,cwd=ROOT,check=True)
    trial=ROOT/folder/"trial_0000"
    report=json.loads((trial/"report.json").read_text())
    d=report.get("diagnostics",{})
    print("Status",report["status"],d.get("reason"),"Report",trial/"report.json")
    for row in d.get("aperture_samples",[]):
        m=row.get("metrics")
        heights=[round(100*s["height_m"],2) if s is not None else None for s in m["sides"]] if m else None
        gm=row.get("garment_metrics")
        shape=[round(100*x["height_m"],2) if x is not None else None for x in gm["sides"]] if gm else None
        print(row["step"],row["label"],row["outcome"],"garment height cm",shape,"hand height cm",heights,
              "span cm",round(100*row["grip_span_m"],2),"coverage m",row["lateral_coverage_m"])
    print("Snapshots and slots:",trial/"probe_samples")


if __name__=="__main__":
    main()
