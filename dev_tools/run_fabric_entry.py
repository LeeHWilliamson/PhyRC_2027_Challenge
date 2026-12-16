#!/usr/bin/env python3
"""Run one insertion probe from a roll milestone under output/."""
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
    parser.add_argument("--hand-coverage", action="store_true", help="Record temporal circumferential evidence")
    parser.add_argument("--partner-relief", action="store_true",
                        help="14 cm wrist test with partner catch-up and inward motion")
    parser.add_argument("--forearm", action="store_true",
                        help="Target 30 cm past hand center and observe for 3 s after opening")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wrist-test", action="store_true", help="Left wrist, release, front collar lift and stop")
    mode.add_argument("--resume-wrist", action="store_true",
                      help="Resume a wrist travel stall from slot_failure.npz and adjacent report")
    mode.add_argument("--resume-partner", action="store_true",
                      help="Resume forward recovery or settle after a blocked inward command")
    mode.add_argument("--right-entry", action="store_true",
                      help="Lift just above hand height and advance right from a completed wrist probe")
    mode.add_argument("--left-first", action="store_true", help="Run staggered insertion instead of depth alignment")
    args = parser.parse_args()
    args.partner_relief = args.partner_relief or args.resume_partner
    args.resume_wrist = args.resume_wrist or args.resume_partner
    args.wrist_test = args.wrist_test or args.resume_wrist
    if args.partner_relief and (not args.wrist_test or args.forearm):
        parser.error("--partner-relief requires --wrist-test or --resume-wrist without --forearm")
    if args.forearm and not args.wrist_test:
        parser.error("--forearm requires --wrist-test or --resume-wrist")
    probe = "wrist_retention" if args.wrist_test else "left_first" if args.left_first else "fabric_entry"
    if args.right_entry:
        probe = "right_entry"
    slot = args.slot.resolve(strict=True)
    rel = slot.relative_to((ROOT / "output").resolve())
    inward_veto = False
    if args.right_entry:
        prior = json.loads(slot.with_name("report.json").read_text())
        d = prior["diagnostics"]
        wrist = d.get("wrist_test", {})
        if (slot.name != "slot_unverified.npz" or not prior.get("unverified_checkpoint_saved")
                or Path(prior["controller"]).name != "wrist_retention.py"
                or prior["status"] != "unverified" or wrist.get("phase") != "done"
                or d.get("helper") not in (0, 1) or d["helper"] != wrist.get("left_robot")
                or d.get("holder") != 1-d["helper"] or not d.get("helper_close_intent")):
            parser.error("Expected a completed wrist collar lift with both grasps")
        hands = prior["params"]["hand_reference"]
    elif args.resume_wrist:
        prior = json.loads(slot.with_name("report.json").read_text())
        wrist = prior["diagnostics"].get("wrist_test", {})
        if (slot.name != "slot_failure.npz" or not prior.get("failure_checkpoint_saved")
                or Path(prior["controller"]).name != "wrist_retention.py"):
            parser.error("Expected a wrist failure checkpoint")
        if args.resume_partner:
            stages = [e["stage"] for e in wrist.get("events", [])]
            reason = wrist.get("reason")
            forward = (stages[-2:] == ["partner_forward", "failure"]
                       and reason in ("Partner measured-motion veto", "Partner motion veto"))
            log = wrist.get("recovery_log", [])
            inward_veto = (stages[-3:] == ["partner_forward", "partner_inward", "failure"]
                           and reason == "Partner motion veto" and bool(log)
                           and log[-1].get("cause") == "command"
                           and log[-1].get("step") == wrist["events"][-1]["step"])
            if not wrist.get("partner_relief") or not (forward or inward_veto):
                parser.error("Expected a forward veto or blocked inward command before release")
        elif wrist.get("reason") != "Single-side travel stalled before wrist target":
            parser.error("Expected a pre-release wrist travel failure")
        hands = prior["params"]["hand_reference"]
    else:
        state = json.loads(slot.with_name("state.json").read_text())
        if slot.name != "slot_roll.npz" or state["stage"] != "roll":
            parser.error("Expected a roll milestone and adjacent state.json")
        hands = state["hand_reference"]
    if hands["status"] != "provisional" or len(hands["hands"]) != 2:
        parser.error("Missing same-episode hand pair")
    data = json.loads((ROOT / "participant/stretch.json").read_text())
    params = {k: data[k] for k in ("head_base_from_optical", "horizontal_fov_deg", "wrist_roll_limits_deg")}
    params.update(robot_mask_model_path="/project/participant/stretch.json",
                  hand_reference=hands, insertion_speed_m_s=.25)
    if args.right_entry:
        params.update(collar_robot=d["helper"], insertion_speed_m_s=.03)
    if args.resume_wrist:
        params["resume_wrist_advance"] = True
    if inward_veto:
        params.update(resume_inward_veto=True, pre_relief_span_m=wrist["events"][-3]["span_m"])
    elif args.resume_partner:
        params["resume_partner"] = True
    if args.forearm:
        params["forearm_test"] = True
        print("Forearm replay: 30 cm grip target, 3 s observation, 18 cm collar lift")
    if args.partner_relief:
        params["partner_relief"] = True
        print("Blocked inward move, settle and release left, 3 s observation" if inward_veto
              else "14 cm wrist target, catch up, try 2 cm inward, 3 s observation")
    folder = Path("output/experiments") / f"{probe}_{time.time_ns()}"
    print("Input", rel, "Output", folder, flush=True)
    if args.dry_run:
        return
    subprocess.run(["./run.sh", "python", "/project/dev_tools/stage_runner.py",
                    "--controller", f"/project/dev_tools/{probe}.py",
                    "--slot", str(Path("/output") / rel), "--output", "/" + str(folder),
                    "--params", json.dumps(params, separators=(",", ":")),
                    "--steps", "3600" if args.wrist_test else "1600", "--repeats", "1", "--settle-steps", "0",
                    "--debug-views", "--log-every", "10", "--save-failure"] +
                   (["--hand-coverage"] if args.hand_coverage else []),
                   cwd=ROOT, check=True)
    trial = ROOT / folder / "trial_0000"
    report = json.loads((trial / "report.json").read_text())
    print("Status", report["status"], "Report", trial / "report.json")
    if args.right_entry:
        d = report.get("diagnostics", {})
        for key in ("phase", "reason", "start_z_m", "front_z_m", "clearance_m",
                    "start_depth_m", "right_depth_m", "right_travel_m"):
            print(key, d.get(key))
    if args.wrist_test:
        d = report.get("diagnostics", {})
        test = d.get("wrist_test", {})
        print("Wrist test", test.get("phase"), test.get("reason"), "lift (m)", d.get("achieved_lift_m"))
        for event in test.get("events", []):
            print(event["step"], event["stage"], "grip depth (m)", event.get("depth_m"),
                  "span (m)", event.get("span_m"))
    if args.left_first:
        seq = report.get("diagnostics", {}).get("sequential", {})
        for event in seq.get("events", []):
            print(event["step"], event["segment"], "travel (m)", event["travel_m"])
        print("Right height adjustment (m)", seq.get("right_height_delta_m"))
    for row in report.get("diagnostics", {}).get("fabric_depth_checks", []):
        print(row["step"], row["reason"], "lower/upper gap differences (m)",
              row.get("band_delta_m"), "robot", row.get("robot"),
              "base travel (m)", row.get("measured_base_forward_m"))


if __name__ == "__main__":
    main()
