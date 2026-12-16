"""One paired advance or one uninterrupted insertion run per selected roll seed."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"


def prepare_batch(root):
    # run.sh uses UID 1234 with the host's primary group. The host creates
    # the batch directory before run.sh sets its own umask.
    root.mkdir(parents=True)
    if root.stat().st_gid != os.getgid():
        os.chown(root, -1, os.getgid())
    root.chmod(0o770)


def valid_hands(hands):
    return (isinstance(hands, dict) and hands.get("status") == "provisional"
            and len(hands.get("hands", [])) == 2
            and {h["side"] for h in hands["hands"]} == {-1, 1}
            and len(hands["head_proxy_world_m"]) == 3
            and all(len(h["center_world_m"]) == 3 for h in hands["hands"]))


def rolls(root):
    from stage_checkpoints import read_handoff
    found = {}
    for slot in sorted(root.rglob("slot_roll.npz"), key=lambda s: s.stat().st_mtime, reverse=True):
        try:
            state = read_handoff(slot)
            seed = int(state["seed"])
            if valid_hands(state["hand_reference"]):
                found.setdefault(seed, (slot, state["hand_reference"]))
            else:
                print("Skipping incomplete hand reference", slot)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print("Skipping", slot, e)
    return found


def paired_input(slot):
    report = json.loads(slot.with_name("report.json").read_text())
    d = report["diagnostics"]
    source = Path(report["controller"]).name
    completed = (slot.name == "slot_unverified.npz" and report["status"] == "unverified"
                 and report.get("unverified_checkpoint_saved") and not d.get("partial_motion"))
    # The old combined failure reason could also mean invalid data. Require
    # evidence of completed lift and right advance, then recheck live state.
    interrupted = (source == "right_entry.py" and slot.name == "slot_failure.npz"
                   and report["status"] == "failure" and report.get("failure_checkpoint_saved")
                   and d.get("reason") == "Invalid measurement or base travel limit"
                   and d.get("failed_phase", "").startswith("advance_")
                   and d["right_depth_m"] > d["start_depth_m"] and d["clearance_m"] > 0)
    hands = report["params"]["hand_reference"]
    if (source not in ("right_entry.py", "sequential_entry.py") or d.get("paired_traversal")
            or not (completed or interrupted) or not valid_hands(hands)
            or d.get("collar_robot") not in (0, 1)):
        raise ValueError("Expected a right-entry endpoint with its own report")
    return hands, d["collar_robot"]


def overarm_input(slot):
    report = json.loads(slot.with_name("report.json").read_text())
    d = report["diagnostics"]
    hands = report["params"]["hand_reference"]
    if (slot.name != "slot_unverified.npz" or report["status"] != "unverified"
            or not report.get("unverified_checkpoint_saved")
            or Path(report["controller"]).name != "right_entry.py"
            or not d.get("paired_traversal") or d.get("partial_motion")
            or d.get("collar_robot") not in (0, 1) or not valid_hands(hands)):
        raise ValueError("Expected a completed paired traversal and matching report")
    return hands, d["collar_robot"]


def feed_input(slot):
    report = json.loads(slot.with_name("report.json").read_text())
    d = report["diagnostics"]
    hands = report["params"]["hand_reference"]
    if (slot.name != "slot_unverified.npz" or report["status"] != "unverified"
            or not report.get("unverified_checkpoint_saved")
            or Path(report["controller"]).name != "side_regrasp.py"
            or not d.get("closure_grips_m") or d.get("collar_robot") not in (0, 1)
            or not valid_hands(hands)):
        raise ValueError("Expected a completed side regrasp and adjacent report")
    return hands, d["collar_robot"]


def run(slot, hands, folder, front=None, overarm=False, feed=False):
    rel = slot.resolve().relative_to(OUTPUT)
    name = "sequential_entry" if front is None else "right_entry"
    if overarm:
        name = "side_regrasp"
    if feed:
        name = "shoulder_feed"
    data = json.loads((ROOT/"participant/stretch.json").read_text())
    params = {k: data[k] for k in ("head_base_from_optical", "horizontal_fov_deg", "wrist_roll_limits_deg")}
    params.update(robot_mask_model_path="/project/participant/stretch.json",
                  hand_reference=hands, insertion_speed_m_s=.25)
    if front is not None:
        params.update(collar_robot=front, paired_traversal=True, insertion_speed_m_s=.03)
    command = ["./run.sh", "python", "/project/dev_tools/stage_runner.py",
               "--controller", f"/project/dev_tools/{name}.py", "--slot", str(Path("/output")/rel),
               "--output", str(Path("/output")/folder.relative_to(OUTPUT)),
               "--params", json.dumps(params, separators=(",", ":")),
               "--steps", "1200" if overarm else "4200" if front is None else "550", "--repeats", "1",
               "--settle-steps", "0", "--debug-views", "--log-every", "10",
               "--save-failure", "--hand-coverage"]
    print("Input", rel, "Output", folder, flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    report = json.loads((folder/"trial_0000/report.json").read_text())
    d = report.get("diagnostics", {})
    return dict(input=str(rel), output=str(folder.relative_to(OUTPUT)), status=report["status"],
                phase=d.get("sequence_phase", d.get("phase")), steps=report.get("steps"),
                reason=d.get("reason") or d.get("partial_motion"), clearance_m=d.get("clearance_m"),
                right_depth_m=d.get("right_depth_m"), grip_progress_m=d.get("grip_progress_m"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--traverse", type=Path)
    mode.add_argument("--overarm", type=Path, help="Side regrasp from paired slot_unverified.npz")
    mode.add_argument("--feed", type=Path, help="Coordinated approach from a completed side regrasp")
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--seeds", type=int, nargs="+")
    mode.add_argument("--others", action="store_true", help="All ready roll seeds except 172")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.feed:
        slot = args.feed.resolve(strict=True)
        slot.relative_to(OUTPUT)
        hands, front = feed_input(slot)
        jobs = [("feed", slot, hands, front)]
    elif args.traverse or args.overarm:
        slot = (args.traverse or args.overarm).resolve(strict=True)
        slot.relative_to(OUTPUT)
        hands, front = overarm_input(slot) if args.overarm else paired_input(slot)
        jobs = [("overarm" if args.overarm else "paired", slot, hands, front)]
    else:
        ready = rolls(OUTPUT)
        for seed, (slot, _) in sorted(ready.items()):
            print("Ready", seed, slot.relative_to(ROOT))
        if not ready:
            parser.error("No valid roll slots with matching state.json under output/")
        if args.list:
            return
        seeds = sorted(set(ready)-{172}) if args.others else list(dict.fromkeys(args.seeds))
        if not seeds or set(seeds)-set(ready):
            parser.error("No other seeds or requested seed missing. See --list")
        jobs = [(f"seed_{s}", *ready[s], None) for s in seeds]
    root = OUTPUT/"experiments"/f"dressing_{time.time_ns()}"
    print("Planned", [j[0] for j in jobs], "Results", root, flush=True)
    if args.dry_run:
        return
    prepare_batch(root)
    rows = []
    for label, slot, hands, front in jobs:
        row = run(slot, hands, root/label, front, overarm=bool(args.overarm), feed=bool(args.feed))
        rows.append(dict(case=label, **row))
        (root/"results.json").write_text(json.dumps(rows, indent=2))
        print(rows[-1], flush=True)
        if (len(rows) >= 2 and (row["status"] != "unverified" or row["reason"])
                and (row["phase"], row["reason"]) == (rows[-2]["phase"], rows[-2]["reason"])):
            print("Repeated stop. Inspect before running remaining seeds with --seeds.")
            break


if __name__ == "__main__":
    main()
