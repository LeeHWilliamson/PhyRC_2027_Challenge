"""Run one lower side regrasp or staggered pull from its matching saved endpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from run_dressing_probes import ROOT, OUTPUT, prepare_batch, valid_hands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slot", type=Path)
    parser.add_argument("--pull", action="store_true", help="Resume a completed lower regrasp")
    args = parser.parse_args()
    slot = args.slot.resolve(strict=True)
    rel = slot.relative_to(OUTPUT)
    report = json.loads(slot.with_name("report.json").read_text())
    d = report["diagnostics"]
    hands = report["params"]["hand_reference"]
    expected = "lower_side_pull.py" if args.pull else "shoulder_feed.py"
    if (slot.name != "slot_unverified.npz" or report["status"] != "unverified"
        or not report.get("unverified_checkpoint_saved")
        or Path(report["controller"]).name != expected or d.get("partial_motion")
        or not valid_hands(hands) or d.get("collar_robot") not in (0,1)
        or (args.pull and (not d.get("closure_grips_m") or d.get("experiment") != "lower side regrasp only"))):
        parser.error("Expected matching completed shoulder feed or lower regrasp endpoint")
    params = dict(report["params"], collar_robot=d["collar_robot"],
                  paired_traversal=True, staggered_pull=args.pull,
                  insertion_speed_m_s=.03)
    root = OUTPUT/"experiments"/f"lower_side_{time.time_ns()}"
    prepare_batch(root)
    folder = root/("pull" if args.pull else "regrasp")
    print("Output:",folder,flush=True)
    subprocess.run(["./run.sh","python","/project/dev_tools/stage_runner.py",
        "--controller","/project/dev_tools/lower_side_pull.py",
        "--slot",str(Path("/output")/rel),
        "--output",str(Path("/output")/folder.relative_to(OUTPUT)),
        "--params",json.dumps(params,separators=(",",":")),
        "--steps","550" if args.pull else "1200","--repeats","1",
        "--settle-steps","0","--debug-views","--log-every","10",
        "--save-failure","--hand-coverage"],cwd=ROOT,check=True)


if __name__ == "__main__":
    main()
