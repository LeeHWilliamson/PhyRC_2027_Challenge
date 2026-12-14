"""Replay sparse same-trial public RGB-D observations through G7 hand fusion."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from human_approach import HumanApproach
from policy import calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations",type=Path)
    args = parser.parse_args()
    controller = HumanApproach(calibration())
    for path in sorted(args.observations.glob("[0-9]*.npz")):
        tick = int(path.stem)
        if tick % 40:
            continue
        with np.load(path, allow_pickle=False) as data:
            obs = {key:data[key] for key in ("rgb","depth","depth_valid","base_pose_world",
                "grasp_pose_base","joint_position","fingertip_position_base")}
        controller.total = tick
        estimate = controller.estimate(obs)
        if tick == 0 and estimate is None:
            raise ValueError("G7 would reject initial orientation")
        if estimate is not None:
            head, forward = estimate
            if tick == 0:
                initial = head, forward
            if np.linalg.norm(head-initial[0])>.25 or forward@initial[1]<np.cos(np.deg2rad(35)):
                raise ValueError("G7 would reject conflicting orientation")
    if 0 not in controller.hands.frames:
        raise ValueError("Missing initial public frame")
    print(json.dumps(controller.hands.report(),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
