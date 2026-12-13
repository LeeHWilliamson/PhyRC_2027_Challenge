#!/usr/bin/env python3
"""Offline audit of lower finger envelope vs recorded public-perception edge."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from tabletop_first_grasp import FirstGrasp
from robot_mask_model import RobotMaskModel

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",type=Path)
    p.add_argument("--model",type=Path,default=Path("output/dev_calibration/robot_mask_model.json"))
    args=p.parse_args()
    report=json.loads((args.trial/"report.json").read_text())
    d=report["diagnostics"]
    # Reuse the exact runtime envelope calculation without controller init.
    c=FirstGrasp.__new__(FirstGrasp)
    c.robot=int(d["active_robot"])
    c.physical=RobotMaskModel.load(args.model,0.)
    edge=float(d["edge_base_x_m"])
    out=[]
    for name in ("initial.npz","final.npz"):
        with np.load(args.trial/name,allow_pickle=False) as f:
            obs={k:np.asarray(f[k]) for k in ("joint_position","base_pose_world",
                "grasp_pose_base","fingertip_position_base")}
        c.transforms=c.physical.prepare(obs,check=False)
        b=c.lower_finger_bounds(obs)
        out.append(dict(snapshot=name,edge_base_x_m=edge,**b,
            origin_clearance_m=edge-b["tip_origin_base_m"][0],
            envelope_clearance_m=edge-b["hi_base_m"][0],
            public_pose_validation=c.physical.last_validation))
    print(json.dumps(dict(note="Initial estimated edge reused for audit; not a live edge measurement. AABBs are conservative.",snapshots=out),indent=2))

if __name__=="__main__": main()
