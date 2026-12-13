#!/usr/bin/env python3
"""Validate the static robot FK against saved PUBLIC observations, without Isaac.

Optional failure report is used only for offline regression of recorded obstacle
points. Neither report nor snapshot becomes a policy input or action target.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from robot_mask_model import RobotMaskModel
from occupancy_nav import Grid
from geometry import rotation_wxyz

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--snapshot",type=Path,nargs="+",required=True,
                   help="Public initial.npz and/or final.npz; last is matched to failure report")
    p.add_argument("--failure-report",type=Path)
    p.add_argument("--expect-all-filtered",action="store_true")
    p.add_argument("--padding",type=float,default=.025)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.expect_all_filtered and not args.failure_report:
        p.error("--expect-all-filtered requires --failure-report")
    model=RobotMaskModel.load(args.model,args.padding)
    result=dict(model_sha256=model.model_sha256,asset_sha256=model.source,
                padding_m=model.padding,moving_box_count=len(model.boxes),snapshots=[])
    okay=True
    for path in args.snapshot:
        with np.load(path,allow_pickle=False) as f:
            obs={k:np.asarray(f[k]) for k in ("joint_position","grasp_pose_base",
                "fingertip_position_base","base_pose_world")}
        transforms=model.prepare(obs,check=False)
        valid=all(max(v["grasp_error_m"],*v["fingertip_errors_m"])<=.025 and
                  v["grasp_orientation_error_deg"]<=5. for v in model.last_validation)
        okay &= valid
        result["snapshots"].append(dict(path=str(path),public_pose_validation=model.last_validation,valid=valid))
    if args.failure_report:
        report=json.loads(args.failure_report.read_text())
        d=report["diagnostics"]
        events=[e for e in d["history"] if e.get("obstacle_source_samples")]
        if not events: raise ValueError("No recorded blocking samples in report")
        event=events[-1]
        samples=event["obstacle_source_samples"]
        step=report["steps"]
        if any(s["observation_step"]!=step or s["age_steps"]!=0 for s in samples):
            raise ValueError("Use a matching observation snapshot: this regression requires fresh final-step samples")
        points=np.asarray([s["world_xyz_m"] for s in samples],float)
        grid=Grid([0.,0.])
        old=grid.robot_mask(points,obs)
        entries=[dict(world_xyz_m=s["world_xyz_m"],camera_index=s["camera_index"],
                      pixel_uv=s["pixel_uv"],legacy_filtered=bool(old[i]),matches=[])
                 for i,s in enumerate(samples)]
        for j,base in enumerate(obs["base_pose_world"]):
            local=(points-base[:3])@rotation_wxyz(base[3:])
            reported=np.asarray([s["point_in_robot_base_frames_m"][j] for s in samples])
            if not np.allclose(local,reported,atol=.005,rtol=0):
                raise ValueError("Snapshot robot frame does not match recorded obstacle sample frame")
            names=[("base",grid.base_mask(local)),("column",grid.column_mask(local)),
                   ("head",grid.head_mask(local))]
            names.extend(model.component_masks(local,transforms[j]))
            for i,entry in enumerate(entries):
                matches=sorted({name for name,mask in names if mask[i]})
                if matches: entry["matches"].append(dict(robot=j,components=matches))
        for entry in entries: entry["new_filtered"]=bool(entry["matches"])
        count=sum(e["new_filtered"] for e in entries)
        result["failure_regression"]=dict(step=step,point_count=len(entries),
            legacy_filtered=int(old.sum()),new_filtered=count,
            all_filtered=count==len(entries),samples=entries)
        if args.expect_all_filtered: okay &= count==len(entries)
    result["passed"]=bool(okay)
    output=json.dumps(result,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(output+"\n")
    print(output,flush=True)
    if not okay: raise SystemExit(1)

if __name__=="__main__": main()
