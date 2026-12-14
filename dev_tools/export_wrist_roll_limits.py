#!/usr/bin/env python3
"""Export static authored wrist-roll joint limits; never opens a task scene."""
import argparse
import json
import math
from pathlib import Path

def main():
    from pxr import Usd, UsdPhysics
    p=argparse.ArgumentParser()
    p.add_argument("--asset",type=Path,default=Path("../RCareWorld-2.0/assets/robots/stretch_4/stretch_4.usd"))
    p.add_argument("--output",type=Path,default=Path("/output/dev_calibration/wrist_roll_limits.json"))
    args=p.parse_args()
    stage=Usd.Stage.Open(str(args.asset.resolve()))
    if not stage: raise RuntimeError("Cannot open published robot asset")
    joints=[UsdPhysics.RevoluteJoint(q) for q in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies())
            if q.GetName()=="wrist_roll_joint" and q.IsA(UsdPhysics.RevoluteJoint)
            and UsdPhysics.Joint(q).GetJointEnabledAttr().Get() is not False]
    if len(joints)!=1: raise RuntimeError("Expected unique enabled authored wrist-roll joint")
    j=joints[0]
    lo=float(j.GetLowerLimitAttr().Get()); hi=float(j.GetUpperLimitAttr().Get())
    if not (math.isfinite(lo) and math.isfinite(hi) and lo<hi):
        raise RuntimeError("No finite authored roll limits; inspect public robot specification")
    result=dict(wrist_roll_limits_deg=[lo,hi],source=str(args.asset),joint=str(j.GetPath()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result),flush=True)

if __name__=="__main__":
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True})
    try: main()
    finally: app.close()
