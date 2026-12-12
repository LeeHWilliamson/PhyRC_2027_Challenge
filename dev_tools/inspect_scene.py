#!/usr/bin/env python3
"""Human-only checkpoint inspection. Never import into a submitted policy.
Reads privileged scene geometry exclusively for local debugging. No actions,
no changes to geometry, no policy input or training output.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/PhyRC_Sim"))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slot",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if not args.slot.is_file(): p.error("Checkpoint not found")
    if args.output.exists(): p.error("Output already exists")
    from Policy.environment import DressingEnv
    env=DressingEnv(initial_slot=args.slot.resolve(),max_episode_steps=10)
    try:
        from pxr import Usd, UsdGeom
        obs,_=env.reset(seed=0)
        cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
        def bounds(path):
            prim=env.stage.GetPrimAtPath(path)
            if not prim: return {"path":path,"missing":True}
            box=cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if box.IsEmpty(): return {"path":path,"empty":True}
            lo=np.asarray(box.GetMin(),float); hi=np.asarray(box.GetMax(),float)
            return {"path":path,"min_xyz_m":lo.tolist(),"max_xyz_m":hi.tolist(),
                    "center_xyz_m":((lo+hi)/2).tolist(),"size_xyz_m":(hi-lo).tolist()}
        item=next(i for i in env.sensors.items if i["spec"]["id"]=="overview")
        mat=np.asarray(item["fixed_pose"],float)
        right=mat[:2,0].copy(); right/=np.linalg.norm(right)
        toward=mat[:2,2].copy(); toward/=np.linalg.norm(toward)
        tables=[bounds("/World/garment_table_%d"%i) for i in range(len(env.backend.tables))]
        human=bounds(str(env.backend.human.prim_path))
        chair=bounds("/World/Chair")
        poses=np.asarray(obs["base_pose_world"],float)
        report={"development_only":True,"slot":str(args.slot),
                "overview":{"world_from_usd_camera":mat.tolist(),"eye_world_m":mat[:3,3].tolist(),
                            "screen_right_world_xy":right.tolist(),"toward_camera_world_xy":toward.tolist()},
                "human":human,"chair":chair,"tables":tables,"robot_base_poses_world":poses.tolist(),
                "candidate_translation_legs_world_m":[right.tolist(),toward.tolist()]}
        # Approximate swept base-disc clearance from XY obstacle AABBs.
        # Negative means overlap; positive is estimated clearance, not proof of safety.
        obstacles=[x for x in tables+[human,chair] if "min_xyz_m" in x]
        radius=.25
        checks=[]
        offset=np.zeros(2)
        for i,leg in enumerate((right,toward)):
            for j,pose in enumerate(poses):
                pts=pose[:2]+offset+np.linspace(0,1,201)[:,None]*leg
                for ob in obstacles:
                    lo=np.array(ob["min_xyz_m"][:2]); hi=np.array(ob["max_xyz_m"][:2])
                    gap=np.maximum(np.maximum(lo-pts,pts-hi),0.)
                    dist=np.linalg.norm(gap,axis=1)-radius
                    k=int(np.argmin(dist))
                    checks.append({"leg":i+1,"robot":j,"obstacle":ob["path"],
                                   "approx_min_clearance_m":float(dist[k]),"at_fraction":k/200})
            offset+=leg
        report["approx_base_radius_m"]=radius
        report["clearance_checks"]=checks
        report["clearance_limitations"]="Conservative XY AABB and assumed base disc only; excludes arms, garment, walls and tracking errors."
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(json.dumps(report,indent=2,allow_nan=False),flush=True)
    finally:
        env.close()

if __name__=="__main__":
    main()
