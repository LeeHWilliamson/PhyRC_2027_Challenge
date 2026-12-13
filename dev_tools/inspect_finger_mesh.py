#!/usr/bin/env python3
"""Offline public snapshot audit; no Isaac or private scene data."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from robot_mask_model import RobotMaskModel
from geometry import rotation_wxyz

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--snapshot",type=Path,nargs="+",required=True)
    args=p.parse_args()
    model=RobotMaskModel.load(args.model,0.)
    if not model.meshes: raise ValueError("Re-export the mesh-enabled model")
    for path in args.snapshot:
        with np.load(path,allow_pickle=False) as obs:
            t=model.prepare(obs)
            i=1
            pose=obs["base_pose_world"][i]; r=rotation_wxyz(pose[3:])
            tips=obs["fingertip_position_base"][i]@r.T+pose[:3]
            side=("left","right")[int(np.argmin(tips[:,2]))]
            names={prefix+side+"_link" for prefix in ("gripper_finger_","gripper_fingertip_","aruco_fingertip_")}
            rows=[]
            for representation in ("visible","collision"):
                for name,v in model.mesh_vertices(t[i],names,representation):
                    world=v@r.T+pose[:3]
                    rows.append(dict(component=name,representation=representation,vertices=len(v),
                        lowest_z_m=float(world[:,2].min()),forward_x_base_m=float(v[:,0].max())))
            boxes=[]
            for link,name,lo,hi in model.boxes:
                if name not in names: continue
                v=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
                a=t[i][link]; v=v@a[:3,:3].T+a[:3,3]
                boxes.append(dict(component=name,lowest_z_m=float((v@r[2]+pose[2]).min()),forward_x_base_m=float(v[:,0].max())))
            visible=[v for v in rows if v["representation"]=="visible"]
            if not visible or {v["component"] for v in visible}!={b["component"] for b in boxes}:
                raise ValueError("Incomplete visible finger mesh coverage")
            box_low=min(b["lowest_z_m"] for b in boxes)
            mesh_low=min(v["lowest_z_m"] for v in visible)
            box_x=max(b["forward_x_base_m"] for b in boxes)
            mesh_x=max(v["forward_x_base_m"] for v in visible)
            if mesh_low<box_low-1e-6 or mesh_x>box_x+1e-6:
                raise ValueError("Authored visible vertices outside original envelope")
            print(json.dumps(dict(snapshot=str(path),lower_side=side,
                box_lowest_z_m=box_low,mesh_lowest_z_m=mesh_low,
                box_downward_overestimate_m=mesh_low-box_low,
                box_forward_overestimate_m=box_x-mesh_x,
                boxes=boxes,mesh_components=rows),indent=2))
if __name__=="__main__": main()
