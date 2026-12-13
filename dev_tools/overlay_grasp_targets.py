#!/usr/bin/env python3
"""Development-only target overlays on saved public RGB images; no simulator."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from geometry import rotation_wxyz

def project(points,pose,matrix,h,w,hfov):
    optical=((points-pose[:3])@rotation_wxyz(pose[3:])-matrix[:3,3])@matrix[:3,:3]
    f=w/(2*np.tan(np.deg2rad(hfov/2)))
    uv=np.full((len(points),2),np.nan)
    good=optical[:,2]>0
    uv[good]=optical[good,:2]/optical[good,2,None]*f+[w/2,h/2]
    return uv,optical[:,2]

def marker(im,uv,color,ring=False):
    h,w=im.shape[:2]
    if not np.isfinite(uv).all(): return False
    x,y=np.rint(uv).astype(int)
    if not (0<=x<w and 0<=y<h): return False
    yy,xx=np.ogrid[:h,:w]
    d=(xx-x)**2+(yy-y)**2
    if ring:
        im[(d>=16)&(d<=49)]=[0,0,0]
        im[(d>=25)&(d<=36)]=color
    else:
        im[d<=25]=[0,0,0]
        im[d<=9]=color
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",type=Path)
    args=p.parse_args()
    report=json.loads((args.trial/"report.json").read_text())
    targets=np.asarray(report["diagnostics"]["targets_world_m"],float)
    matrix=np.asarray(report["params"]["head_base_from_optical"],float)
    hfov=float(report["params"].get("horizontal_fov_deg",70.))
    colors=[[0,255,255],[255,80,220]]
    out=args.trial/"grasp_overlays"
    out.mkdir(exist_ok=True)
    rows=[]
    for stage in ("initial","final"):
        with np.load(args.trial/(stage+".npz"),allow_pickle=False) as obs:
            for i in (0,1):
                pose=obs["base_pose_world"][i]
                im=np.asarray(obs["rgb"][i+3,:,:,:3],dtype=np.uint8).copy()
                h,w=im.shape[:2]
                tips=np.asarray(obs["fingertip_position_base"])
                mids=np.array([tips[j].mean(axis=0)@rotation_wxyz(obs["base_pose_world"][j,3:]).T+
                    obs["base_pose_world"][j,:3] for j in (0,1)])
                uv,z=project(np.concatenate([targets,mids]),pose,matrix,h,w,hfov)
                for k,point in enumerate(uv):
                    drawn=marker(im,point,colors[k%2],ring=k>=2)
                    rows.append(dict(stage=stage,camera=i+3,robot=k%2,
                        kind="target" if k<2 else "tip_midpoint",
                        uv=point.tolist() if np.isfinite(point).all() else None,
                        optical_depth_m=float(z[k]),in_frame=drawn))
                path=out/f"{stage}_head{i}.ppm"
                with path.open("wb") as f:
                    f.write(f"P6\n{w} {h}\n255\n".encode())
                    f.write(im.tobytes())
                print(path)
    (out/"projection.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    print("Cyan: robot 0; magenta: robot 1. Filled dot: target; ring: measured tip midpoint. Projections can be occluded.")

if __name__=="__main__": main()
