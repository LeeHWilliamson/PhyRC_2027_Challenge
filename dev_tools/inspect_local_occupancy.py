#!/usr/bin/env python3
"""Offline developer diagnostic of a failed seam_pregrasp trial.

Uses saved public RGB-D observations only. No Isaac startup, policy actions,
or simulator state changes. Final observation is one step after the rejected
occupancy check, so the reproduction may differ at cell boundaries.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"participant"))
from occupancy_nav import Grid
from geometry import rotation_wxyz
from perception import blue_mask,gold_mask

def ppm(path,im):
    im=np.ascontiguousarray(im,dtype=np.uint8)
    h,w=im.shape[:2]
    with path.open("wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(im.tobytes())

def inspect(obs,center,dest,helper,holder,matrix,hfov,radius,out,label):
    grid=Grid(center,half=2.)
    grid.observe(obs,matrix,hfov)
    grid.inflate(radius,obs["base_pose_world"][holder,:2],.45)
    start=obs["base_pose_world"][helper,:2]
    a,b=grid.cell(start),grid.cell(dest)
    cells=list(dict.fromkeys(grid.line(a,b)))
    blocked=[c for c in cells if grid.inside(c) and grid.blocked[c]]
    sources=np.argwhere(grid.hits)
    # Exact inverse of Grid.inflate: identify each raw hit whose integer
    # offset is inside the same disk used by the production implementation.
    contributors={}
    for c in blocked:
        dist=np.linalg.norm(sources-np.asarray(c),axis=1)*grid.res
        contributors[c]={tuple(q) for q in sources[dist<=radius]}
    responsible=set().union(*contributors.values()) if contributors else set()
    rows=[]; cameras=[]
    for i in (0,1):
        k=i+3
        rgb=np.asarray(obs["rgb"][k],dtype=np.uint8)
        z=obs["depth"][k,...,0]
        valid=obs["depth_valid"][k,...,0].astype(bool)&np.isfinite(z)&(z>.08)&(z<8.)
        v,u=np.nonzero(valid[::3,::3]); v*=3; u*=3
        h,w=z.shape; f=w/(2*np.tan(np.deg2rad(hfov)/2))
        d=z[v,u]
        p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
        pose=obs["base_pose_world"][i]
        p=(p@matrix[:3,:3].T+matrix[:3,3])@rotation_wxyz(pose[3:]).T+pose[:3]
        fabric=(blue_mask(rgb)|gold_mask(rgb))[v,u]
        robot=grid.robot_mask(p,obs)
        obstacle=(p[:,2]>.045)&(p[:,2]<1.65)&~robot&~fabric
        q=np.rint((p[:,:2]-grid.origin)/grid.res).astype(int)
        inside=np.all((q>=0)&(q<grid.n),axis=1)
        selected=np.array([tuple(c) in responsible for c in q],dtype=bool)&obstacle&inside
        # Keep source RGB visible with colored 3x3 markers centered on
        # the actual sampled pixels. Cyan low, orange mid, magenta high.
        overlay=rgb.copy()
        for j in np.flatnonzero(selected):
            x,y=int(u[j]),int(v[j])
            height=float(p[j,2])
            color=[0,255,255] if height<.32 else ([255,145,0] if height<.75 else [255,0,220])
            overlay[max(0,y-1):min(h,y+2),max(0,x-1):min(w,x+2)]=color
            rows.append([k,x,y,*map(float,p[j]),*map(int,q[j]),*map(int,rgb[y,x,:3])])
        ppm(out/f"{label}_head{i}_original.ppm",rgb)
        ppm(out/f"{label}_head{i}_contributors.ppm",overlay)
        heights=p[selected,2]
        cameras.append(dict(camera=k,contributing_points=int(selected.sum()),
             height_min_m=float(heights.min()) if len(heights) else None,
             height_max_m=float(heights.max()) if len(heights) else None,
             below_32cm=int((heights<.32).sum()),
             between_32_and_75cm=int(((heights>=.32)&(heights<.75)).sum()),
             above_75cm=int((heights>=.75).sum())))
    with (out/f"{label}_contributors.csv").open("w",newline="") as f:
        wr=csv.writer(f); wr.writerow(["camera","u","v","world_x","world_y","world_z","cell_x","cell_y","red","green","blue"]); wr.writerows(rows)
    im=np.full((grid.n,grid.n,3),[55,60,68],np.uint8)
    im[grid.seen]=[220,225,230]; im[grid.blocked]=[240,176,125]
    im[grid.holder_exclusion]=[175,125,210]; im[grid.hits]=[80,40,35]
    for c in responsible: im[c]=[255,0,100]
    # Upscale before drawing the path to retain the raw map cell colors.
    scale=10
    im=np.repeat(np.repeat(im.transpose(1,0,2)[::-1],scale,0),scale,1)
    def xy(c):
        return np.array([c[0]*scale+scale//2,(grid.n-1-c[1])*scale+scale//2])
    def dot(p,color,r=3):
        x,y=map(int,p)
        im[max(0,y-r):min(len(im),y+r+1),max(0,x-r):min(im.shape[1],x+r+1)]=color
    for t in np.linspace(0,1,100): dot((1-t)*xy(a)+t*xy(b),[0,220,255],1)
    dot(xy(a),[0,60,255]); dot(xy(b),[0,230,60])
    dot(xy(grid.cell(obs["base_pose_world"][holder,:2])),[100,0,220],5)
    ppm(out/f"{label}_map.ppm",im)
    return dict(snapshot=label,start_world_xy=start.tolist(),destination_world_xy=dest.tolist(),
        start_cell=list(map(int,a)),destination_cell=list(map(int,b)),
        clear=bool(grid.clear(a,b,escape=True)),
        self_filtered_samples=grid.self_filtered,
        cells=[dict(cell=list(map(int,c)),world_xy=grid.world(c).tolist(),
                    raw_hit=bool(grid.hits[c]),blocked=bool(grid.blocked[c]),
                    holder_exclusion=bool(grid.holder_exclusion[c]),
                    contributing_raw_cells=[list(map(int,q)) for q in sorted(contributors.get(c,set()))])
               for c in cells if grid.inside(c)],
        contributing_raw_cells=len(responsible),camera_statistics=cameras)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    report=json.loads((args.trial/"report.json").read_text())
    d=report["diagnostics"]
    dest=np.asarray(d["lateral_destination_world_xy"])
    helper=int(d["robot"]); holder=int(d["holder"])
    params=report["params"]
    matrix=np.asarray(params["head_base_from_optical"],float)
    # SeamPregrasp creates its grid at the initial helper base position.
    with np.load(args.trial/"initial.npz",allow_pickle=False) as f:
        initial={k:f[k] for k in f.files}
    with np.load(args.trial/"final.npz",allow_pickle=False) as f:
        final={k:f[k] for k in f.files}
    center=initial["base_pose_world"][helper,:2]
    args.output.mkdir(parents=True,exist_ok=False)
    results=[inspect(obs,center,dest,helper,holder,matrix,70.,.19,args.output,label)
             for label,obs in (("initial",initial),("final",final))]
    result=dict(development_only=True,trial=str(args.trial),radius_m=.19,grid_resolution_m=.05,
                original_blocked_cells=d.get("lateral_blocked_cells"),snapshots=results,
                limitation="Final snapshot follows the rejected check by one environment step. Initial map is a comparison, not a reconstruction of an earlier check. Camera pixels show sampled observations, not object identity.",
                legend={"map":{"dark_gray":"unknown","light_gray":"seen","orange":"inflated obstacle","purple":"holder exclusion","brown":"raw hit","pink":"contributing raw hit","blue":"helper","green":"destination","cyan":"requested path"},
                        "camera":{"cyan":"height < 0.32 m","orange":"0.32 to 0.75 m","magenta":"height >= 0.75 m"}})
    (args.output/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
