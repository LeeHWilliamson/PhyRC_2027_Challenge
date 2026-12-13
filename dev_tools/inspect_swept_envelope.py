#!/usr/bin/env python3
"""Offline swept-envelope failure inspection using saved public observations.

No simulation, policy modification or checkpoint restore. The original
controller may use a cloud cached up to nine steps earlier; reconstruction
from final.npz is therefore approximate, not necessarily the exact rejection.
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
from geometry import rotation_wxyz, world_to_base
from inspect_local_occupancy import ppm

COLORS={"column":[255,50,50],"arm":[255,150,0],"wrist":[255,0,220],
        "finger_0":[0,255,255],"finger_1":[50,255,70]}

def source_pixels(obs,matrix,hfov):
    # Reconstruct all sampled points in precisely Grid.observe's order.
    points=[]; pixels=[]
    for i in (0,1):
        k=i+3
        z=obs["depth"][k,...,0]
        valid=obs["depth_valid"][k,...,0].astype(bool)&np.isfinite(z)&(z>.08)&(z<8.)
        v,u=np.nonzero(valid[::3,::3]); v*=3; u*=3
        h,w=z.shape; f=w/(2*np.tan(np.deg2rad(hfov)/2))
        d=z[v,u]
        p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
        pose=obs["base_pose_world"][i]
        p=(p@matrix[:3,:3].T+matrix[:3,3])@rotation_wxyz(pose[3:]).T+pose[:3]
        points.extend(p.tolist())
        pixels.extend(zip([k]*len(u),u.tolist(),v.tolist()))
    lookup={}
    for p,pix in zip(points,pixels):
        lookup.setdefault(tuple(p),[]).append(pix)
    return lookup

def inspect(obs,center,goal,helper,holder,matrix,out,label,phase):
    grid=Grid(center,half=2.,local_height_aware=True)
    grid.observe(obs,matrix,70.)
    grid.inflate(.19,obs["base_pose_world"][holder,:2],.45)
    p=grid.obstacle_points
    pose=obs["base_pose_world"][helper]
    r=rotation_wxyz(pose[3:])
    local_mid=np.mean(obs["fingertip_position_base"][helper],axis=0)
    e=world_to_base(goal,pose)-local_mid
    if phase=="lateral":
        shift=np.r_[r[:2,1]*e[1],0.]
        lift=extension=0.
    else:
        shift=np.zeros(3); lift=float(e[2]); extension=float(e[0])
    g=np.asarray(obs["grasp_pose_base"][helper,:3],float)
    tips=np.asarray(obs["fingertip_position_base"][helper],float)
    root=np.array([.06,g[1],g[2]])
    samples=np.linspace(0,1,max(3,int(np.ceil((np.linalg.norm(shift)+abs(lift)+abs(extension))/.02))+1))
    all_hits={name:np.zeros(len(p),bool) for name in COLORS}
    first={}
    order=list(COLORS)
    first_rejection=None
    rows=[]
    for t in samples:
        local=(p-pose[:3]-t*shift)@r
        dz=np.array([0.,0.,t*lift]); dg=dz+np.array([t*extension,0.,0.])
        masks={
            "column":(np.linalg.norm(local[:,:2],axis=1)<.18)&(local[:,2]>=.32)&(local[:,2]<1.65),
            "arm":grid.capsule_mask(local,root+dz,g+dg,.095),
            "wrist":np.linalg.norm(local-g-dg,axis=1)<.12,
            "finger_0":grid.capsule_mask(local,g+dg,tips[0]+dg,.065),
            "finger_1":grid.capsule_mask(local,g+dg,tips[1]+dg,.065)}
        for name in order:
            mask=masks[name]
            if not mask.any(): continue
            if first_rejection is None:
                first_rejection=dict(component=name,fraction=float(t),
                    base_displacement_m=float(t*np.linalg.norm(shift)),points=int(mask.sum()))
            first.setdefault(name,float(t))
            all_hits[name]|=mask
    production_clear=bool(grid.swept_arm_clear(obs,helper,shift,lift,extension))
    lookup=source_pixels(obs,matrix,70.)
    images={k:np.asarray(obs["rgb"][k],dtype=np.uint8).copy() for k in (3,4)}
    for k,im in images.items(): ppm(out/f"{label}_head{k-3}_original.ppm",im)
    per_component={}
    unique=np.zeros(len(p),bool)
    unmatched=0
    for name,mask in all_hits.items():
        unique|=mask
        q=p[mask]
        per_component[name]=dict(points=int(mask.sum()),first_fraction=first.get(name),
            height_range_m=[float(q[:,2].min()),float(q[:,2].max())] if len(q) else None,
            world_bounds_m=[q.min(axis=0).tolist(),q.max(axis=0).tolist()] if len(q) else None)
        # Individual overlays preserve component identity even if masks overlap.
        overlays={k:np.asarray(obs["rgb"][k],dtype=np.uint8).copy() for k in (3,4)}
        counts={3:0,4:0}
        for idx in np.flatnonzero(mask):
            pix=lookup.get(tuple(p[idx]),[])
            if not pix: unmatched+=1
            for k,u,v in pix:
                for im in (images[k],overlays[k]):
                    h,w=im.shape[:2]
                    im[max(0,v-2):min(h,v+3),max(0,u-2):min(w,u+3)]=COLORS[name]
                counts[k]+=1
                rows.append([name,k,u,v,*map(float,p[idx]),first[name]])
        per_component[name]["source_pixel_counts"]={str(k):v for k,v in counts.items()}
        if len(q):
            for k,im in overlays.items(): ppm(out/f"{label}_head{k-3}_{name}.ppm",im)
    for k,im in images.items(): ppm(out/f"{label}_head{k-3}_collisions.ppm",im)
    with (out/f"{label}_collisions.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["component","camera","u","v","world_x","world_y","world_z","component_first_fraction"])
        writer.writerows(rows)
    # Orthographic top-down and helper-local side views, with observed
    # points, implicated samples and sampled swept centerlines.
    for view in ("top","side"):
        local=(p-pose[:3])@r
        axes=(0,1) if view=="top" else (0,2)
        origin=np.array([-.6,-.9]) if view=="top" else np.array([-.6,-.05])
        resolution=.004
        size=(600,450)
        im=np.full((size[1],size[0],3),[35,40,48],np.uint8)
        def draw(q,color,radius=1):
            q=np.atleast_2d(q)[:,axes]
            uv=np.rint((q-origin)/resolution).astype(int)
            for x,y in uv:
                y=size[1]-1-y
                if 0<=x<size[0] and 0<=y<size[1]:
                    im[max(0,y-radius):min(size[1],y+radius+1),max(0,x-radius):min(size[0],x+radius+1)]=color
        draw(local,[120,125,135])
        shift_local=shift@r
        for t in samples:
            dz=np.array([0.,0.,t*lift]); dg=dz+np.array([t*extension,0.,0.])
            draw(np.linspace(root+dz,g+dg,40)+t*shift_local,[80,150,250])
            draw(np.vstack((g+dg,tips+dg))+t*shift_local,[80,150,250],2)
        for name,mask in all_hits.items(): draw(local[mask],COLORS[name],3)
        ppm(out/f"{label}_{view}.ppm",im)
    return dict(snapshot=label,phase=phase,helper=helper,holder=holder,
        pregrasp_error_base_m=e.tolist(),proposed_base_shift_world_m=shift.tolist(),
        proposed_lift_m=lift,proposed_extension_m=extension,
        sweep_fractions=samples.tolist(),supported_points=len(p),
        elevated_points=len(grid.elevated_points),unsupported_samples=grid.unsupported_samples,
        wrist_filtered=grid.wrist_filtered,production_clear=production_clear,
        reconstructed_clear=not bool(unique.any()),
        first_rejection=first_rejection,unique_colliding_points=int(unique.sum()),
        components=per_component,unmatched_component_points=unmatched)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trial",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    report=json.loads((args.trial/"report.json").read_text())
    d=report["diagnostics"]
    helper=int(d["robot"]); holder=int(d["holder"])
    goal=np.asarray(d["pregrasp_goal_world_m"],float)
    phase=d["failed_phase"]
    if phase not in ("lateral","extend"):
        ap.error("Expected lateral or extend failure")
    matrix=np.asarray(report["params"]["head_base_from_optical"],float)
    with np.load(args.trial/"initial.npz",allow_pickle=False) as f:
        initial={k:f[k] for k in f.files}
    with np.load(args.trial/"final.npz",allow_pickle=False) as f:
        final={k:f[k] for k in f.files}
    center=initial["base_pose_world"][helper,:2]
    args.output.mkdir(parents=True,exist_ok=False)
    result=dict(development_only=True,trial=str(args.trial),original_reason=d.get("reason"),
        limitation="Final snapshot is after the rejection; the original cloud may have been cached up to nine controller steps earlier. A fresh reconstruction may not reproduce the exact rejection. Component labels describe the predicted robot envelope, not the identity of the observed object.",
        colors=COLORS,final=inspect(final,center,goal,helper,holder,matrix,args.output,"final",phase))
    (args.output/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
