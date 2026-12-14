#!/usr/bin/env python3
"""Development-only public observation audit; no Isaac or controller changes."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from scipy.spatial import ConvexHull
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"participant"))
from dual_tabletop_navigation import NavigationGrid
from robot_mask_model import RobotMaskModel
from formation_turn import footprint
from geometry import rotation_wxyz

def load(path):
    with np.load(path,allow_pickle=False) as z: return dict(z)

def signed_box(p,lo,hi):
    d=np.maximum(lo-p,p-hi)
    return np.linalg.norm(np.maximum(d,0),axis=1)+np.minimum(np.max(d,axis=1),0)

def cloud(grid,obs,params,padding,model,center):
    g=NavigationGrid(center)
    g.robot_geometry=model
    g.observe(obs,np.asarray(params["head_base_from_optical"]),float(params.get("horizontal_fov_deg",70)),model.prepare(obs))
    return g

def analyze(trial,out,model_path):
    report=json.loads((trial/"report.json").read_text())
    d=report["diagnostics"]; params=report["params"]
    initial=load(trial/"initial.npz"); final=load(trial/"final.npz")
    trace=[json.loads(x) for x in (trial/"trace.jsonl").read_text().splitlines() if x.strip()]
    events=d.get("navigation_telemetry",{}).get("stall_events",[])
    active=d.get("active_robot")
    if active not in (0,1): active=events[-1]["robot"] if events else d["order"][0]
    active=int(active)
    out.mkdir(parents=True,exist_ok=False)
    center=np.mean(initial["base_pose_world"][:,:2],axis=0)
    physical=RobotMaskModel.load(model_path,0.)
    mask=RobotMaskModel.load(model_path,float(params.get("robot_mask_padding_m",.025)))
    pose=final["base_pose_world"][active]; rot=rotation_wxyz(pose[3:])
    trans=physical.prepare(final)[active]
    parts=footprint(physical,final)
    g=cloud(None,final,params,.025,mask,center)
    g.inflate(float(params.get("navigation_clearance_m",.26)),final["base_pose_world"][1-active,:2],.52)
    # Compare fresh cloud with initial, periodic observations, and actual
    # recorded supported replan clouds. No exact TTL reconstruction claimed.
    banks=[("final",g.obstacle_points,g.obstacle_sources)]
    for path in [trial/"initial.npz"]+sorted((trial/"observations").glob("*.npz")):
        obs=load(path); gg=cloud(None,obs,params,.025,mask,center)
        banks.append((path.stem,gg.obstacle_points,gg.obstacle_sources))
    for event in d.get("history",[]):
        p=np.asarray(event.get("current_supported_points_world_m",[]),float).reshape(-1,3)
        if len(p): banks.append(("replan_"+str(event["step"]),p,np.full((len(p),3),-1,int)))
    points=np.concatenate([b[1] for b in banks]); sources=np.concatenate([b[2] for b in banks])
    tags=np.concatenate([np.full(len(b[1]),b[0]) for b in banks])
    near=np.linalg.norm(points[:,:2]-pose[:2],axis=1)<1.2
    points,sources,tags=points[near],sources[near],tags[near]
    local=(points-pose[:3])@rot
    fresh=tags=="final"
    # Fixed measured orientation, short continuation of last stall waypoint.
    goal=np.asarray(events[-1]["waypoint_world_xy"] if events else pose[:2],float)
    delta=goal-pose[:2]; delta*=min(1.,.10/max(np.linalg.norm(delta),1e-12))
    rows=[]; samples=[]
    for link,name,lo,hi in physical.boxes:
        t=trans[link]
        distances=[]
        for f in np.linspace(0,1,11):
            q=(local-np.r_[f*delta,0.]@rot-t[:3,3])@t[:3,:3]
            distances.append(signed_box(q,lo,hi))
        dd=np.asarray(distances)
        def minimum(v): return float(v.min()) if v.size else None
        rows.append(dict(component=name,radial_extent_m=float(max(np.linalg.norm(v[:,:2]-pose[:2],axis=1).max() for n,v in parts[active] if n==name)),
            fresh_gap_m=minimum(dd[0,fresh]),historical_gap_m=minimum(dd[0,~fresh]),
            fresh_sweep_gap_m=minimum(dd[:,fresh]),historical_sweep_gap_m=minimum(dd[:,~fresh]),
            fresh_within_25mm=int(np.sum(dd[0,fresh]<=.025)),historical_within_25mm=int(np.sum(dd[0,~fresh]<=.025))))
        for j in np.flatnonzero(dd.min(axis=0)<=.025):
            samples.append([name,str(tags[j]),*map(int,sources[j]),*points[j].tolist(),float(dd[0,j]),float(dd[:,j].min())])
    with (out/"near_component_samples.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["component","frame","camera","u","v","x","y","z","gap_m","sweep_gap_m"]);w.writerows(samples)
    fig,ax=plt.subplots(figsize=(11,9))
    for cells,color,label in [(g.seen,"#dddddd","fresh ray coverage"),(g.blocked,"#f5b58b","fresh inflated grid"),(g.hits,"#6e302d","fresh hits")]:
        xy=g.origin+np.argwhere(cells)*g.res
        ax.scatter(*xy.T,s=5,c=color,marker="s",label=label)
    for i in (0,1):
        xy=np.asarray([r["state"]["base_pose_world"][i][:2] for r in trace])
        ax.plot(*xy.T,label=f"robot {i} actual",linewidth=2)
        for name,v in parts[i]:
            q=v[:,:2]; hull=ConvexHull(q)
            ax.add_patch(Polygon(q[hull.vertices],fill=False,edgecolor="purple" if i==active else "gray",linewidth=.8))
        ax.add_patch(Circle(final["base_pose_world"][i,:2],float(params.get("navigation_clearance_m",.26)),fill=False,linestyle="--",color="black"))
    for event in d.get("history",[]):
        if "path_world_xy" in event:
            xy=np.asarray(event["path_world_xy"]);ax.plot(*xy.T,color="blue",alpha=.25)
    for assignment in d.get("assignment",[]):
        ax.scatter(*assignment["goal_world_xy"],marker="*",s=150,c="green")
    ax.set_aspect("equal");ax.legend(loc="best");ax.set_title("Fresh map (not exact live TTL) / paths / articulated envelopes")
    fig.savefig(out/"navigation.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for ax,ij in zip(axes,[(0,1),(0,2),(1,2)]):
        a,b=ij
        ax.scatter(local[~fresh,a],local[~fresh,b],s=1,c="gray",alpha=.15,label="earlier observations")
        ax.scatter(local[fresh,a],local[fresh,b],s=3,c="black",alpha=.5,label="final observations")
        for name,v in parts[active]:
            q=((v-pose[:3])@rot)[:,[a,b]]
            hull=ConvexHull(q)
            col="magenta" if "finger" in name else "orange" if "wrist" in name else "steelblue"
            ax.add_patch(Polygon(q[hull.vertices],fill=False,edgecolor=col,linewidth=1))
        if ij==(0,1): ax.add_patch(Circle((0,0),float(params.get("navigation_clearance_m",.26)),fill=False,linestyle="--",color="black"))
        ax.set_xlim(-.8,.8);ax.set_ylim((-.8,.8) if b==1 else (-.05,1.7));ax.set_aspect("equal")
        ax.set_xlabel("base-local "+"XYZ"[a]+" (m)");ax.set_ylabel("base-local "+"XYZ"[b]+" (m)")
    axes[0].legend(fontsize=8);fig.suptitle(f"Robot {active}: fingers magenta, wrist orange, other geometry blue")
    fig.tight_layout();fig.savefig(out/"local_geometry.png",dpi=180);plt.close(fig)
    for k in (3,4):
        fig,ax=plt.subplots(figsize=(7,7));ax.imshow(final["rgb"][k])
        pix=np.array([[s[3],s[4]] for s in samples if s[1]=="final" and s[2]==k])
        if len(pix): ax.scatter(*pix.T,s=12,facecolors="none",edgecolors="red")
        ax.set_title("Final head depth points within 25 mm of box during proposed sweep");ax.axis("off")
        fig.savefig(out/f"head{k}.png",dpi=150);plt.close(fig)
    result=dict(seed=report.get("seed"),active_robot=active,reason=d.get("reason"),
        base_pose=pose.tolist(),navigation_radius_m=float(params.get("navigation_clearance_m",.26)),
        proposed_shift_world_m=delta.tolist(),fresh_points=int(fresh.sum()),historical_points=int((~fresh).sum()),
        observation_count=len(banks),components=rows,
        limitations="Unpadded link-local visual AABBs, not cooked collision shapes. Historical points may include stale artifacts; final mask can remove real contact-adjacent surfaces. Sweep is hypothetical straight translation toward last logged stall waypoint, not exact executed command. No collision proof from absent points. Fresh map is not original TTL map.")
    (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2),flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=[47,48,50,55])
    p.add_argument("--model",type=Path,default=ROOT/"output/dev_calibration/robot_mesh_model.json")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    results=[]
    for seed in args.seeds:
        name=f"seed_{seed:06d}"
        results.append(analyze(args.batch/name/"nav/trial_0000",args.output/name,args.model))
    (args.output/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
if __name__=="__main__": main()
