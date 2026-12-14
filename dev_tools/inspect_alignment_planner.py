"""Offline G8 planning audit using saved public RGB-D only."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from alignment_planner import search
from dressing_alignment import alignment_target
from garment_opening import inspect_opening
from occupancy_nav import Grid
from approach_mapping import shaded_fabric_mask
from robot_mask_model import RobotMaskModel

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("obs","calibration","model","hands","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    cal=json.loads(args.calibration.read_text()); hands=json.loads(args.hands.read_text())
    if hands.get("status")!="provisional" or len(hands.get("hands",[]))!=2:
        p.error("Need same-episode provisional bilateral hand report")
    with np.load(args.obs,allow_pickle=False) as z: obs=dict(z)
    matrix=np.asarray(cal["head_base_from_optical"],float); hfov=float(cal.get("horizontal_fov_deg",70))
    model=RobotMaskModel.load(args.model,.025)
    rim,_=inspect_opening(obs,matrix,hfov,model)
    if rim["status"]!="provisional": p.error("No unique rim")
    center=np.asarray(rim["grasp_center_world_m"])
    h=np.asarray([x["center_world_m"] for x in hands["hands"]])
    theta,target,desired,_=alignment_target(rim["selected"],h,hands["head_proxy_world_m"],center)
    grid=Grid(center[:2],res=.05,half=3.,local_height_aware=True)
    grid.robot_geometry=model; grid.fabric_mask_fn=shaded_fabric_mask
    prepared=model.prepare(obs,runtime=True)
    if model.runtime_hold: p.error("Robot FK mismatch")
    grid.observe(obs,matrix,hfov,prepared)
    points=grid.obstacle_points
    rows,feasible=search(obs,RobotMaskModel.load(args.model,0.),points,theta,target,target[2]-center[2])
    args.output.mkdir(parents=True,exist_ok=False)
    fixed=[r for r in feasible if not any(r["extension_delta_m"])]
    adjustable=[r for r in feasible if any(r["extension_delta_m"])]
    def compact(r): return {k:v for k,v in r.items() if k!="path"}
    report=dict(candidates=len(rows),feasible=len(feasible),fixed_feasible=len(fixed),
                adjustable_feasible=len(adjustable),initial_extension_m=np.asarray(obs["joint_position"])[:,4:8].sum(1).tolist(),
                target_grasp_center_world_m=target.tolist(),target_rim_world_m=desired.tolist(),
                rotation_deg=float(np.degrees(theta)),best_fixed=compact(fixed[0]) if fixed else None,
                best_adjustable=compact(adjustable[0]) if adjustable else None,
                top=[compact(r) for r in feasible[:10]],
                rejections=[compact(r) for r in rows if r["status"]!="feasible"])
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (args.output/"plans.json").write_text(json.dumps(feasible,allow_nan=False))
    for label,group in (("fixed",fixed[:1]),("adjustable",adjustable[:3])):
        for idx,row in enumerate(group):
            im=Image.new("RGB",(1000,1000),(32,35,40)); d=ImageDraw.Draw(im)
            def pix(x):
                x=(np.asarray(x)[:2]-center[:2])*180
                return float(500+x[0]),float(500-x[1])
            for pt in points:
                x,y=pix(pt)
                col=(180,170,150) if pt[2]<.32 else (100,100,110)
                d.point((x,y),fill=col)
            path=row["path"]
            for i,col in enumerate(((60,220,255),(255,150,70))):
                d.line([pix(q["bases"][i]) for q in path],fill=col,width=3)
                d.line([pix(q["tips"][i]) for q in path],fill=col,width=1)
                for j in np.unique(np.linspace(0,len(path)-1,6).astype(int)):
                    x,y=pix(path[j]["bases"][i]); radius=.22*180
                    d.rectangle((x-radius,y-radius,x+radius,y+radius),outline=col,width=2)
                    d.text((x,y),str(j),fill=col)
            for x in h:
                u,v=pix(x); d.ellipse((u-6,v-6,u+6,v+6),fill=(255,80,180))
            u,v=pix(desired); d.ellipse((u-6,v-6,u+6,v+6),fill=(80,255,100))
            d.text((15,15),f"{label} {idx}: before rotation {row['fraction']:.2f} | ext {row['extension_delta_m']}",fill="white")
            d.text((15,35),"Square base envelopes; thin lines grasp paths; pink hands; green rim target",fill="white")
            im.save(args.output/f"{label}_{idx}.png")
    print(json.dumps({k:v for k,v in report.items() if k!="rejections"},indent=2))

if __name__=="__main__":
    main()
