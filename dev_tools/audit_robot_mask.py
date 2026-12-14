#!/usr/bin/env python3
"""CPU-only development audit. Overlays are predictions, not ground truth."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from stage_runner import ROOT, write_json, repo_revision, sha
from benchmark_navigation import plain, load_observation
from dual_tabletop_navigation import NavigationGrid
from robot_mask_model import RobotMaskModel
from geometry import rotation_wxyz
from perception import blue_mask, gold_mask

def ppm(path, rgb):
    h,w=rgb.shape[:2]
    with path.open("wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(np.ascontiguousarray(rgb,dtype=np.uint8).tobytes())

def audit(obs, model, models, matrix, hfov, folder, label, stride):
    prepared=model.prepare(obs,runtime=True)
    variants=[m.prepare(obs,runtime=True) for m in models]
    grid=NavigationGrid(np.mean(obs["base_pose_world"][:,:2],axis=0))
    grid.robot_geometry=model
    # Production grid gives supported retained pixel provenance at stride 3.
    if not model.runtime_hold:
        grid.observe(obs,matrix,hfov,prepared)
    results=[]
    for i in (0,1):
        k=i+3
        rgb=np.asarray(obs["rgb"][k],np.uint8)
        z=obs["depth"][k,...,0]
        valid=obs["depth_valid"][k,...,0].astype(bool)&np.isfinite(z)&(z>.08)&(z<8.)
        v,u=np.nonzero(valid[::stride,::stride]); v*=stride; u*=stride
        h,w=z.shape
        f=w/(2*np.tan(np.deg2rad(hfov)/2))
        d=z[v,u]
        p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
        pose=obs["base_pose_world"][i]
        p=(p@matrix[:3,:3].T+matrix[:3,3])@rotation_wxyz(pose[3:]).T+pose[:3]
        fabric=(blue_mask(rgb)|gold_mask(rgb))[v,u]
        masks=[]; component_counts={}
        for j,base in enumerate(obs["base_pose_world"]):
            local=(p-base[:3])@rotation_wxyz(base[3:])
            fixed=grid.base_mask(local)|grid.column_mask(local)|grid.head_mask(local)
            mask=fixed.copy()
            for name,inside in model.component_masks(local,prepared[j]):
                mask|=inside
                component_counts[f"robot{j}/{name}"]=int(inside.sum())
            masks.append(mask)
        actual=grid.robot_mask(p,obs,prepared)
        if not np.array_equal(actual,masks[0]|masks[1]):
            raise RuntimeError("Audit mask differs from production")
        height=(p[:,2]>.045)&(p[:,2]<1.65)
        cells=np.rint((p[:,:2]-grid.origin)/grid.res).astype(int)
        eligible=height&np.all((cells>=0)&(cells<grid.n),axis=1)&~fabric
        sensitivity={}
        for m,t in zip(models,variants):
            grid.robot_geometry=m
            alt=grid.robot_mask(p,obs,t)
            sensitivity[str(m.padding)]=dict(masked=int(alt.sum()),
                eligible_added=int((alt&~actual&eligible).sum()),
                eligible_removed=int((actual&~alt&eligible).sum()))
        grid.robot_geometry=model
        # Near-mask retained points are review candidates, not measured errors.
        grid.robot_geometry=models[-1]
        near=grid.robot_mask(p,obs,variants[-1])&~actual&eligible
        grid.robot_geometry=model
        retained=grid.obstacle_sources[grid.obstacle_sources[:,0]==k]
        overlay=rgb.copy()
        before=rgb.copy()
        after=rgb.copy()
        def tint(im, vv, uu, color):
            im[vv,uu]=(0.30*im[vv,uu]+0.70*np.asarray(color)).astype(np.uint8)
        tint(before,v[eligible],u[eligible],[255,70,70])
        tint(after,v[eligible&~actual],u[eligible&~actual],[255,70,70])
        tint(overlay,v[actual&masks[i]],u[actual&masks[i]],[40,180,255])
        tint(overlay,v[actual&masks[1-i]],u[actual&masks[1-i]],[40,255,80])
        tint(overlay,v[actual&fabric],u[actual&fabric],[255,0,255])
        tint(overlay,v[near],u[near],[255,190,0])
        if len(retained):
            tint(overlay,retained[:,2],retained[:,1],[255,50,50])
        row=dict(frame=label,camera=k,valid_samples=len(v),masked=int(actual.sum()),
                 own_masked=int(masks[i].sum()),partner_masked=int(masks[1-i].sum()),
                 mask_overlap=int((masks[0]&masks[1]).sum()),fabric_overlap=int((actual&fabric).sum()),
                 eligible_removed=int((actual&eligible).sum()),near_retained=int(near.sum()),
                 supported_retained=len(retained),runtime_hold=bool(model.runtime_hold),
                 fk_validation=model.last_validation,component_counts=component_counts,
                 padding_sensitivity=sensitivity)
        results.append(row)
        prefix=folder/f"{label}_cam{k}"
        ppm(prefix.with_suffix(".ppm"),np.concatenate([rgb,before,after,overlay],axis=1))
        np.savez_compressed(prefix.with_suffix(".npz"),u=u,v=v,points_world=p,
            own=masks[i],partner=masks[1-i],fabric=fabric,eligible=eligible,
            near=near,retained_uv=retained[:,1:])
    return plain(results)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument("--bank",type=Path)
    src.add_argument("--observations",type=Path,help="Stage runner observations directory")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--calibration",type=Path,default=ROOT/"output/dev_calibration/head_camera.json")
    p.add_argument("--robot-model",type=Path,default=ROOT/"output/dev_calibration/robot_mesh_model.json")
    p.add_argument("--padding",type=float,default=None)
    p.add_argument("--every",type=int,default=1)
    p.add_argument("--stride",type=int,choices=[1,3],default=3)
    args=p.parse_args()
    if args.every<1: p.error("--every must be positive")
    params=json.loads(args.calibration.read_text())
    if args.bank:
        manifest=json.loads((args.bank/"manifest.json").read_text())
        if manifest["format_version"]!=2: p.error("Expected scan bank format 2")
        params.update(manifest["params"])
    padding=args.padding if args.padding is not None else params.get("robot_mask_padding_m",.025)
    model=RobotMaskModel.load(args.robot_model,padding)
    models=[RobotMaskModel.load(args.robot_model,x) for x in sorted(set([0.,.01,padding,.04,.05]))]
    matrix=np.asarray(params["head_base_from_optical"],float)
    hfov=float(params.get("horizontal_fov_deg",70.))
    args.output.mkdir(parents=True,exist_ok=False)
    summary=dict(source_commit=repo_revision(),calibration_sha256=sha(args.calibration),
        robot_model_sha256=sha(args.robot_model),padding_m=padding,stride=args.stride,
        scope="Predicted masking and review candidates, not labeled accuracy",frames=[])
    if args.bank:
        groups=[(f"seed_{e['seed']:06d}",e["scan_frames"][::args.every])
                for e in manifest["entries"] if e["status"]=="success" and
                (args.seeds is None or e["seed"] in args.seeds)]
    else:
        groups=[("stage",sorted(args.observations.glob("*.npz"))[::args.every])]
    if not groups or not any(frames for _,frames in groups): raise ValueError("No observations selected")
    for name,frames in groups:
        folder=args.output/name; folder.mkdir()
        model.reset_monitor()
        for m in models: m.reset_monitor()
        for index,frame in enumerate(frames):
            if args.bank:
                obs=load_observation(args.bank,frame)
                label=f"frame_{index:04d}_step_{frame['step']:05d}"
            else:
                with np.load(frame,allow_pickle=False) as data: obs={k:data[k] for k in data.files}
                label=frame.stem
            rows=audit(obs,model,models,matrix,hfov,folder,label,args.stride)
            summary["frames"].extend(dict(r,group=name) for r in rows)
        print(f"[mask_audit] {name}: {len(frames)} frames",flush=True)
        write_json(args.output/"summary.json",summary)
    cols=["group","frame","camera","valid_samples","masked","own_masked","partner_masked",
          "mask_overlap","fabric_overlap","eligible_removed","near_retained","supported_retained","runtime_hold"]
    with (args.output/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore")
        writer.writeheader(); writer.writerows(summary["frames"])

if __name__=="__main__": main()
