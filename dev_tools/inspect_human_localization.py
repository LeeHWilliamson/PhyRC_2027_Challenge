"""Inspect public saved observation, no simulator or action commands."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from human_localization import localize
from robot_mask_model import RobotMaskModel

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--obs",required=True)
    ap.add_argument("--calibration",required=True)
    ap.add_argument("--model",required=True)
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=False)
    cal=json.loads(Path(args.calibration).read_text())
    with np.load(args.obs,allow_pickle=False) as d:
        obs={k:d[k] for k in d.files}
    result=localize(obs,np.asarray(cal["head_base_from_optical"],float),
                    float(cal.get("horizontal_fov_deg",70)),RobotMaskModel.load(args.model,.025))
    p,s,c=result["points"],result["sources"],result["colors"]
    candidates=result["candidates"]
    palette=[(255,60,70),(0,220,220),(255,180,0),(180,80,255),(60,255,100)]
    labels=np.full(len(p),-1,int)
    for i,cand in reversed(list(enumerate(candidates))):
        labels[cand["near_indices"]]=i
    for k in (3,4):
        rgb=obs["rgb"][k,...,:3].copy()
        for i,cand in enumerate(candidates):
            col=np.asarray(palette[i%len(palette)])
            idx=cand["near_indices"]; uv=s[idx][s[idx,0]==k,1:]
            u,v=uv.T
            rgb[v,u]=(.72*rgb[v,u]+.28*col).astype(np.uint8)
        im=Image.fromarray(rgb).resize((1024,1024),Image.Resampling.NEAREST)
        draw=ImageDraw.Draw(im)
        h,w=rgb.shape[:2]
        for i,cand in enumerate(candidates):
            idx=cand["seed_indices"]; uv=s[idx][s[idx,0]==k,1:]
            if not len(uv): continue
            col=palette[i%len(palette)]
            x0,y0=uv.min(axis=0)*[1024/w,1024/h]
            x1,y1=(uv.max(axis=0)+1)*[1024/w,1024/h]
            draw.rectangle((x0,y0,x1,y1),outline=col,width=3)
            draw.text((x0,max(0,y0-14)),f"C{i} ({len(uv)} seed pixels)",fill=col)
        im.save(out/f"head_{k}_candidates.png")
    # ASCII PLY includes only proposed neighborhoods, not ground truth.
    keep=labels>=0
    with (out/"human_candidates.ply").open("w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {int(keep.sum())}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(f,np.column_stack((p[keep],c[keep])),fmt="%.6f %.6f %.6f %d %d %d")
    report=dict(observation=args.obs,nonrobot_nonfabric_points=len(p),
        skin_seed_pixels=int(result["seed"].sum()),geometry_hold=result["geometry_hold"],
        fk_validation=result["fk_validation"],candidates=[
            dict(id=i,**{k:v for k,v in cand.items() if not k.endswith("_indices")})
            for i,cand in enumerate(candidates)],
        limitation="Skin-like proposals and nearby RGB-D points; not verified human segmentation, anatomy or orientation.")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
