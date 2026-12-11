#!/usr/bin/env python3
"""Offline hem probe: read public observation snapshots, never state slots.

Run with ordinary Python + NumPy; Pillow is optional for PNG overlays.
Without Pillow, produce annotated PPM images using NumPy alone.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"participant"))
from hem_perception import estimate_hem
from perception import best_head_detection


def overlay(rgb, result, path):
    img=np.repeat(np.repeat(np.asarray(rgb,dtype=np.uint8),3,axis=0),3,axis=1)
    h,w=img.shape[:2]
    def dot(p,color,r=4):
        x,y=np.round(np.asarray(p)*3).astype(int)
        if not (0<=x<w and 0<=y<h):
            return
        img[max(0,y-r):min(h,y+r+1),max(0,x-r):min(w,x+r+1)]=color
    def line(a,b,color):
        a,b=np.asarray(a),np.asarray(b)
        for p in np.linspace(a,b,max(2,int(np.linalg.norm(b-a)*3))):
            dot(p,color,2)
    uv=result["overlay_uv"]
    line(*uv["endpoints"],(255,0,255))
    line(uv["normal_start"],uv["normal_end"],(0,255,255))
    dot(uv["normal_end"],(0,255,255),7)
    dot(uv["center"],(255,255,255),5)
    try:
        from PIL import Image
        Image.fromarray(img).save(path.with_suffix(".png"))
        return str(path.with_suffix(".png"))
    except ImportError:
        path=path.with_suffix(".ppm")
        with path.open("wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode())
            f.write(img.tobytes())
        return str(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",nargs="+",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    calibration=json.loads(args.calibration.read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    reports=[]
    for idx,path in enumerate(args.inputs):
        row={"input":str(path)}
        try:
            with np.load(path,allow_pickle=False) as f:
                obs={k:f[k] for k in f.files}
            d=best_head_detection(obs,min_pixels=100)
            if d is None:
                raise ValueError("No usable head-camera garment detection")
            robot=int(d["robot"])
            row.update(estimate_hem(obs,robot,calibration["head_base_from_optical"],
                                    calibration.get("horizontal_fov_deg",70.)))
            row["overlay"]=overlay(obs["rgb"][robot+3],row,args.output/f"{idx:02d}_{path.parent.name}")
            print(f"{path.parent.name}: robot={robot}, angle={row['approach_angle_deg']:.1f} deg, "
                  f"hem length={row['length_m']:.3f} m, confident={row['confident']}")
        except (ValueError,KeyError,OSError,np.linalg.LinAlgError) as exc:
            row["error"]=str(exc)
            print(f"{path}: {exc}")
        reports.append(row)
        (args.output/"summary.json").write_text(json.dumps(reports,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
