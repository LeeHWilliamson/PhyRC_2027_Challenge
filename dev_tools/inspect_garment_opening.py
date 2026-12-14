"""Inspect visible gold rim using saved public observation; no motion."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from garment_opening import inspect_opening
from robot_mask_model import RobotMaskModel

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("obs","calibration","model","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    cal=json.loads(args.calibration.read_text())
    with np.load(args.obs,allow_pickle=False) as z: obs=dict(z)
    report,proposals=inspect_opening(obs,np.asarray(cal["head_base_from_optical"],float),
        float(cal.get("horizontal_fov_deg",70)),RobotMaskModel.load(args.model,.025))
    args.output.mkdir(parents=True,exist_ok=False)
    palette=[(255,80,80),(30,220,255),(80,255,100),(240,140,255)]
    for k in (3,4):
        rgb=obs["rgb"][k,...,:3].copy()
        h,w=rgb.shape[:2]
        im=Image.fromarray(rgb).resize((768,768),Image.Resampling.NEAREST)
        draw=ImageDraw.Draw(im)
        for j,prop in enumerate(proposals):
            uv=prop["sources"][prop["sources"][:,0]==k,1:]
            col=palette[j%len(palette)]
            for u,v in uv:
                x,y=(u+.5)*768/w,(v+.5)*768/h
                draw.ellipse((x-2,y-2,x+2,y+2),outline=col,width=1)
            if len(uv):
                x,y=uv.min(axis=0)*[768/w,768/h]
                draw.text((x,max(0,y-13)),f"R{j}",fill=col)
        im.save(args.output/f"head{k}_rim.png")
    report["limitation"]="Visible gold surface only; not verified hem identity, opening plane, or usable aperture."
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
