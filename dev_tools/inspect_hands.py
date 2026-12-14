"""Offline same-episode public RGB-D hand proposals; no simulator required."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from human_localization import localize
from hand_localization import propose_hands, fuse_proposals
from robot_mask_model import RobotMaskModel

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    cal=json.loads(args.calibration.read_text())
    matrix=np.asarray(cal["head_base_from_optical"],float)
    hfov=float(cal.get("horizontal_fov_deg",70))
    model=RobotMaskModel.load(args.model,.025)
    # Derive reference independently from public initial observation, never
    # read privileged checkpoint data or evaluation results.
    with np.load(args.trial/"initial.npz",allow_pickle=False) as z:
        initial=localize(dict(z),matrix,hfov,model)
    candidates=initial["candidates"]
    if initial["geometry_hold"] or len(candidates)!=1 or candidates[0]["orientation"]["status"]!="provisional":
        p.error("Initial public observation lacks unique provisional human reference")
    o=candidates[0]["orientation"]
    head=np.asarray(o["head_proxy_world_m"]); forward=np.asarray(o["forward_xy"])
    paths=sorted((args.trial/"observations").glob("*.npz"))
    # Do not count initial/settled duplicate observations as extra evidence.
    if not paths: p.error("No periodic public observations found")
    args.output.mkdir(parents=True,exist_ok=False)
    frames=[]; details=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as z: obs=dict(z)
        r=localize(obs,matrix,hfov,model)
        ps=[] if r["geometry_hold"] else propose_hands(r,head,forward)
        plain=[{k:v for k,v in x.items() if k!="indices"} for x in ps]
        frames.append((path.stem,plain))
        details.append(dict(frame=path.stem,proposals=plain,geometry_hold=r["geometry_hold"]))
        for k in (3,4):
            rgb=obs["rgb"][k,...,:3].copy()
            im=Image.fromarray(rgb).resize((768,768),Image.Resampling.NEAREST)
            draw=ImageDraw.Draw(im)
            h,w=rgb.shape[:2]
            for j,prop in enumerate(ps):
                s=r["sources"][prop["indices"]]; uv=s[s[:,0]==k,1:]
                if not len(uv): continue
                lo=uv.min(axis=0)*[768/w,768/h]; hi=(uv.max(axis=0)+1)*[768/w,768/h]
                col=(255,100,70) if prop["side"]<0 else (50,220,255)
                draw.rectangle((*lo,*hi),outline=col,width=3)
                draw.text((lo[0],max(0,lo[1]-14)),f"{prop['side']:+d}/{j}: {prop['points']} px",fill=col)
            im.save(args.output/f"{path.stem}_head{k}.png")
    report=fuse_proposals(frames)
    report.update(head_proxy_world_m=head.tolist(),forward_xy=forward.tolist(),
                  frame_count=len(frames),frames=details,
                  limitation="Skin and proximal arm surface proposals; no verified fingertips or joints.")
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="frames"},indent=2,allow_nan=False))

if __name__=="__main__":
    main()
