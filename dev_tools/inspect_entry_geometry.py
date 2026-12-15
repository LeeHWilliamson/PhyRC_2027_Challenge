"""Offline entry geometry diagnostic using same-episode public observations."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from entry_geometry import hand_shapes, fuse_hand_shapes, estimate
from robot_mask_model import RobotMaskModel
from geometry import rotation_wxyz

def load(path):
    with np.load(path,allow_pickle=False) as z: return dict(z)

def render_aperture(report,data,name):
    colors=np.array([[25,25,25],[100,100,100],[30,150,80],[45,80,230]],np.uint8)
    scale=6
    im=Image.fromarray(colors[data["state"]][::-1]).resize(
        (len(data["x"])*scale,len(data["y"])*scale),Image.Resampling.NEAREST)
    draw=ImageDraw.Draw(im)
    def pixel(q):
        return ((q[0]-data["x"][0])/report["resolution_m"]*scale+scale/2,
                (data["y"][-1]-q[1])/report["resolution_m"]*scale+scale/2)
    for q in data["rim"]: 
        x,y=pixel(q); draw.ellipse((x-2,y-2,x+2,y+2),fill="yellow")
    for row in report["entries"]:
        col="cyan" if row["side"]<0 else "magenta"
        center=np.asarray(row["projected_center_m"])
        eig,vec=np.linalg.eigh(row["projected_covariance_m2"])
        t=np.linspace(0,2*np.pi,80)
        ring=center+(np.stack([np.cos(t),np.sin(t)],axis=1)*np.sqrt(eig))@vec.T
        draw.line([pixel(q) for q in ring],fill=col,width=2)
        for key in ("observed_clear","unknown_permitted"):
            if key in row:
                x,y=pixel(row[key]["center_m"])
                draw.line((x-5,y,x+5,y),fill=col,width=2)
                draw.line((x,y-5,x,y+5),fill=col,width=2)

    header=Image.new("RGB",(max(im.width,420),im.height+48),(25,25,25))
    header.paste(im,(0,48))
    d=ImageDraw.Draw(header)
    d.text((8,5),name.replace("_"," ").upper(),fill="white")
    d.text((8,20),"yellow rim | blue fabric | green sampled clear | gray unknown",fill="white")
    d.text((8,34),"cyan/magenta hand | cross = candidate (may include unknown)",fill="white")
    return header

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--observation",type=Path,required=True)
    p.add_argument("--approach-trial",type=Path,required=True)
    p.add_argument("--hands",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--no-bilateral-prior",action="store_true")
    a=p.parse_args()
    ref=json.loads(a.hands.read_text())
    if ref["status"]!="provisional": p.error("Need provisional same-episode hands report")
    cal=json.loads(a.calibration.read_text())
    matrix=np.asarray(cal["head_base_from_optical"])
    hfov=float(cal.get("horizontal_fov_deg",70))
    model=RobotMaskModel.load(a.model,.025)
    # Fit static hand envelopes from approach observations before occlusion.
    paths=sorted((a.approach_trial/"observations").glob("*.npz"))
    if not paths: p.error("No periodic approach observations")
    frames=[]
    for path in paths:
        frames.append((path.name,hand_shapes(load(path),matrix,hfov,model,ref,return_samples=True)))
    shapes=fuse_hand_shapes(frames,ref,bilateral=not a.no_bilateral_prior)
    best={h["side"]:h for h in shapes}
    obs=load(a.observation)
    report,data=estimate(obs,matrix,hfov,model,ref,shapes)
    approach,approach_data=estimate(obs,matrix,hfov,model,ref,shapes,view="hand_approach")
    report["hand_approach"]=approach
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    images=[]
    for name,rep,dat in (("rim_normal",report,data),("hand_approach",approach,approach_data)):
        if dat is None: continue
        np.savez_compressed(a.output/("geometry.npz" if name=="rim_normal" else "approach_geometry.npz"),**dat)
        im=render_aperture(rep,dat,name)
        im.save(a.output/("aperture.png" if name=="rim_normal" else "aperture_hand_approach.png"))
        images.append(im)
    if images:
        panel=Image.new("RGB",(sum(im.width for im in images)+12*(len(images)-1),max(im.height for im in images)),(18,18,18))
        x=0
        for im in images:
            panel.paste(im,(x,0)); x+=im.width+12
        panel.save(a.output/"aperture_comparison.png")
    # Project static hand envelope and observed rim back into public head images.
    for k in (3,4):
        rgb=obs["rgb"][k,...,:3]; h,w=rgb.shape[:2]; scale=3
        im=Image.fromarray(rgb).resize((w*scale,h*scale),Image.Resampling.NEAREST)
        draw=ImageDraw.Draw(im)
        pose=obs["base_pose_world"][k-3]
        f=w/(2*np.tan(np.deg2rad(hfov)/2))
        def project(points):
            q=((np.asarray(points)-pose[:3])@rotation_wxyz(pose[3:])-matrix[:3,3])@matrix[:3,:3]
            return [tuple(scale*np.array([f*x/z+(w-1)/2,f*y/z+(h-1)/2])) if z>.08 else None for x,y,z in q]
        for hand in best.values():
            c=np.asarray(hand["center_world_m"]); b=np.asarray(hand["basis"]); r=np.asarray(hand["radii_m"])
            col="cyan" if hand["side"]<0 else "magenta"
            t=np.linspace(0,2*np.pi,60)
            for i,j in ((0,1),(0,2),(1,2)):
                ring=c+np.cos(t)[:,None]*b[:,i]*r[i]+np.sin(t)[:,None]*b[:,j]*r[j]
                uv=project(ring)
                if all(x is not None for x in uv): draw.line(uv,fill=col,width=2)
            uv=project([hand["proximal_proxy_world_m"],hand["leading_proxy_world_m"]])
            if all(x is not None for x in uv): draw.line(uv,fill=col,width=3)
        if data is not None:
            for q in project(np.asarray(report["origin_world_m"])+data["rim"]@np.asarray(report["basis"]).T):
                if q is not None: draw.ellipse((q[0]-2,q[1]-2,q[0]+2,q[1]+2),fill="yellow")
        im.save(a.output/f"head{k}.png")
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__": main()
