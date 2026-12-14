"""G9b offline visible-hem diagnostic. No simulation or privileged inputs."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from garment_opening import inspect_opening
from robot_mask_model import RobotMaskModel, ANCHORS
from geometry import rotation_wxyz
from formation_turn import footprint
from occupancy_nav import Grid
from approach_mapping import shaded_fabric_mask

def frame(hands,head):
    origin=hands.mean(0)
    x=hands[1]-hands[0]; x[2]=0.; x/=np.linalg.norm(x)
    y=np.array([-x[1],x[0],0.])
    if y@(head-origin)<0: y=-y
    return origin,np.array([x,y,[0.,0.,1.]])

def section(p,x,band=.025):
    """Visible vertical envelope at lateral coordinate; NOT free aperture."""
    q=p[abs(p[:,0]-x)<=band]
    if len(q)<6: return None
    z=np.percentile(q[:,2],[10,90]); y=np.percentile(q[:,1],[10,90])
    return dict(samples=len(q),z_bounds_m=z.tolist(),depth_bounds_m=y.tolist(),
                vertical_extent_m=float(z[1]-z[0]),depth_extent_m=float(y[1]-y[0]),
                z_center_m=float(z.mean()),depth_center_m=float(y.mean()))

def inspect(obs,cal,model,hands_report):
    mat=np.asarray(cal["head_base_from_optical"],float); hfov=float(cal.get("horizontal_fov_deg",70))
    rim,props=inspect_opening(obs,mat,hfov,model)
    if rim["status"]!="provisional": raise ValueError("No unique visible broad hem: "+rim["reason"])
    prop=next(p for p in props if p["both_grasp_sides"] and p["transverse_width_m"]>=.55*rim["grasp_span_m"] and p["voxels"]>=10)
    hands=np.asarray([h["center_world_m"] for h in sorted(hands_report["hands"],key=lambda h:h["side"])],float)
    if hands_report["status"]!="provisional" or hands.shape!=(2,3): raise ValueError("Expected two provisional hands")
    o,R=frame(hands,np.asarray(hands_report["head_proxy_world_m"]))
    poses=np.asarray(obs["base_pose_world"],float); q0=np.asarray(obs["joint_position"],float)
    m=np.asarray(rim["grasp_midpoints_world_m"]); ml=(m-o)@R.T; hl=(hands-o)@R.T
    points=[]
    for k in (3,4):
        uv=prop["sources"][prop["sources"][:,0]==k,1:]
        u,v=uv.T; z=obs["depth"][k,v,u,0]; h,w=obs["depth"][k].shape[:2]
        f=w/(2*np.tan(np.deg2rad(hfov)/2))
        p=np.column_stack(((u-(w-1)/2)*z/f,(v-(h-1)/2)*z/f,z))
        points.append((p@mat[:3,:3].T+mat[:3,3])@rotation_wxyz(poses[k-3,3:]).T+poses[k-3,:3])
    p=np.concatenate(points)
    _,idx=np.unique(np.floor(p/.008).astype(int),axis=0,return_index=True)
    p=(p[idx]-o)@R.T
    # Broad visible envelope in each half, with inward candidate sections.
    sides=[]
    order=np.argsort(ml[:,0])
    for j,i in enumerate(order):
        sign=2*j-1; hand=hl[j]; side=p[sign*p[:,0]>=0]
        edge=float(np.percentile(side[:,0],95 if sign>0 else 5))
        sections=[]
        for x in np.linspace(0,edge,25):
            row=section(p,x)
            if row is not None: sections.append(dict(x_m=float(x),**row))
        sides.append(dict(robot=int(i),hand_local_m=hand.tolist(),grasp_local_m=ml[i].tolist(),
            visible_outer_edge_m=edge,outer_edge_shortfall_m=float(max(0,sign*(hand[0]-edge))),
            hand_section=section(p,hand[0]),sections=sections))
    # Predict actual fingertip displacement from static FK, not cloth motion.
    physical=model
    grid=Grid(m.mean(0)[:2],res=.05,half=3.,local_height_aware=True)
    grid.robot_geometry=RobotMaskModel.load(model_path_global,.025)
    grid.fabric_mask_fn=shaded_fabric_mask
    grid.observe(obs,mat,hfov,grid.robot_geometry.prepare(obs,runtime=True))
    obstacles=grid.obstacle_points
    def tips(q):
        result=[]
        for i in (0,1):
            a=physical.transforms(q[i])
            result.append(np.mean([a[physical.anchors[k]][:3,3] for k in ANCHORS[1:]],axis=0)@rotation_wxyz(poses[i,3:]).T+poses[i,:3])
        return np.asarray(result)
    initial=tips(q0); candidates=[]
    for a in (0.,.02,.04,.06):
        for b in (0.,.02,.04,.06):
            retract=np.array([a,b]); row=dict(retraction_m=retract.tolist(),status="rejected")
            candidates.append(row)
            if np.any(q0[:,4:8]-retract[:,None]/4<0) or np.any(q0[:,4:8].sum(1)-retract<.10) or np.any(obs["controller_target"][:,1]-retract<.10):
                row["reason"]="conservative extension bound"; continue
            for f in np.linspace(0,1,13):
                q=q0.copy(); q[:,4:8]-=f*retract[:,None]/4
                future=dict(obs,joint_position=q)
                boxes=[]
                for i,parts in enumerate(footprint(physical,future)):
                    bb=[]
                    for name,v in parts:
                        lo=v.min(0); hi=v.max(0)
                        if name in ("base","column","head"):
                            rad=.18 if name=="column" else .22
                            c=v[:,:2].mean(0); lo[:2]=c-rad; hi[:2]=c+rad
                        hit=np.all((obstacles>=lo-.012)&(obstacles<=hi+.012),axis=1)
                        if np.any(hit):
                            row.update(reason="observed obstacle",robot=i,component=name,point_world_m=obstacles[np.flatnonzero(hit)[0]].tolist()); break
                        bb.append((name,lo,hi))
                    boxes.append(bb)
                    if "reason" in row: break
                if "reason" in row: break
                if any(np.all(hi+.005>=l) and np.all(h+.005>=lo) for _,lo,hi in boxes[0] for _,l,h in boxes[1]):
                    row["reason"]="partner overlap"; break
            if "reason" in row: continue
            delta=(tips(q)-initial)@R.T
            # A local translation hypothesis only, not a deformation model.
            deficits=[]
            for side in sides:
                i=side["robot"]; sign=np.sign(side["hand_local_m"][0])
                deficits.append(float(max(0,sign*(side["hand_local_m"][0]-side["visible_outer_edge_m"]-delta[i,0]))))
            row.update(status="feasible",tip_delta_local_m=delta.tolist(),
                       hypothetical_edge_shortfall_m=deficits,
                       score=float(sum(deficits)+.15*retract.sum()))
    ranked=sorted((r for r in candidates if r["status"]=="feasible"),key=lambda r:r["score"])
    report=dict(status="provisional",frame_origin_world_m=o.tolist(),frame_axes_world=R.tolist(),
        hands_local_m=hl.tolist(),grasp_local_m=ml.tolist(),sides=sides,candidates=candidates,
        ranked_candidates=ranked,limitation="Visible rim envelope, not a verified aperture. Retraction ranking assumes local edge follows corresponding tip; cloth deformation is unknown. No motion executed.")
    return report,p,hl,ml

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    global model_path_global
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("obs","calibration","model","hands","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args(); model_path_global=a.model
    with np.load(a.obs,allow_pickle=False) as z: obs=dict(z)
    report,cloud,hands,grips=inspect(obs,json.loads(a.calibration.read_text()),RobotMaskModel.load(a.model,0.),json.loads(a.hands.read_text()))
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(12,6))
    for ax,k,label in zip(axes,(1,2),("Toward human (cm)","Height relative to hand midpoint (cm)")):
        ax.scatter(cloud[:,0]*100,cloud[:,k]*100,s=7,c="goldenrod",label="visible gold rim")
        ax.scatter(hands[:,0]*100,hands[:,k]*100,c="tab:green",marker="x",s=90,label="hand surface proxies")
        ax.scatter(grips[:,0]*100,grips[:,k]*100,c="tab:blue",marker="s",label="grippers")
        for h in hands:
            ax.axvline(h[0]*100,color="tab:green",ls="--",alpha=.5)
            if k==1: ax.annotate("",xy=(h[0]*100,h[1]*100),xytext=(h[0]*100,cloud[:,1].min()*100-3),arrowprops=dict(arrowstyle="->",color="tab:green"))
        ax.set(xlabel="Hand-axis lateral position (cm)",ylabel=label,aspect="equal")
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(a.output/"alignment.png",dpi=160); plt.close(fig)
    print(json.dumps(dict(sides=[{k:v for k,v in x.items() if k!="sections"} for x in report["sides"]],
                         best=report["ranked_candidates"][:5],limitation=report["limitation"]),indent=2,allow_nan=False))
if __name__=="__main__": main()
