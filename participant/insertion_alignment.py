"""G9b numerical perception and candidate search; no file or plot dependency."""
import numpy as np
from garment_opening import inspect_opening
from robot_mask_model import ANCHORS
from geometry import rotation_wxyz
from formation_turn import footprint

def frame(hands,head):
    origin=hands.mean(0)
    x=hands[1]-hands[0]; x[2]=0.; span=np.linalg.norm(x)
    if not .12<=span<=.65: raise ValueError('Invalid hand span')
    x/=span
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

def measure_alignment(obs,cal,model,hands_report):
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
        if len(side)<6: raise ValueError('Insufficient visible hem on one hand side')
        edge=float(np.percentile(side[:,0],95 if sign>0 else 5))
        sections=[]
        for x in np.linspace(0,edge,25):
            row=section(p,x)
            if row is not None: sections.append(dict(x_m=float(x),**row))
        sides.append(dict(robot=int(i),hand_local_m=hand.tolist(),grasp_local_m=ml[i].tolist(),
            visible_outer_edge_m=edge,outer_edge_shortfall_m=float(max(0,sign*(hand[0]-edge))),
            hand_section=section(p,hand[0]),sections=sections))
    return dict(status="provisional",frame_origin_world_m=o.tolist(),frame_axes_world=R.tolist(),
        hands_local_m=hl.tolist(),grasp_local_m=ml.tolist(),sides=sides),p,hl,ml

def rank_retractions(obs,physical,obstacles,report,max_retraction=(.06,.06)):
    R=np.asarray(report["frame_axes_world"],float)
    sides=report["sides"]
    poses=np.asarray(obs["base_pose_world"],float)
    q0=np.asarray(obs["joint_position"],float)
    # Predict actual fingertip displacement from static FK, not cloth motion.
    def tips(q):
        result=[]
        for i in (0,1):
            a=physical.transforms(q[i])
            result.append(np.mean([a[physical.anchors[k]][:3,3] for k in ANCHORS[1:]],axis=0)@rotation_wxyz(poses[i,3:]).T+poses[i,:3])
        return np.asarray(result)
    initial=tips(q0); candidates=[]
    for a in sorted(set(min(float(max_retraction[0]),x) for x in (0.,.02,.04,.06))):
        for b in sorted(set(min(float(max_retraction[1]),x) for x in (0.,.02,.04,.06))):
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
    return candidates,ranked
