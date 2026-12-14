"""Public-observation-only G8 configuration search. No execution commands."""
import numpy as np
from geometry import rotation_wxyz, yaw_from_pose
from rotate_garment import rot
from formation_turn import corners
from robot_mask_model import ANCHORS

def search(obs,model,points,theta,target,dz,margin=.025, extension_values=(-.10,-.05,0.,.05,.10)):
    poses=np.asarray(obs["base_pose_world"],float)
    q0=np.asarray(obs["joint_position"],float)
    ctl=np.asarray(obs["controller_target"],float)
    m=np.asarray([np.asarray(obs["fingertip_position_base"][i]).mean(0)@rotation_wxyz(poses[i,3:]).T+poses[i,:3] for i in (0,1)])
    center=m[:,:2].mean(0); delta=np.asarray(target)[:2]-center
    p=np.asarray(points,float).reshape(-1,3)
    # Limit search to conservative total-extension range used in G3.
    # Also disallow negative individual telescope joint positions.
    initial=q0[:,4:8].sum(1)
    cache={}
    def config(t,shift,z,ext):
        key=tuple(np.round(np.r_[t,shift,z,ext],9))
        if key in cache: return cache[key]
        tips=m.copy(); tips[:,:2]=center+shift+(m[:,:2]-center)@rot(t).T; tips[:,2]+=z
        bases=[]; boxes=[]; errors=[]; orientation_errors=[]
        for i in (0,1):
            q=q0[i].copy(); q[3]+=z; q[4:8]+=ext[i]/4
            fk=model.transforms(q); orig=model.transforms(q0[i])
            local=np.mean([fk[model.anchors[a]][:3,3] for a in ANCHORS[1:]],axis=0)
            r=rotation_wxyz(poses[i,3:]); R=np.eye(3); R[:2,:2]=rot(t); r=R@r
            base=poses[i,:3].copy(); base[:2]=tips[i,:2]-(r@local)[:2]
            errors.append(float(np.linalg.norm(base+r@local-tips[i])))
            a=model.anchors[ANCHORS[0]]
            orientation_errors.append(float(np.degrees(np.arccos(np.clip((np.trace(orig[a][:3,:3].T@fk[a][:3,:3])-1)/2,-1,1)))))
            bases.append(base)
            row=[]
            for link,name,lo,hi in model.boxes:
                v=corners(lo,hi)@fk[link][:3,:3].T+fk[link][:3,3]
                w=v@r.T+base; row.append((name,w.min(0),w.max(0)))
            for name,rad,low,high in (("base",.22,.02,.24),("column",.18,.24,1.65),("head",.22,1.48,1.65)):
                row.append((name,base+[-rad,-rad,low],base+[rad,rad,high]))
            boxes.append(row)
        clearance=10.; partner=10.; obstruction=None
        for i,row in enumerate(boxes):
            for name,lo,hi in row:
                # Signed distance to AABB: negative inside, Euclidean outside.
                if len(p):
                    d=np.maximum(lo-p,p-hi)
                    dist=np.linalg.norm(np.maximum(d,0),axis=1)+np.minimum(d.max(1),0)
                    j=int(dist.argmin()); value=float(dist[j])
                    clearance=min(clearance,value)
                    if value<margin and obstruction is None:
                        obstruction=dict(robot=i,component=name,point_world_m=p[j].tolist(),clearance_m=value)
        lo0,hi0=[np.array([b[k] for b in boxes[0]]) for k in (1,2)]
        lo1,hi1=[np.array([b[k] for b in boxes[1]]) for k in (1,2)]
        d=np.maximum(lo0[:,None,:]-hi1[None,:,:],lo1[None,:,:]-hi0[:,None,:])
        ds=np.linalg.norm(np.maximum(d,0),axis=2)+np.minimum(d.max(2),0)
        partner=float(ds.min())
        if partner<.005 and obstruction is None:
            i,j=np.unravel_index(ds.argmin(),ds.shape)
            obstruction=dict(component=boxes[0][i][0],partner_component=boxes[1][j][0],clearance_m=partner)
        result=dict(bases=np.asarray(bases),tips=tips,clearance=clearance,partner=partner,
                    obstruction=obstruction,error=max(errors),orientation_error=max(orientation_errors))
        cache[key]=result
        return result
    rows=[]
    for fraction in (0.,.25,.5,.75,1.):
        for e0 in extension_values:
            for e1 in extension_values:
                ext=np.array([e0,e1])
                row=dict(fraction=fraction,extension_delta_m=ext.tolist(),status="rejected")
                rows.append(row)
                if np.any(initial+ext<.10) or np.any(initial+ext>.52) or np.any(ctl[:,1]+ext<.10) or np.any(ctl[:,1]+ext>.52) or np.any(q0[:,4:8]+ext[:,None]/4<0):
                    row["reason"]="conservative extension bounds"; continue
                # Extend/retract while compensating bases, translate part,
                # rotate, lift, finish translation. All interpolated in FK.
                zero=np.zeros(2)
                nodes=[(0.,zero,0.,zero),(0.,zero,0.,ext),
                       (0.,fraction*delta,0.,ext),(theta,fraction*delta,0.,ext),
                       (theta,fraction*delta,dz,ext),(theta,delta,dz,ext)]
                path=[]; travel=0.; duration=0.; minimum=10.; partner=10.; error=0.; orient=0.
                for a,b in zip(nodes[:-1],nodes[1:]):
                    n=max(1,int(np.ceil(max(abs(b[0]-a[0])/np.deg2rad(.75),np.linalg.norm(b[1]-a[1])/.008,
                                         abs(b[2]-a[2])/.008,np.max(abs(b[3]-a[3]))/.008))))
                    duration+=max(abs(b[0]-a[0])/np.deg2rad(2),np.linalg.norm(b[1]-a[1])/.035,
                                  abs(b[2]-a[2])/.01,np.max(abs(b[3]-a[3]))/.025)
                    for f in np.linspace(0,1,n+1):
                        c=config(*[(1-f)*x+f*y for x,y in zip(a,b)])
                        minimum=min(minimum,c["clearance"]); partner=min(partner,c["partner"])
                        error=max(error,c["error"]); orient=max(orient,c["orientation_error"])
                        if c["obstruction"] is not None:
                            row.update(reason="observed obstruction",obstruction=c["obstruction"]); break
                        if path: travel+=float(np.linalg.norm(c["bases"][:,:2]-np.asarray(path[-1]["bases"])[:,:2],axis=1).sum())
                        path.append(dict(bases=c["bases"].tolist(),tips=c["tips"].tolist()))
                    if "reason" in row: break
                row.update(min_observed_clearance_m=minimum,min_partner_clearance_m=partner,max_tip_error_m=error,max_orientation_error_deg=orient)
                if "reason" in row: continue
                if error>.002 or orient>1.:
                    row["reason"]="FK residual"; continue
                row.update(status="feasible",base_travel_m=travel,nominal_duration_s=duration,
                           score=duration+5*travel+20*np.abs(ext).sum()-10*min(minimum,.15),path=path)
    feasible=sorted([r for r in rows if r["status"]=="feasible"],key=lambda r:r["score"])
    return rows,feasible
