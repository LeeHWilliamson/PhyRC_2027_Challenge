"""Offline/live semantic hem estimate from public head RGB-D only."""
import numpy as np
from perception import blue_mask, gold_mask
from geometry import rotation_wxyz


def components(mask):
    remaining = set(map(tuple, np.argwhere(mask)))
    while remaining:
        start = remaining.pop()
        group = [start]
        for y, x in group:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    q = (y+dy, x+dx)
                    if q in remaining:
                        remaining.remove(q)
                        group.append(q)
        yield np.asarray(group)


def estimate_hem(obs, robot, matrix, hfov=70.):
    rgb = obs["rgb"][robot+3]
    depth = obs["depth"][robot+3,...,0]
    valid = obs["depth_valid"][robot+3,...,0].astype(bool) & np.isfinite(depth) & (depth>0)
    h,w = depth.shape
    f = w/(2*np.tan(np.deg2rad(hfov/2)))
    matrix = np.asarray(matrix, dtype=float)
    pose = obs["base_pose_world"][robot]
    R = rotation_wxyz(pose[3:])
    def points(vu):
        v,u = vu.T
        d = depth[v,u]
        optical = np.stack(((u-w/2)*d/f,(v-h/2)*d/f,d),axis=1)
        return (optical @ matrix[:3,:3].T + matrix[:3,3]) @ R.T + pose[:3]
    def project(p):
        optical = ((np.asarray(p)-pose[:3])@R-matrix[:3,3])@matrix[:3,:3]
        if np.any(optical[...,2]<=0):
            raise ValueError("Landmark behind camera")
        return optical[...,:2]/optical[...,2,None]*f+np.array([w/2,h/2])
    blue = points(np.argwhere(blue_mask(rgb)&valid))
    if len(blue)<100:
        raise ValueError("Insufficient blue cloth points")
    surface = float(np.median(blue[:,2]))
    blue = blue[np.abs(blue[:,2]-surface)<.05]
    if len(blue)<100:
        raise ValueError("Insufficient approximately planar cloth points")
    center = np.median(blue[:,:2],axis=0)
    candidates=[]
    for vu in components(gold_mask(rgb)):
        vu = vu[valid[vu[:,0],vu[:,1]]]
        if len(vu)<20:
            continue
        p=points(vu)
        p=p[np.abs(p[:,2]-surface)<.05]
        if len(p)<20:
            continue
        c=np.median(p,axis=0)
        _,_,vt=np.linalg.svd(p[:,:2]-c[:2],full_matrices=False)
        tangent=vt[0]
        normal=np.array([-tangent[1],tangent[0]])
        along=(p[:,:2]-c[:2])@tangent
        across=(p[:,:2]-c[:2])@normal
        lo,hi=np.quantile(along,[.05,.95])
        length=float(hi-lo)
        width=float(np.ptp(np.quantile(across,[.05,.95])))
        c[:2]+=((lo+hi)/2)*tangent
        if normal@(center-c[:2])<0:
            normal=-normal
        inward=(blue[:,:2]-c[:2])@normal
        inside=float(np.mean(inward>0))
        # Long, thin gold component with blue cloth predominantly on one side.
        ratio=length/max(width,.005)
        score=length*min(ratio,15.)*inside**2
        candidates.append(dict(center=c,tangent=tangent,normal=normal,
                               length=length,width=width,ratio=ratio,inside=inside,
                               score=score,count=len(p)))
    if not candidates:
        raise ValueError("No usable gold components")
    candidates.sort(key=lambda x:x["score"],reverse=True)
    a=candidates[0]
    c,t,n=a["center"],a["tangent"],a["normal"]
    endpoints=np.array([c-np.r_[t,0]*a["length"]/2,c+np.r_[t,0]*a["length"]/2])
    forward=R[:2,0]
    forward=forward/np.linalg.norm(forward)
    angle=float(np.degrees(np.arccos(np.clip(forward@n,-1,1))))
    delta=blue[:,:2]-c[:2]
    along=delta@t
    inward=delta@n
    zones={}
    for name,mask in {
        "hem_center":(abs(along)<.08)&(inward>=0)&(inward<.12),
        "hem_left":(along<-.08)&(abs(along)<a["length"]/2+.03)&(inward>=0)&(inward<.12),
        "hem_right":(along>.08)&(abs(along)<a["length"]/2+.03)&(inward>=0)&(inward<.12)
    }.items():
        z=blue[mask,2]
        zones[name]={"count":len(z),"height_quantiles_m":np.quantile(z,[.05,.5,.95]).tolist() if len(z)>=5 else None}
    confident=bool(a["length"]>.15 and a["ratio"]>3 and a["inside"]>.75 and
                   (len(candidates)==1 or a["score"]>1.3*candidates[1]["score"]))
    return {"robot":robot,"confident":confident,"center_world_m":c.tolist(),
            "endpoints_world_m":endpoints.tolist(),"tangent_world_xy":t.tolist(),
            "inward_normal_world_xy":n.tolist(),"approach_angle_deg":angle,
            "length_m":a["length"],"width_m":a["width"],"blue_inside_fraction":a["inside"],
            "surface_m":surface,"height_zones":zones,
            "candidates":[{k:float(x[k]) for k in ("length","width","ratio","inside","score","count")} for x in candidates],
            "overlay_uv":{"endpoints":project(endpoints).tolist(),"center":project(c).tolist(),
                          "normal_start":project(c-np.r_[n,0]*.18).tolist(),
                          "normal_end":project(c+np.r_[n,0]*.12).tolist()}}
