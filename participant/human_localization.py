"""Coarse human candidate detection from public head RGB-D only.

Skin-like seed clusters are proposals, not anatomical labels. Grow a
nearby nonrobot/nonfabric cloud including striped clothing; do not infer
precise hands or contact targets from this coarse estimate.
"""
import numpy as np
from geometry import rotation_wxyz
from occupancy_nav import Grid
from formation_turn import transport_fabric_mask

def clusters(points, radius=.09):
    """Connected components in world space using a voxel neighbor graph."""
    keys=np.floor(points/radius).astype(int)
    buckets={}
    for i,key in enumerate(keys): buckets.setdefault(tuple(key),[]).append(i)
    unseen=set(buckets); out=[]
    while unseen:
        root=min(unseen); unseen.remove(root); queue=[root]; ids=[]
        while queue:
            k=queue.pop(); ids.extend(buckets[k])
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    for dz in (-1,0,1):
                        q=(k[0]+dx,k[1]+dy,k[2]+dz)
                        if q in unseen: unseen.remove(q); queue.append(q)
        out.append(np.asarray(ids,int))
    return sorted(out,key=len,reverse=True)

def estimate_orientation(points, seed_center):
    """Pose-specific hypothesis: raised arms extend forward of head/torso.

    Input is a local observed neighborhood, not a mannequin mesh. Return
    uncertainty when head, torso, or directional arm evidence is insufficient.
    Surface medians are proxies, not anatomical joint centers.
    """
    p=np.asarray(points,float).reshape(-1,3)
    seed=np.asarray(seed_center,float)
    result=dict(status="uncertain",reason="insufficient head support")
    head=(np.linalg.norm(p[:,:2]-seed[:2],axis=1)<.14)&(p[:,2]>seed[2]+.045)&(p[:,2]<seed[2]+.24)
    if head.sum()<12: return result
    h=np.median(p[head],axis=0)
    result.update(head_proxy_world_m=h.tolist(),head_points=int(head.sum()))
    torso=(np.linalg.norm(p[:,:2]-h[:2],axis=1)<.20)&(p[:,2]>h[2]-.39)&(p[:,2]<h[2]-.20)
    if torso.sum()<15:
        result["reason"]="insufficient torso support"; return result
    t=np.median(p[torso],axis=0)
    result.update(torso_proxy_world_m=t.tolist(),torso_points=int(torso.sum()))
    d=p[:,:2]-h[:2]; radial=np.linalg.norm(d,axis=1)
    arm=(radial>.22)&(radial<.70)&(p[:,2]>h[2]-.18)&(p[:,2]<h[2]+.22)
    a=p[arm]
    result.update(arm_candidate_points=len(a))
    if len(a)<12:
        result["reason"]="insufficient raised distal geometry"; return result
    # Equal-weight occupied 25 mm voxels reduce camera sampling bias.
    _,ix=np.unique(np.floor(a/.025).astype(int),axis=0,return_index=True)
    a=a[ix]
    delta=a[:,:2]-h[:2]; norm=np.linalg.norm(delta,axis=1)
    unit=delta/norm[:,None]
    mean=unit.mean(axis=0); coherence=float(np.linalg.norm(mean))
    result.update(direction_coherence=coherence,arm_voxels=len(a))
    if len(a)<8 or coherence<.75:
        result["reason"]="ambiguous raised geometry direction"; return result
    f=mean/coherence; side=np.array([-f[1],f[0]])
    forward=delta@f; lateral=delta@side
    # A single narrow off-axis arm is not sufficient for a bilateral axis.
    left=int((lateral>.055).sum()); right=int((lateral<-.055).sum())
    distal=np.median(a,axis=0)
    torso_dir=distal[:2]-t[:2]; torso_norm=np.linalg.norm(torso_dir)
    agreement=float(np.degrees(np.arccos(np.clip(f@torso_dir/max(torso_norm,1e-9),-1,1))))
    result.update(arm_proxy_world_m=distal.tolist(),left_side_voxels=left,right_side_voxels=right,
                  torso_direction_difference_deg=agreement,forward_extent_m=float(np.percentile(forward,90)),
                  hypothesis_forward_xy=f.tolist(),hypothesis_yaw_deg=float(np.degrees(np.arctan2(f[1],f[0]))))
    if min(left,right)<3 or agreement>25 or np.percentile(forward,90)<.25:
        result["reason"]="insufficient bilateral or torso agreement"; return result
    result.update(status="provisional",reason="raised bilateral geometry consistent with forward hypothesis",
                  forward_xy=f.tolist(),yaw_deg=float(np.degrees(np.arctan2(f[1],f[0]))))
    return result

def localize(obs,matrix,hfov,model):
    grid=Grid([0.,0.]); grid.robot_geometry=model
    prepared=model.prepare(obs,runtime=True)
    clouds=[]; sources=[]; colors=[]; skin=[]
    for k in (3,4):
        rgb=obs["rgb"][k]; z=obs["depth"][k,...,0]
        valid=obs["depth_valid"][k,...,0].astype(bool)&np.isfinite(z)&(z>.08)&(z<8.)
        fabric=transport_fabric_mask(rgb,z,valid)
        v,u=np.nonzero(valid&~fabric)
        h,w=z.shape; f=w/(2*np.tan(np.deg2rad(hfov)/2))
        d=z[v,u]
        p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
        pose=obs["base_pose_world"][k-3]
        p=(p@matrix[:3,:3].T+matrix[:3,3])@rotation_wxyz(pose[3:]).T+pose[:3]
        keep=(p[:,2]>.25)&(p[:,2]<1.85)&~grid.robot_mask(p,obs,prepared)
        p=p[keep]; u=u[keep]; v=v[keep]
        c=rgb[v,u,:3]; r,g,b=c.astype(float).T
        # Deliberately broad warm-skin proposal, including dim/shaded pixels.
        seed=(r>65)&(r>1.06*g)&(g>1.02*b)&(r-b>12)&(p[:,2]>.65)
        clouds.append(p); sources.append(np.column_stack((np.full(len(p),k),u,v)))
        colors.append(c); skin.append(seed)
    p=np.concatenate(clouds); s=np.concatenate(sources); c=np.concatenate(colors)
    seed=np.concatenate(skin); ids=np.flatnonzero(seed)
    candidates=[]
    for group in clusters(p[ids]):
        idx=ids[group]
        if len(idx)<8: continue
        center=np.median(p[idx],axis=0)
        # Nearby upper-body returns, not a guaranteed human segmentation.
        near=(np.linalg.norm(p[:,:2]-center[:2],axis=1)<.40)&(abs(p[:,2]-center[2])<.55)
        candidates.append(dict(seed_count=len(idx),seed_center_world_m=center.tolist(),
            seed_bounds_world_m=[p[idx].min(axis=0).tolist(),p[idx].max(axis=0).tolist()],
            nearby_count=int(near.sum()),cameras=sorted(set(s[idx,0].tolist())),
            seed_indices=idx,near_indices=np.flatnonzero(near),
            orientation=estimate_orientation(p[near],center)))
    return dict(points=p,sources=s,colors=c,seed=seed,candidates=candidates,
                fk_validation=model.last_validation,geometry_hold=model.runtime_hold)
