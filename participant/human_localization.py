"""Coarse human candidate detection from public head RGB-D only.

Skin-like seed clusters are proposals, not anatomical labels. Grow a
nearby nonrobot/nonfabric cloud including striped clothing; do not infer
hands, facing direction or contact targets from this coarse estimate.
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
            seed_indices=idx,near_indices=np.flatnonzero(near)))
    return dict(points=p,sources=s,colors=c,seed=seed,candidates=candidates,
                fk_validation=model.last_validation,geometry_hold=model.runtime_hold)
