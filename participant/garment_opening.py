"""Minimal visible hem reference, not an aperture or collision certificate."""
import numpy as np
from geometry import rotation_wxyz
from perception import blue_mask, gold_mask
from occupancy_nav import Grid
from human_approach import grasp_anchored_cloud
from human_localization import clusters

def inspect_opening(obs,matrix,hfov,model, evidence=None):
    poses=np.asarray(obs["base_pose_world"],float)
    m=np.asarray([np.asarray(obs["fingertip_position_base"][i]).mean(axis=0)@
                  rotation_wxyz(poses[i,3:]).T+poses[i,:3] for i in (0,1)])
    center=m.mean(axis=0)
    axis=m[1,:2]-m[0,:2]; span=np.linalg.norm(axis)
    if span<.10: return dict(status="uncertain",reason="grasp span too small"),[]
    axis/=span; normal=np.array([-axis[1],axis[0]])
    grid=Grid(center[:2]); grid.robot_geometry=model
    prepared=model.prepare(obs,runtime=True)
    if model.runtime_hold: return dict(status="uncertain",reason="robot FK mismatch"),[]
    if evidence is not None:
        from approach_mapping import shaded_fabric_mask
    points=[]; sources=[]; colors=[]
    for i in (0,1):
        k=i+3; rgb=obs["rgb"][k]; z=obs["depth"][k,...,0]
        valid=obs["depth_valid"][k,...,0].astype(bool)&np.isfinite(z)&(z>.08)&(z<8.)
        gold=gold_mask(rgb); blue=blue_mask(rgb)
        v,u=np.nonzero(valid&(shaded_fabric_mask(rgb,z,valid) if evidence is not None else (gold|blue)))
        h,w=z.shape; f=w/(2*np.tan(np.deg2rad(hfov)/2)); d=z[v,u]
        p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
        p=(p@matrix[:3,:3].T+matrix[:3,3])@rotation_wxyz(poses[i,3:]).T+poses[i,:3]
        keep=~grid.robot_mask(p,obs,prepared)
        points.append(p[keep]); sources.append(np.column_stack((np.full(len(p),k),u,v))[keep])
        colors.append(gold[v,u][keep])
    p=np.concatenate(points); s=np.concatenate(sources); gold=np.concatenate(colors)
    cloth,counts=grasp_anchored_cloud(p,m)
    # Exact identity of retained points, including duplicate observations.
    keys={tuple(x) for x in cloth}
    connected=np.array([tuple(x) in keys for x in p],bool)
    ids=np.flatnonzero(connected&gold)
    report=dict(status="uncertain",grasp_center_world_m=center.tolist(),
                grasp_midpoints_world_m=m.tolist(),grasp_span_m=float(span),
                grasp_axis_xy=axis.tolist(),connected_gold_points=len(ids),
                connected_fabric_points=len(cloth),near_grasps=counts)
    if evidence is not None:
        evidence.update(points=p[connected], sources=s[connected], gold=gold[connected])
    proposals=[]
    if min(counts)<8 or len(ids)<12:
        report["reason"]="insufficient connected gold evidence"; return report,proposals
    for group in clusters(p[ids],.035):
        ix=ids[group]
        if len(ix)<8: continue
        q=p[ix]
        # Equal spatial voxel weighting to reduce near-camera bias.
        _,unique=np.unique(np.floor(q/.012).astype(int),axis=0,return_index=True)
        q=q[unique]; local=q-center
        along=local[:,:2]@axis; across=local[:,:2]@normal
        lo,hi=np.percentile(along,[5,95])
        c=np.median(q,axis=0)
        width=float(hi-lo)
        # Broad gold rim hypothesis: long transverse support on both sides.
        # Do not classify a short collar cluster as a hem merely by height.
        both=bool(lo<-.18*span and hi>.18*span)
        cov=np.cov(q[:,:2].T) if len(q)>2 else np.zeros((2,2))
        eig,vec=np.linalg.eigh(cov); direction=vec[:,-1]
        if direction@axis<0: direction=-direction
        angle=float(np.degrees(np.arctan2(direction@normal,direction@axis)))
        proposals.append(dict(points=len(ix),voxels=len(q),center_world_m=c.tolist(),
            center_offset_world_m=(c-center).tolist(),transverse_width_m=width,
            transverse_bounds_m=[float(lo),float(hi)],
            normal_bounds_m=np.percentile(across,[5,95]).tolist(),
            height_bounds_m=np.percentile(q[:,2],[5,95]).tolist(),
            both_grasp_sides=both,axis_xy=direction.tolist(),axis_relative_deg=angle,
            cameras=sorted(set(s[ix,0].tolist())),sources=s[ix]))
    proposals.sort(key=lambda x:-x["transverse_width_m"])
    valid=[x for x in proposals if x["both_grasp_sides"] and x["transverse_width_m"]>=.55*span and x["voxels"]>=10]
    if len(valid)==1:
        report.update(status="provisional",reason="one broad bilateral gold rim proposal",
            selected={k:v for k,v in valid[0].items() if k!="sources"})
    else:
        report["reason"]="no unique broad bilateral rim; visible fragments may be disconnected"
    report["proposals"]=[{k:v for k,v in x.items() if k!="sources"} for x in proposals]
    return report,proposals
