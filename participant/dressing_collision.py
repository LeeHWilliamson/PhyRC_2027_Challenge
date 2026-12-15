"""Dressing-only cloth classification and narrow-phase robot checks.

No object ground truth. A projected hole alone is not evidence of cloth.
"""
import numpy as np
from geometry import rotation_wxyz
from perception import blue_mask, gold_mask
from approach_mapping import shaded_fabric_mask

DISTAL = {"gripper_finger_left_link", "gripper_finger_right_link",
          "gripper_fingertip_left_link", "gripper_fingertip_right_link"}


def cloth_mask(rgb, depth, valid):
    z=np.asarray(depth,float)
    valid=np.asarray(valid,bool)&np.isfinite(z)&(z>.08)&(z<8.)
    r,g,b=np.asarray(rgb,float)[...,:3].transpose(2,0,1)
    confident=(blue_mask(rgb)|gold_mask(rgb))&valid
    # Protect skin-like and neutral striped clothing returns, including
    # returns within the projected hem. Only colored fabric can grow.
    blue=(b>=np.maximum(r,g)*1.10+3)&(b-np.minimum(r,g)>=7)
    gold=(np.minimum(r,g)>=1.15*b+5)&(np.minimum(r,g)-b>=12)
    eligible=valid&(blue|gold)
    seed=(shaded_fabric_mask(rgb,z,valid)&eligible)|confident
    # A bounded local enclosure: opposing confident returns in a row or
    # column, at compatible depth. No convex hull or unconditional hole fill.
    h,w=z.shape
    out=seed.copy()
    for axis in (0,1):
        s=seed if axis==0 else seed.T
        d=z if axis==0 else z.T
        e=eligible if axis==0 else eligible.T
        result=out if axis==0 else out.T
        for a in range(1,5):
            for bdist in range(1,5):
                if a+bdist>=s.shape[0]: continue
                mid=slice(a,s.shape[0]-bdist)
                left=slice(0,s.shape[0]-a-bdist)
                right=slice(a+bdist,s.shape[0])
                with np.errstate(invalid="ignore"):
                    good=(s[left]&s[right]&e[mid]&
                          (abs(d[mid]-d[left])<=.035)&
                          (abs(d[mid]-d[right])<=.035))
                result[mid]|=good
    return out


def distal_hits(points, model, future, robot, component, margin=.012):
    """Union of authored link-local boxes, not their world AABB.
    Keep the same margin; unknown components are not exempt.
    """
    pose=np.asarray(future["base_pose_world"][robot],float)
    q=np.asarray(future["joint_position"][robot],float)
    t=model.transforms(q)
    base=(np.asarray(points)-pose[:3])@rotation_wxyz(pose[3:])
    hit=np.zeros(len(base),bool)
    matched=False
    for link,name,lo,hi in model.boxes:
        if name!=component: continue
        matched=True
        tf=t[link]
        local=(base-tf[:3,3])@tf[:3,:3]
        hit|=np.all((local>=lo-margin)&(local<=hi+margin),axis=1)
    return hit if matched else np.ones(len(base),bool)


def cloth_returns(obs, sources):
    """Classification at the original current RGB-D pixels."""
    out=np.zeros(len(sources),bool)
    for k in (3,4):
        ids=np.flatnonzero(sources[:,0]==k)
        if not len(ids): continue
        mask=cloth_mask(obs["rgb"][k],obs["depth"][k,...,0],
                        obs["depth_valid"][k,...,0])
        out[ids]=mask[sources[ids,2],sources[ids,1]]
    return out
