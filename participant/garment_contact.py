"""Local intentional garment contact, not a global obstacle mask."""
import numpy as np
from geometry import rotation_wxyz
from perception import blue_mask
from human_approach import grasp_anchored_cloud

FINGERS={"gripper_finger_right_link","gripper_finger_left_link"}

class GarmentContact:
    def __init__(self,obs,matrix,hfov):
        poses=np.asarray(obs["base_pose_world"],float)
        self.grasps=np.asarray([np.asarray(obs["fingertip_position_base"][i]).mean(0)@rotation_wxyz(poses[i,3:]).T+poses[i,:3] for i in (0,1)])
        self.closed=np.asarray(obs["gripper_close_command"],bool).reshape(2)
        points=[]
        for k in (3,4):
            rgb=obs["rgb"][k]; z=obs["depth"][k,...,0]
            valid=obs["depth_valid"][k,...,0].astype(bool)&np.isfinite(z)&(z>.08)&(z<8.)
            v,u=np.nonzero(valid&blue_mask(rgb))
            h,w=z.shape; f=w/(2*np.tan(np.deg2rad(hfov)/2))
            d=z[v,u]
            p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
            p=(p@matrix[:3,:3].T+matrix[:3,3])@rotation_wxyz(poses[k-3,3:]).T+poses[k-3,:3]
            # Only the local grasp neighborhoods are needed.
            near=np.min(np.linalg.norm(p[:,None,:]-self.grasps[None,:,:],axis=2),axis=1)<.16
            points.append(p[near])
        p=np.concatenate(points)
        _,ids=np.unique(np.floor(p/.004).astype(int),axis=0,return_index=True)
        self.cloud,self.counts=grasp_anchored_cloud(p[ids],self.grasps)

    def evidence(self,robot,component,point,rgb):
        if component not in FINGERS or not self.closed[robot] or self.counts[robot]<8 or rgb is None:
            return None
        r,g,b=map(float,rgb[:3])
        if not (3<=b<=90 and b>=1.5*max(r,g)+2): return None
        distance=float(np.linalg.norm(np.asarray(point)-self.grasps[robot]))
        if distance>.10: return None
        d=np.linalg.norm(self.cloud-np.asarray(point),axis=1)
        n=int(np.count_nonzero(d<=.04))
        if n<3: return None
        return dict(grasp_distance_m=distance,nearby_confident_points=n,nearest_confident_m=float(d.min()))
