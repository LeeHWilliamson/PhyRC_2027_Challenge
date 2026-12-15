"""Development probe: grasp lower central fabric, not a verified neckline."""
import numpy as np
from rear_collar_footprint import RearCollarFootprint
from geometry import rotation_wxyz
from perception import blue_mask, gold_mask

class RearLowerCenterGrasp(RearCollarFootprint):
    def select(self,obs):
        k=self.helper+3
        prepared=self.mask.prepare(obs,runtime=True)
        if self.mask.runtime_hold: return None
        rgb=np.asarray(obs["rgb"][k])
        depth=np.asarray(obs["depth"][k,...,0],float)
        valid=np.asarray(obs["depth_valid"][k,...,0],bool)&np.isfinite(depth)&(depth>.08)&(depth<8.)
        v,u=np.nonzero(valid&(blue_mask(rgb)|gold_mask(rgb)))
        if not len(v): return None
        h,w=depth.shape
        f=w/(2*np.tan(np.deg2rad(self.hfov)/2))
        d=depth[v,u]
        p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
        pose=np.asarray(obs["base_pose_world"][self.helper],float)
        p=(p@self.matrix[:3,:3].T+self.matrix[:3,3])@rotation_wxyz(pose[3:]).T+pose[:3]
        l=(p-self.origin)@self.R.T
        keep=(~self.grid.robot_mask(p,obs,prepared))&(abs(l[:,0])<.65)&(l[:,1]>-.85)&(l[:,1]<.48)&(l[:,2]>-.85)&(l[:,2]<.35)
        p,l,v,u=p[keep],l[keep],v[keep],u[keep]
        if not len(p): return None
        _,ix=np.unique(np.floor(p/.008).astype(int),axis=0,return_index=True)
        p,l,v,u=p[ix],l[ix],v[ix],u[ix]
        bounds=np.percentile(l[:,0],[5,95])
        center=float(bounds.mean())
        # Use the lower edge of the central portion, not an isolated lowest
        # corner. Target slightly inside the visible fabric for a pinch.
        band=max(.045,.25*float(np.ptp(bounds)))
        ids=np.flatnonzero(abs(l[:,0]-center)<=band)
        if not len(ids): ids=np.arange(len(p))
        bottom=float(np.percentile(l[ids,2],5))
        desired=bottom+.025
        rank=abs(l[ids,2]-desired)+.65*abs(l[ids,0]-center)
        j=int(ids[np.argmin(rank)])
        self.result["target_kind"]="lower central visible fabric; neckline not asserted"
        self.target_log.append(dict(step=self.total,camera=k,source="lower_center_fabric",
            fabric_voxels=len(p),central_voxels=len(ids),lateral_bounds_m=bounds.tolist(),
            central_bottom_local_z_m=bottom,desired_local_z_m=desired,
            selected_world_m=p[j].tolist(),selected_uv=[int(u[j]),int(v[j])],
            selected_human_local_m=l[j].tolist(),center_error_m=float(abs(l[j,0]-center))))
        return p[j]

def make_controller(params):
    return RearLowerCenterGrasp(params)
