"""Rear neckline experiment, using visible RGB-D opening boundaries only.
No ground-truth garment topology; ambiguous or occluded necklines are not
replaced with a generic upper-hem target.
"""
import numpy as np
from scipy import ndimage as ndi
from rear_collar_footprint import RearCollarFootprint
from geometry import rotation_wxyz
from perception import gold_mask, blue_mask

class RearNecklineGrasp(RearCollarFootprint):
    def reset(self):
        super().reset()
        self.neckline_history=[]

    def select(self,obs):
        k=self.helper+3
        prepared=self.mask.prepare(obs,runtime=True)
        if self.mask.runtime_hold: return None
        rgb=np.asarray(obs["rgb"][k])
        depth=np.asarray(obs["depth"][k,...,0],float)
        valid=np.asarray(obs["depth_valid"][k,...,0],bool)&np.isfinite(depth)&(depth>.08)&(depth<8.)
        gold=gold_mask(rgb)
        fabric=gold|blue_mask(rgb)
        v,u=np.nonzero(fabric&valid)
        if not len(v): return None
        h,w=depth.shape
        f=w/(2*np.tan(np.deg2rad(self.hfov)/2))
        d=depth[v,u]
        p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
        pose=np.asarray(obs["base_pose_world"][self.helper],float)
        p=(p@self.matrix[:3,:3].T+self.matrix[:3,3])@rotation_wxyz(pose[3:]).T+pose[:3]
        local=(p-self.origin)@self.R.T
        keep=(~self.grid.robot_mask(p,obs,prepared))&(abs(local[:,0])<.55)&(local[:,1]>-.85)&(local[:,1]<.48)&(local[:,2]>-.85)&(local[:,2]<.35)
        v,u,p,local=v[keep],u[keep],p[keep],local[keep]
        if len(p)<12: return None
        usable=np.zeros_like(fabric); usable[v,u]=True
        # Close tiny segmentation gaps, not large open garment boundaries.
        silhouette=ndi.binary_closing(usable,iterations=1)|usable
        holes=ndi.binary_fill_holes(silhouette)&~silhouette
        labels,n=ndi.label(holes)
        hand_world=self.origin+self.hl@self.R
        hand_distance=np.min(np.linalg.norm(p[:,None,:]-hand_world[None,:,:],axis=2),axis=1)
        candidates=[]; rows=[]
        for label in range(1,n+1):
            hole=labels==label
            area=int(hole.sum())
            if area<6: continue
            ring=ndi.binary_dilation(hole,iterations=3)&usable
            ids=np.flatnonzero(ring[v,u])
            if len(ids)<6: continue
            l=local[ids]
            span=float(np.ptp(l[:,0]))
            zspan=float(np.ptp(l[:,2]))
            yspan=float(np.ptp(l[:,1]))
            gold_fraction=float(np.mean(gold[v[ids],u[ids]]))
            dist=float(np.median(hand_distance[ids]))
            center=l.mean(0)
            # A bilateral hem spans both hands; sleeve openings are lateral.
            # Prefer a compact central opening separated from the hand region.
            row=dict(area_px=area,ring_points=len(ids),span_m=span,
                vertical_span_m=zspan,depth_span_m=yspan,gold_fraction=gold_fraction,
                hand_distance_m=dist,center_local_m=center.tolist())
            if span>.85*float(np.ptp(self.hl[:,0])) or abs(center[0])>.22 or dist<.09:
                row["rejected"]="bilateral_or_lateral_hand_region"
                rows.append(row); continue
            if max(span,zspan,yspan)<.045:
                row["rejected"]="tiny_segmentation_hole"
                rows.append(row); continue
            # Prefer gold boundary if present; actual visible fabric only.
            rim=ids[gold[v[ids],u[ids]]]
            if len(rim)<3: rim=ids
            # Rear lip is the camera-facing depth layer of this opening.
            # Favor central fabric on that lip, rather than reaching through it.
            ranges=np.linalg.norm(p[rim]-pose[:3],axis=1)
            ideal=float(np.percentile(ranges,25))
            rank=2.*abs(local[rim,0]-center[0])+abs(ranges-ideal)
            j=int(rim[np.argmin(rank)])
            score=2.*dist-2.5*abs(center[0])+.15*gold_fraction-.4*span
            row.update(score=float(score),selected_world_m=p[j].tolist(),selected_uv=[int(u[j]),int(v[j])])
            rows.append(row); candidates.append((score,j))
        self.neckline_history.append(dict(step=self.total,camera=k,visible_fabric_points=len(p),
            opening_candidates=rows))
        if not candidates: return None
        _,j=max(candidates,key=lambda item:item[0])
        self.target_log.append(dict(step=self.total,camera=k,source="visible_compact_opening_boundary",
            selected_world_m=p[j].tolist(),selected_uv=[int(u[j]),int(v[j])],
            selected_human_local_m=local[j].tolist(),hand_distance_m=float(hand_distance[j])))
        return p[j]

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out["neckline_history"]=self.neckline_history
        out["neckline_limitation"]="Compact visible opening candidate, not verified collar; occlusion may prevent selection."
        return out

def make_controller(params):
    return RearNecklineGrasp(params)
