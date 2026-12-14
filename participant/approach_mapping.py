"""Public RGB-D mapping refinements for G7; no privileged scene information."""
import numpy as np
from geometry import rotation_wxyz
from perception import blue_mask, gold_mask
from formation_turn import transport_fabric_mask, ObstacleMemory

def shaded_fabric_mask(rgb,depth,valid):
    """Recover dark blue interior pixels via bounded depth-connected growth.

    Only chromatically blue-biased dark pixels may propagate; neutral black
    (e.g. human clothing) is deliberately not eligible. Limit cumulative
    depth drift relative to the original confident seed, and pixel distance.
    """
    z=np.asarray(depth,float)
    valid=np.asarray(valid,bool)&np.isfinite(z)&(z>.08)&(z<8.)
    c=np.asarray(rgb,float)
    r,g,b=c[...,:3].transpose(2,0,1)
    seed=(blue_mask(rgb)|gold_mask(rgb))&valid
    dark=valid&(b>=3)&(b<=90)&(b>=1.5*np.maximum(r,g)+2)
    reached=seed.copy()
    anchor=np.where(seed,z,0.)
    h,w=z.shape
    for _ in range(8):
        old=reached.copy(); previous=anchor.copy()
        for dv,du in ((-1,0),(1,0),(0,-1),(0,1)):
            dst=(slice(max(0,dv),min(h,h+dv)),slice(max(0,du),min(w,w+du)))
            src=(slice(max(0,-dv),min(h,h-dv)),slice(max(0,-du),min(w,w-du)))
            with np.errstate(invalid="ignore"):
                add=dark[dst]&~reached[dst]&old[src]&(abs(z[dst]-z[src])<=.035)&(abs(z[dst]-previous[src])<=.06)
            reached[dst]|=add
            anchor[dst][add]=previous[src][add]
        if np.array_equal(old,reached): break
    return transport_fabric_mask(rgb,z,valid)|reached

def free_space_evidence(points,obs,matrix,hfov,margin=.075):
    """A point is contradicted only by a valid 3x3 patch entirely behind it.

    A foreground surface, invalid depth, image boundary or out-of-view point
    is not clearance evidence. Optical-axis depth, same pixel convention
    as Grid.observe. Returns one boolean per point, union of public heads.
    """
    p=np.asarray(points,float).reshape(-1,3)
    clear=np.zeros(len(p),bool)
    for i in (0,1):
        pose=np.asarray(obs["base_pose_world"][i],float)
        q=((p-pose[:3])@rotation_wxyz(pose[3:])-matrix[:3,3])@matrix[:3,:3]
        z=obs["depth"][i+3,...,0]
        valid=obs["depth_valid"][i+3,...,0].astype(bool)&np.isfinite(z)&(z>.08)&(z<8.)
        h,w=z.shape; f=w/(2*np.tan(np.deg2rad(hfov)/2))
        ids=np.flatnonzero(np.isfinite(q).all(axis=1)&(q[:,2]>.08)&(q[:,2]<8.))
        if not len(ids): continue
        u=np.rint(q[ids,0]*f/q[ids,2]+(w-1)/2).astype(int)
        v=np.rint(q[ids,1]*f/q[ids,2]+(h-1)/2).astype(int)
        inside=(u>=1)&(u<w-1)&(v>=1)&(v<h-1)
        ids=ids[inside]; u=u[inside]; v=v[inside]
        good=np.ones(len(ids),bool)
        for dv in (-1,0,1):
            for du in (-1,0,1):
                good &= valid[v+dv,u+du]&(z[v+dv,u+du]>q[ids,2]+margin)
        clear[ids[good]]=True
    return clear

class ClearingObstacleMemory(ObstacleMemory):
    """Require three distinct refreshes with direct free-space evidence.

    Current supported occupancy in the same or adjacent voxel vetoes removal.
    Evidence is reset on any non-contradicting refresh, including occlusion.
    No age-only expiration of persistent obstacles.
    """
    def __init__(self):
        super().__init__()
        self.cleared=0
        self.clear_events=[]

    def contradict(self,obs,matrix,hfov,step,current_points):
        keys=[k for k,r in self.rows.items() if r["persistent"] and r["last"]<step]
        if not keys: return
        occupied=set(map(tuple,np.floor(np.asarray(current_points).reshape(-1,3)/.025).astype(int)))
        points=np.asarray([self.rows[k]["point"] for k in keys])
        evidence=free_space_evidence(points,obs,matrix,hfov)
        for k,yes in zip(keys,evidence):
            row=self.rows[k]
            if row.get("last_clear_check")==step: continue
            row["last_clear_check"]=step
            if yes:
                x,y,z=k[:3]
                yes=not any((x+a,y+b,z+c) in occupied for a in (-1,0,1) for b in (-1,0,1) for c in (-1,0,1))
            row["clear_count"]=row.get("clear_count",0)+1 if yes else 0
            if row["clear_count"]>=3:
                self.cleared+=1
                if len(self.clear_events)<100:
                    self.clear_events.append(dict(step=step,point_world_m=row["point"].tolist(),
                        source=row["source"].tolist(),last_seen_step=int(row["last"]),rgb=row["rgb"]))
                del self.rows[k]

    def update(self,points,sources,poses,step,rgb=None):
        super().update(points,sources,poses,step,rgb)
        for row in self.rows.values():
            if row["last"]==step: row["clear_count"]=0
