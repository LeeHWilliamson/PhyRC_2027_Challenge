"""Shared head RGB-D occupancy and grid search, public observations only."""
import heapq
import numpy as np
from geometry import rotation_wxyz
from perception import blue_mask,gold_mask

class Grid:
    def __init__(self,center,res=.05,half=5.,local_height_aware=False):
        self.res=res
        self.origin=np.asarray(center)-half
        self.n=int(2*half/res)+1
        self.hits=np.zeros((self.n,self.n),bool)
        self.seen=np.zeros_like(self.hits)
        self.blocked=self.hits.copy()
        self.self_filtered=0
        self.holder_exclusion=self.hits.copy()
        self.local_height_aware=bool(local_height_aware)
        self.obstacle_points=np.empty((0,3),float)
        # Parallel rows: camera index, source pixel u, source pixel v.
        self.obstacle_sources=np.empty((0,3),dtype=np.int32)
        self.elevated_points=np.empty((0,3),float)
        self.unsupported_samples=0
        self.wrist_filtered=0
        self.robot_geometry=None
        self.fabric_mask_fn=None
        self.include_fabric_obstacles=False
        self.fabric_boundary_counts={}

    def cell(self,p):
        return tuple(np.rint((np.asarray(p)-self.origin)/self.res).astype(int))

    def world(self,c):
        return self.origin+self.res*np.asarray(c)

    def inside(self,c):
        return 0<=c[0]<self.n and 0<=c[1]<self.n

    @staticmethod
    def capsule_mask(p,a,b,radius):
        delta=b-a
        t=np.clip((p-a)@delta/max(float(delta@delta),1e-12),0.,1.)
        return np.linalg.norm(p-a-t[:,None]*delta,axis=1)<=radius

    @staticmethod
    def base_mask(local):
        # Published USD: housing z=.028.. .218 m; wheels reach radius .21479 m.
        return ((np.linalg.norm(local[:,:2],axis=1)<=.24)&
                (local[:,2]>=-.02)&(local[:,2]<=.24))

    @staticmethod
    def column_mask(local):
        return ((np.linalg.norm(local[:,:2],axis=1)<.18)&
                (local[:,2]>=.24)&(local[:,2]<1.65))

    @staticmethod
    def head_mask(local):
        # Published USD mesh audit: radius .211446 m, z=1.499225..1.599205 m.
        # Stretch 4 datasheet: overall height 1.60 m, base diameter .43 m.
        # Seed 47 v4 public RGB-D returns on the head: z=1.5388..1.5734 m,
        # radius=.1803.. .2076 m. Allow modest projection/pose tolerance.
        # Keep the wider mask confined to the head, not the entire column.
        return ((local[:,2]>=1.48)&(local[:,2]<=1.65)&
                (np.linalg.norm(local[:,:2],axis=1)<=.24))

    def robot_mask(self,p,obs,prepared=None):
        if self.robot_geometry is not None and prepared is None:
            prepared=self.robot_geometry.prepare(obs)
        mask=np.zeros(len(p),bool)
        for j,base in enumerate(obs["base_pose_world"]):
            r=rotation_wxyz(base[3:])
            local=(p-base[:3])@r
            # Approximate base and narrow column, not an infinite XY cylinder.
            mask|=self.base_mask(local)
            mask|=self.column_mask(local)
            mask|=self.head_mask(local)
            if self.robot_geometry is not None:
                mask|=self.robot_geometry.mask(local,prepared[j])
                continue
            grasp=np.asarray(obs["grasp_pose_base"][j,:3])
            fingers=np.asarray(obs["fingertip_position_base"][j])
            # Arm telescopes along base X. Use the measured grasp height and
            # lateral offset; cover wrist and fingers separately.
            root=np.array([.06,grasp[1],grasp[2]])
            mask|=self.capsule_mask(local,root,grasp,.095)
            for finger in fingers:
                mask|=self.capsule_mask(local,grasp,finger,.065)
        return mask

    def observe(self,obs,matrix,hfov,prepared=None):
        clouds=[]
        provenance=[]
        if self.robot_geometry is not None and prepared is None:
            prepared=self.robot_geometry.prepare(obs)
        for i in (0,1):
            k=i+3
            rgb=obs["rgb"][k]
            z=obs["depth"][k,...,0]
            valid=obs["depth_valid"][k,...,0].astype(bool)&np.isfinite(z)&(z>.08)&(z<8.)
            v,u=np.nonzero(valid[::3,::3]); v*=3; u*=3
            if not len(v): continue
            h,w=z.shape; f=w/(2*np.tan(np.deg2rad(hfov)/2))
            d=z[v,u]
            p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
            pose=obs["base_pose_world"][i]
            r=rotation_wxyz(pose[3:])
            eye=r@matrix[:3,3]+pose[:3]
            p=(p@matrix[:3,:3].T+matrix[:3,3])@r.T+pose[:3]
            # Exclude observations of own robot and garment (the grasp target).
            confident=blue_mask(rgb)|gold_mask(rgb)
            expanded=confident if self.fabric_mask_fn is None else self.fabric_mask_fn(rgb,z,valid)
            self.fabric_boundary_counts[k]=int(np.count_nonzero((expanded & ~confident)[v,u]))
            fabric=expanded[v,u] if not self.include_fabric_obstacles else np.zeros(len(v),bool)
            robot=self.robot_mask(p,obs,prepared)
            if self.local_height_aware and self.robot_geometry is None:
                wrist=np.zeros(len(p),bool)
                for base,grasp in zip(obs["base_pose_world"],obs["grasp_pose_base"]):
                    local=(p-base[:3])@rotation_wxyz(base[3:])
                    wrist|=np.linalg.norm(local-grasp[:3],axis=1)<.12
                self.wrist_filtered+=int(np.count_nonzero(wrist & ~robot & ~fabric))
                robot|=wrist
            self.self_filtered+=int(np.count_nonzero(robot & ~fabric))
            valid_body=~robot
            obstacle=(p[:,2]>.045)&(p[:,2]<1.65)&valid_body&~fabric
            cells=np.rint((p[:,:2]-self.origin)/self.res).astype(int)
            inside=np.all((cells>=0)&(cells<self.n),axis=1)
            c=cells[inside&obstacle]
            if self.local_height_aware:
                selected=inside&obstacle
                clouds.append(p[selected])
                provenance.append(np.column_stack((np.full(int(selected.sum()),k,dtype=np.int32),u[selected],v[selected])))
            else:
                self.hits[c[:,0],c[:,1]]=True
            # Sample ground-plane projection of observed rays. Unknown is
            # penalized, not certified clear; no ray erases persistent hits.
            for t in np.linspace(.05,1.,25):
                q=np.rint((eye[:2]+t*(p[::3,:2]-eye[:2])-self.origin)/self.res).astype(int)
                q=q[np.all((q>=0)&(q<self.n),axis=1)]
                self.seen[q[:,0],q[:,1]]=True

        if self.local_height_aware:
            # Fresh local map: avoid retaining isolated artifacts indefinitely.
            # Require at least three samples in neighboring 3-D voxels.
            self.hits.fill(False)
            p=np.concatenate(clouds,axis=0) if clouds else np.empty((0,3),float)
            vox=np.floor(p/.05).astype(int)
            keep=supported_voxels(vox)
            self.unsupported_samples=int((~keep).sum())
            self.obstacle_points=p[keep]
            origins=np.concatenate(provenance,axis=0) if provenance else np.empty((0,3),dtype=np.int32)
            self.obstacle_sources=origins[keep].astype(np.int32,copy=False)
            low=self.obstacle_points[self.obstacle_points[:,2]<.32]
            self.elevated_points=self.obstacle_points[self.obstacle_points[:,2]>=.32]
            c=np.rint((low[:,:2]-self.origin)/self.res).astype(int)
            self.hits[c[:,0],c[:,1]]=True

    def swept_arm_clear(self,obs,robot,delta,lift_delta=0.,extension_delta=0.):
        """Approximate swept column/arm envelope against supported depth points.
        Does not certify unobserved space or exact mesh collision clearance.
        """
        self.last_sweep_collision=None
        p=self.obstacle_points
        if not len(p): return True
        pose=obs["base_pose_world"][robot]
        r=rotation_wxyz(pose[3:])
        g=np.asarray(obs["grasp_pose_base"][robot,:3],float)
        tips=np.asarray(obs["fingertip_position_base"][robot],float)
        root=np.array([.06,g[1],g[2]])
        shift=np.asarray(delta,float)
        for t in np.linspace(0,1,max(3,int(np.ceil((np.linalg.norm(shift)+abs(lift_delta)+abs(extension_delta))/.02))+1)):
            local=(p-pose[:3]-t*shift)@r
            # Column moves with base only; use measured height range.
            dz=np.array([0.,0.,t*lift_delta])
            dg=dz+np.array([t*extension_delta,0.,0.])
            masks=(
                ("column",self.column_mask(local)),
                ("head",self.head_mask(local)),
                ("arm",self.capsule_mask(local,root+dz,g+dg,.095)),
                ("wrist",np.linalg.norm(local-g-dg,axis=1)<.12),
                ("finger_0",self.capsule_mask(local,g+dg,tips[0]+dg,.065)),
                ("finger_1",self.capsule_mask(local,g+dg,tips[1]+dg,.065)))
            for name,mask in masks:
                if np.any(mask):
                    self.last_sweep_collision=dict(component=name,fraction=float(t),
                        point_count=int(mask.sum()),points_world_m=p[mask].tolist(),
                        base_shift_world_m=shift.tolist(),lift_delta_m=float(lift_delta),
                        extension_delta_m=float(extension_delta))
                    return False
        return True

    def inflate(self,radius,holder,holder_radius):
        b=np.pad(self.hits,int(np.ceil(radius/self.res)))
        n=self.n; pad=(b.shape[0]-n)//2
        out=np.zeros_like(self.hits)
        for x in range(-pad,pad+1):
            for y in range(-pad,pad+1):
                if np.hypot(x,y)*self.res<=radius:
                    out|=b[pad+x:pad+x+n,pad+y:pad+y+n]
        xx,yy=np.ogrid[:n,:n]
        h=(np.asarray(holder)-self.origin)/self.res
        self.holder_exclusion=((xx-h[0])**2+(yy-h[1])**2)<(holder_radius/self.res)**2
        out|=self.holder_exclusion
        self.blocked=out

    def line(self,a,b):
        return [tuple(q) for q in np.rint(np.linspace(a,b,max(2,int(np.linalg.norm(np.subtract(a,b))*2)+1))).astype(int)]

    def clear(self,a,b,escape=False):
        cells=self.line(a,b)
        if not all(self.inside(c) for c in cells): return False
        # Only the current cell may be exempt, and only if inflation (not
        # a raw hit or the holder exclusion) made it occupied.
        allow=escape and not self.hits[a] and not self.holder_exclusion[a]
        if self.blocked[b]: return False
        return all(not self.blocked[c] or (allow and c==a) for c in cells)

    def search(self,start,goals):
        """One Dijkstra search for all candidates, with unknown-cell penalty."""
        start=self.cell(start)
        if not self.inside(start) or self.hits[start] or self.holder_exclusion[start]: return {}
        # Permit escape from the initial cell only; do not erase obstacles.
        todo={g for g in goals if self.inside(g) and not self.blocked[g]}
        dist={start:0.}; prev={}; queue=[(0.,start)]; found={}
        while queue and todo:
            cost,c=heapq.heappop(queue)
            if cost!=dist[c]: continue
            if c in todo:
                todo.remove(c); found[c]=cost
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                q=(c[0]+dx,c[1]+dy)
                if not self.inside(q) or self.blocked[q]: continue
                if dx and dy and (self.blocked[c[0]+dx,c[1]] or self.blocked[c[0],c[1]+dy]): continue
                new=cost+self.res*np.hypot(dx,dy)*(1. if self.seen[q] else 2.5)
                if new<dist.get(q,float("inf")):
                    dist[q]=new; prev[q]=c; heapq.heappush(queue,(new,q))
        paths={}
        for g,cost in found.items():
            path=[g]
            while path[-1]!=start: path.append(prev[path[-1]])
            path.reverse()
            # Smooth only across observed-free cells; keep short steps.
            paths[g]=(cost,[self.world(c) for c in path])
        return paths

def supported_voxels(vox):
    """At least three samples in a 3x3x3 neighborhood, including duplicates."""
    if not len(vox):
        return np.zeros(0, bool)
    # Pack bounded grid coordinates, keeping a guard cell on either side
    # so a neighbor offset can never wrap around an axis.
    size = np.ptp(vox, axis=0) + 3
    strides = np.array([size[1]*size[2], size[2], 1])
    keys = (vox - vox.min(axis=0) + 1) @ strides
    cells, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    offsets = (np.indices((3,3,3)).reshape(3,-1).T - 1) @ strides
    neighbors = cells[:,None] + offsets
    idx = np.searchsorted(cells, neighbors).clip(max=len(cells)-1)
    support = np.where(cells[idx] == neighbors, counts[idx], 0).sum(axis=1)
    return support[inverse.reshape(-1)] >= 3
