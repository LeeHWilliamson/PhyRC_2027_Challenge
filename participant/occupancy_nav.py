"""Shared head RGB-D occupancy and grid search, public observations only."""
import heapq
import numpy as np
from geometry import rotation_wxyz
from perception import blue_mask,gold_mask

class Grid:
    def __init__(self,center,res=.05,half=5.):
        self.res=res
        self.origin=np.asarray(center)-half
        self.n=int(2*half/res)+1
        self.hits=np.zeros((self.n,self.n),bool)
        self.seen=np.zeros_like(self.hits)
        self.blocked=self.hits.copy()

    def cell(self,p):
        return tuple(np.rint((np.asarray(p)-self.origin)/self.res).astype(int))

    def world(self,c):
        return self.origin+self.res*np.asarray(c)

    def inside(self,c):
        return 0<=c[0]<self.n and 0<=c[1]<self.n

    def observe(self,obs,matrix,hfov):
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
            fabric=(blue_mask(rgb)|gold_mask(rgb))[v,u]
            valid_body=np.ones(len(p),dtype=bool)
            for base in obs['base_pose_world']:
                valid_body &= np.linalg.norm(p[:,:2]-base[:2],axis=1)>.30
            obstacle=(p[:,2]>.045)&(p[:,2]<1.65)&valid_body&~fabric
            cells=np.rint((p[:,:2]-self.origin)/self.res).astype(int)
            inside=np.all((cells>=0)&(cells<self.n),axis=1)
            c=cells[inside&obstacle]
            self.hits[c[:,0],c[:,1]]=True
            # Sample ground-plane projection of observed rays. Unknown is
            # penalized, not certified clear; no ray erases persistent hits.
            for t in np.linspace(.05,1.,25):
                q=np.rint((eye[:2]+t*(p[::3,:2]-eye[:2])-self.origin)/self.res).astype(int)
                q=q[np.all((q>=0)&(q<self.n),axis=1)]
                self.seen[q[:,0],q[:,1]]=True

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
        out|=((xx-h[0])**2+(yy-h[1])**2)<(holder_radius/self.res)**2
        self.blocked=out

    def line(self,a,b):
        return [tuple(q) for q in np.rint(np.linspace(a,b,max(2,int(np.linalg.norm(np.subtract(a,b))*2)+1))).astype(int)]

    def clear(self,a,b):
        return all(self.inside(c) and not self.blocked[c] for c in self.line(a,b))

    def search(self,start,goals):
        """One Dijkstra search for all candidates, with unknown-cell penalty."""
        start=self.cell(start)
        if not self.inside(start): return {}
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
