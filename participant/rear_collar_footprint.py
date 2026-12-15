"""Rear collar repositioning with directional configuration-space routing.
Public RGB-D, static robot FK; no privileged garment geometry.
"""
import heapq
import numpy as np
from rear_collar_navigation import RearCollarNavigation
from formation_turn import footprint
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle

class RearCollarFootprint(RearCollarNavigation):
    def reset(self):
        super().reset()
        self.config_log=[]
        self.veto_log=[]
        self.veto_count=0
        self.path_yaw=[]
        self.failed_edges=set()
        self.route_source=None
        self.route_goal=None

    def traveling(self):
        return self.phase in ("nav_route","face_human","wrist_neutral")

    def allow_garment_contact(self,i):
        return not (self.traveling() and i==self.helper)

    def advisory_hand_hit(self,i,name,j,dt,prospective):
        if self.traveling() and i==self.helper: return False
        return super().advisory_hand_hit(i,name,j,dt,prospective)

    def checked(self,obs,a):
        b=super().checked(obs,a)
        if self.traveling() and not np.allclose(a,b):
            self.veto_count+=1
            if len(self.veto_log)<300:
                self.veto_log.append(dict(step=self.total,phase=self.phase,requested=a.tolist(),
                    admitted=b.tolist(),collision=self.last_collision))
        return b

    def configuration_maps(self,obs):
        g=self.nav
        p=np.asarray(obs["base_pose_world"],float)
        q=np.asarray(obs["joint_position"],float)
        i=self.helper
        yaw=yaw_from_pose(p[i])
        # 16 directional states, anchored at measured heading, including exact
        # face-human heading as a final separately checked orientation.
        angles=yaw+np.arange(16)*2*np.pi/16
        parts=footprint(self.physical,obs)
        partner=parts[self.holder]
        # Merge current and remembered supported samples (including fabric).
        points=np.asarray(self.points,float).reshape(-1,3)
        if len(g.obstacle_points):
            points=np.concatenate((points,g.obstacle_points))
        # The partner is masked out of RGB-D; add its actual component boxes.
        # Rasterize forbidden base-center rectangles for each height slice.
        maps=[]
        local=[(name,(v-p[i,:3])@rotation_wxyz(p[i,3:])) for name,v in parts[i]]
        # Also rasterize halfway orientations to reject rotation edges whose
        # endpoints are clear but intermediate footprint is obstructed.
        for theta in np.r_[angles,angles+np.pi/16]:
            c,s=np.cos(theta),np.sin(theta)
            rot=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
            diff=np.zeros((g.n+1,g.n+1),np.int32)
            def stamp(lo,hi):
                aa=np.ceil((lo-g.origin)/g.res-1e-8).astype(int).reshape(-1,2)
                bb=np.floor((hi-g.origin)/g.res+1e-8).astype(int).reshape(-1,2)
                ok=np.all(bb>=0,axis=1)&np.all(aa<g.n,axis=1)&np.all(aa<=bb,axis=1)
                aa=np.clip(aa[ok],0,g.n-1); bb=np.clip(bb[ok],0,g.n-1)+1
                np.add.at(diff,(aa[:,0],aa[:,1]),1); np.add.at(diff,(bb[:,0],aa[:,1]),-1)
                np.add.at(diff,(aa[:,0],bb[:,1]),-1); np.add.at(diff,(bb[:,0],bb[:,1]),1)
            for name,v in local:
                w=v@rot.T
                lo=w.min(0); hi=w.max(0)
                if name in ("base","column","head"):
                    rad=.18 if name=="column" else .22
                    center=w[:,:2].mean(0); lo[:2]=center-rad; hi[:2]=center+rad
                zlo,zhi=lo[2]+p[i,2]-.012,hi[2]+p[i,2]+.012
                pts=points[(points[:,2]>=zlo)&(points[:,2]<=zhi),:2]
                if len(pts): stamp(pts-hi[:2]-.018,pts-lo[:2]+.018)
                for _,v2 in partner:
                    l,h=v2.min(0),v2.max(0)
                    if h[2]>=zlo and l[2]<=zhi:
                        stamp(l[:2]-hi[:2]-.012,h[:2]-lo[:2]+.012)
            maps.append(diff.cumsum(0).cumsum(1)[:g.n,:g.n]>0)
        return np.asarray(maps),angles

    def plan(self,obs):
        self.map_nav(obs)
        self.refresh(obs)
        g=self.nav
        p=np.asarray(obs["base_pose_world"],float)
        start=g.cell(p[self.helper,:2])
        maps,angles=self.configuration_maps(obs)
        self.last_plan=self.nav_ticks
        self.path=[]; self.path_yaw=[]
        if not g.inside(start):
            self.nav_log.append(dict(step=self.total,event="outside_map")); return
        # Use nearest yaw bin to desired front-facing heading.
        target_bin=int(np.argmin([abs(wrap_angle(self.face_yaw-t)) for t in angles]))
        goals={}
        for y in np.arange(-1.05,-.49,.05):
            for x in np.arange(-.30,.301,.05):
                xy=self.origin[:2]+x*self.R[0,:2]+y*self.R[1,:2]
                c=g.cell(xy)
                if g.inside(c) and not maps[target_bin,c[0],c[1]]:
                    goals[(c[0],c[1],target_bin)]=2.5*abs(x)+2.*abs(y+.75)
        initial=(start[0],start[1],0)
        dist={initial:0.}; prev={}; queue=[(0.,initial)]
        chosen=None; best=float("inf"); expanded=0
        # Bounded local Dijkstra with rotation and translation edges.
        while queue and expanded<100000:
            cost,u=heapq.heappop(queue)
            if cost!=dist[u]: continue
            if cost>=best: break
            expanded+=1
            if u in goals and cost+goals[u]<best:
                chosen=u; best=cost+goals[u]
            x,y,k=u
            for dx,dy,dk in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),
                (1,1,0),(1,-1,0),(-1,1,0),(-1,-1,0),(0,0,1),(0,0,-1)):
                v=(x+dx,y+dy,(k+dk)%16)
                if not g.inside(v[:2]) or maps[v[2],v[0],v[1]]: continue
                if dx and dy and (maps[k,x+dx,y] or maps[k,x,y+dy]): continue
                if dk and (maps[k,x,y] or maps[16+(k if dk>0 else (k-1)%16),x,y]): continue
                # Reject exact edges recently blocked in execution, keyed by
                # world cell and quantized absolute orientation.
                edge=self.edge_key(g.world(u[:2]),g.world(v[:2]),angles[k],angles[v[2]])
                if edge in self.failed_edges: continue
                new=cost+(.10 if dk else g.res*np.hypot(dx,dy)*(1. if g.seen[v[:2]] else 2.5))
                if new<dist.get(v,float("inf")):
                    dist[v]=new; prev[v]=u; heapq.heappush(queue,(new,v))
        self.config_log.append(dict(step=self.total,expanded=expanded,goal_count=len(goals),
            start_blocked=bool(maps[0,start[0],start[1]]),chosen=None if chosen is None else [int(v) for v in chosen]))
        if chosen is None:
            self.nav_log.append(dict(step=self.total,event="no_route",start=[int(v) for v in start], candidates=len(goals)))
            return
        seq=[chosen]
        while seq[-1]!=initial: seq.append(prev[seq[-1]])
        seq.reverse()
        self.path=[g.world(v[:2]) for v in seq[1:]]
        self.path_yaw=[float(angles[v[2]]) for v in seq[1:]]
        self.stage_goal=g.world(chosen[:2])
        self.route_source=(p[self.helper,:2].copy(),yaw_from_pose(p[self.helper]))
        self.route_goal=None
        self.last_progress=None; self.last_progress_tick=self.nav_ticks
        self.nav_log.append(dict(step=self.total,event="route",goal=self.stage_goal.tolist(),
            cost=float(best),path=[v.tolist() for v in self.path],yaw_rad=self.path_yaw.copy()))

    def edge_key(self,a,b,y0,y1):
        def k(y): return int(round(wrap_angle(y)/(2*np.pi/16)))%16
        return (*self.nav.cell(a),*self.nav.cell(b),k(y0),k(y1))

    def __call__(self,obs):
        if self.status(obs)!="running": return np.zeros((2,9),np.float32)
        if self.phase!="nav_route": return super().__call__(obs)
        a=np.zeros((2,9),np.float32)
        self.total+=1; self.n+=1; self.nav_ticks+=1
        i=self.helper
        if not bool(np.asarray(obs["gripper_close_command"]).reshape(2)[self.holder]):
            self.fail("Retained gripper opened"); return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        pose=np.asarray(obs["base_pose_world"][i],float)
        yaw=yaw_from_pose(pose)
        if self.path:
            d=float(np.linalg.norm(self.path[0]-pose[:2]))
            e=abs(wrap_angle(self.path_yaw[0]-yaw))
            if d<.025 and e<.055:
                self.path.pop(0); self.path_yaw.pop(0)
                self.route_source=(pose[:2].copy(),yaw)
                self.last_progress=None; self.last_progress_tick=self.nav_ticks
        if not self.path and self.nav_log and self.nav_log[-1]["event"]=="route" and np.linalg.norm(self.stage_goal-pose[:2])<.045:
            self.change("face_human"); return a
        if self.path:
            metric=float(np.linalg.norm(self.path[0]-pose[:2])+.20*abs(wrap_angle(self.path_yaw[0]-yaw)))
            if self.last_progress is None or metric<self.last_progress-.008:
                self.last_progress=metric; self.last_progress_tick=self.nav_ticks
            if self.nav_ticks-self.last_progress_tick>=40:
                src,sy=self.route_source
                self.failed_edges.add(self.edge_key(src,self.path[0],sy,self.path_yaw[0]))
                self.nav_log.append(dict(step=self.total,event="stalled_edge",from_xy=src.tolist(),
                    to_xy=self.path[0].tolist(),collision=self.last_collision))
                self.path=[]; self.path_yaw=[]
        if not self.path and self.nav_ticks-self.last_plan>=10: self.plan(obs)
        if self.n>=700:
            self.result["navigation_advisory"]="Directional navigation budget exhausted; attempt from attained pose"
            self.change("face_human"); return a
        if not self.path: return a
        delta=self.path[0]-pose[:2]
        yerr=wrap_angle(self.path_yaw[0]-yaw)
        a[i,2]=np.clip(1.3*yerr,-.16,.16)
        if abs(yerr)<.07:
            v=rotation_wxyz(pose[3:]).T@np.r_[delta,0.]
            a[i,:2]=np.clip(3.*v[:2],-.18,.18)
        return self.checked(obs,a)

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out.update(configuration_plans=self.config_log,travel_veto_count=self.veto_count,
            travel_veto_events=self.veto_log,failed_edge_count=len(self.failed_edges))
        return out

def make_controller(params):
    return RearCollarFootprint(params)
