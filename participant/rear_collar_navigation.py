"""Rear collar lift with single-helper public RGB-D navigation."""
import numpy as np
from rear_collar_lift import RearCollarLift
from dual_tabletop_navigation import NavigationGrid
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle
from controller import bounded_position

class RearCollarNavigation(RearCollarLift):
    def reset(self):
        super().reset()
        self.nav=None
        self.path=[]
        self.nav_log=[]
        self.nav_ticks=0
        self.last_plan=-100
        self.last_progress=None
        self.last_progress_tick=0

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        self.nav=NavigationGrid(self.center,half=3.)
        self.nav.robot_geometry=self.mask
        self.nav.fabric_mask_fn=self.grid.fabric_mask_fn
        self.nav.include_fabric_obstacles=True
        self.change("nav_retract")

    def refresh(self,obs):
        # Keep cloth in rigid sweep evidence only during travel/turning.
        self.grid.include_fabric_obstacles=self.phase in ("nav_raise","nav_route","face_human","wrist_neutral")
        super().refresh(obs)
        if self.grid.include_fabric_obstacles:
            # Parent dressing refresh removes reobserved fabric from memory.
            # Reinsert current supported points for the travel sweep.
            self.memory.update(self.grid.obstacle_points,self.grid.obstacle_sources,
                np.asarray(obs["base_pose_world"]),self.total,np.asarray(obs["rgb"]))
            self.points,self.sources,self.source_steps,self.persistent,self.memory_rows=self.memory.arrays()

    def map_nav(self,obs):
        # Preserve observed stationary obstacles for this short repositioning.
        old=self.nav.hits.copy()
        self.nav.observe(obs,self.matrix,self.hfov,self.mask.prepare(obs,runtime=True))
        self.nav.hits |= old
        p=np.asarray(obs["base_pose_world"],float)
        self.nav.inflate(.26,p[self.holder,:2],.52)

    def plan(self,obs):
        self.map_nav(obs)
        p=np.asarray(obs["base_pose_world"],float)
        start=p[self.helper,:2]
        # Candidate staging poses over a region, not one fixed retreat point.
        candidates={}
        for y in np.arange(-1.05,-.49,.05):
            for x in np.arange(-.30,.301,.05):
                xy=self.origin[:2]+x*self.R[0,:2]+y*self.R[1,:2]
                c=self.nav.cell(xy)
                if not self.nav.inside(c) or self.nav.blocked[c]: continue
                # Prefer centered poses at a useful extension distance.
                candidates[c]=2.5*abs(x)+2.*abs(y+.75)
        paths=self.nav.search(start,candidates)
        self.last_plan=self.nav_ticks
        if not paths:
            self.path=[]
            self.nav_log.append(dict(step=self.total,event="no_route",start=start.tolist(),candidates=len(candidates)))
            return
        c=min(paths,key=lambda k:paths[k][0]+candidates[k])
        cost,path=paths[c]
        # Smooth only short checked segments using the existing nav predicate.
        short=[]; k=0
        while k<len(path)-1:
            j=min(k+5,len(path)-1)
            while j>k+1 and not self.nav.clear(self.nav.cell(path[k]),self.nav.cell(path[j]),escape=(k==0)):
                j-=1
            short.append(np.asarray(path[j])); k=j
        self.stage_goal=np.asarray(self.nav.world(c))
        self.path=short
        self.last_progress=None
        self.last_progress_tick=self.nav_ticks
        self.nav_log.append(dict(step=self.total,event="route",goal=self.stage_goal.tolist(),cost=float(cost),
            reachable=len(paths),path=[v.tolist() for v in short]))

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        if self.phase not in ("nav_retract","nav_raise","nav_route"):
            if self.phase=="locate" and self.grid.include_fabric_obstacles:
                self.grid.include_fabric_obstacles=False
                self.memory.rows.clear()
                self.refresh(obs)
            return super().__call__(obs)
        self.total+=1; self.n+=1; self.nav_ticks+=1
        i=self.helper
        if not bool(np.asarray(obs["gripper_close_command"]).reshape(2)[self.holder]):
            self.fail("Retained gripper opened"); return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        p=np.asarray(obs["base_pose_world"],float); q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float); pose=p[i]
        ext=float(q[i,4:8].sum())
        if self.phase=="nav_retract":
            a[i,4]=bounded_position(.03-ext,ctl[i,1]-ext,1.21,.16,4.)
            if ext<=.045 or self.n>=100:
                self.result["disengage_extension_m"]=ext
                self.change("nav_raise"); return np.zeros_like(a)
        elif self.phase=="nav_raise":
            # Reuse raised-travel concept: measure lowest protruding link via FK.
            transforms=self.physical.transforms(q[i]); low=[]
            for link,name,lo,hi in self.physical.boxes:
                corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
                v=corners@transforms[link][:3,:3].T+transforms[link][:3,3]
                if np.max(np.linalg.norm(v[:,:2],axis=1))>.26:
                    low.append(float((v@rotation_wxyz(pose[3:]).T+pose[:3])[:,2].min()))
            zmin=min(low) if low else .72
            a[i,3]=bounded_position(max(0.,.72-zmin),ctl[i,0]-q[i,3],1.54,.10,4.)
            if zmin>=.71 or self.n>=80:
                self.result["travel_lowest_protrusion_m"]=zmin
                self.change("nav_route"); return np.zeros_like(a)
        else:
            if self.n%5==1: self.map_nav(obs)
            while self.path and np.linalg.norm(self.path[0]-pose[:2])<.035:
                self.path.pop(0); self.last_progress=None
                self.last_progress_tick=self.nav_ticks
            if self.nav_log and self.nav_log[-1]["event"]=="route" and np.linalg.norm(self.stage_goal-pose[:2])<.045:
                self.change("face_human"); return a
            blocked=bool(self.path and not self.nav.clear(self.nav.cell(pose[:2]),self.nav.cell(self.path[0]),escape=True))
            if self.path:
                dist=float(np.linalg.norm(self.path[0]-pose[:2]))
                if self.last_progress is None or dist<self.last_progress-.015:
                    self.last_progress=dist; self.last_progress_tick=self.nav_ticks
            stalled=bool(self.path and self.nav_ticks-self.last_progress_tick>=40)
            if (not self.path or blocked or stalled) and self.nav_ticks-self.last_plan>=10:
                self.plan(obs)
            if self.n>=500:
                self.result["completion"]="Navigation budget exhausted; front approach not established"
                self.change("complete"); return a
            if not self.path:
                # Turn to reveal unseen obstacles when no route is available.
                a[i,2]=.12
                return self.checked(obs,a)
            if not self.nav.clear(self.nav.cell(pose[:2]),self.nav.cell(self.path[0]),escape=True):
                return a
            delta=self.path[0]-pose[:2]
            v=rotation_wxyz(pose[3:]).T@np.r_[delta,0.]
            a[i,:2]=np.clip(2.5*v[:2],-.25,.25)
        return self.checked(obs,a)

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out["navigation_history"]=self.nav_log
        out["remaining_waypoints"]=[v.tolist() for v in self.path]
        return out

def make_controller(params):
    return RearCollarNavigation(params)
