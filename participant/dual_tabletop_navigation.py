"""Sequential two-robot tabletop navigation, using public RGB-D and poses.

Both bases approach opposite hem endpoints along the hem tangent. No grasp,
lift or release is performed. The planner evaluates both assignments and
both execution orders, including the first robot's eventual parked pose.
"""
import numpy as np
from occupancy_nav import Grid
from hem_perception import estimate_hem
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle
from controller import Stable, bounded_position
from navigation_telemetry import NavigationTelemetry
from approach_mapping import ClearingObstacleMemory
from robot_mask_model import RobotMaskModel, RobotMaskValidationError

class NavigationGrid(Grid):
    """Require supported depth returns at all heights during base navigation.

    Reuse the existing 3-D support filter and wrist self-mask, but retain
    elevated obstacles for base navigation (unlike local manipulation).
    """
    def __init__(self,center,half=7.):
        super().__init__(center,half=half,local_height_aware=True)

    def observe(self,obs,matrix,hfov,prepared=None):
        super().observe(obs,matrix,hfov,prepared)
        c=np.rint((self.obstacle_points[:,:2]-self.origin)/self.res).astype(int)
        self.hits[c[:,0],c[:,1]]=True

    def clear(self,a,b,escape=False):
        # Match Dijkstra's no-corner-cutting rule for smoothed segments.
        if not super().clear(a,b,escape): return False
        cells=self.line(a,b)
        for u,v in zip(cells[:-1],cells[1:]):
            if u[0]!=v[0] and u[1]!=v[1]:
                if self.blocked[u[0],v[1]] or self.blocked[v[0],u[1]]:
                    return False
        return True

class DualTabletopNavigation:
    def __init__(self,params):
        self.matrix=np.asarray(params["head_base_from_optical"],float)
        self.hfov=float(params.get("horizontal_fov_deg",70.))
        self.clearance=float(params.get("navigation_clearance_m",.26))
        self.standoff=float(params.get("side_standoff_m",.83))
        self.inset=float(params.get("grasp_inset_m",.045))
        self.hem_offset=float(params.get("grasp_above_hem_m",.045))
        self.persistence_enabled=bool(params.get("navigation_persistence_enabled",False))
        self.hit_ttl=int(params.get("occupancy_hit_ttl_steps",20))
        if self.hit_ttl<0: raise ValueError("Negative occupancy lifetime")
        model_path=params.get("robot_mask_model_path")
        if not model_path:
            raise ValueError("Dynamic robot masking requires robot_mask_model_path; run dev_tools/export_robot_mask_model.py")
        self.robot_geometry=RobotMaskModel.load(model_path,params.get("robot_mask_padding_m",.025))
        self.raise_enabled=bool(params.get("navigation_raise_enabled",True))
        self.travel_low=float(params.get("navigation_lowest_protrusion_m",.72))
        if not .65<=self.travel_low<=.90: raise ValueError("Invalid travel height")
        self.physical=RobotMaskModel.load(model_path,0.)
        self.reset()

    def reset(self):
        self.phase="init"; self.n=0; self.total=0; self.result={}
        self.hem=None; self.hem_score=0.; self.assignment=None
        self.order=[]; self.done=[]; self.path=[]; self.index=0
        self.replans=0; self.history=[]; self.options=[]
        self.scan_robot=0; self.scan_angle=0.; self.last_yaw=None
        self.last_collision_frames={}
        self.telemetry=NavigationTelemetry()
        self.memory=ClearingObstacleMemory()
        self.memory.ttl=self.hit_ttl
        self.persistent_cells=set()
        self.robot_geometry.reset_monitor()
        self.mask_transforms=None
        self.mask_hold_steps=0
        self.mask_hold_events=[]
        self.mask_hold_limit=40
        self.stable=Stable(12)

    def change(self,phase):
        self.phase=phase; self.n=0; self.stable=Stable(12)

    def fail(self,reason):
        self.result.update(reason=reason,failed_phase=self.phase)
        self.change("failure")

    def initialize(self,obs):
        self.initial=np.asarray(obs["base_pose_world"],float).copy()
        self.park=self.initial.copy()
        self.ctl=np.asarray(obs["controller_target"],float).copy()
        if np.any(obs["gripper_close_command"]):
            self.fail("Expected both grippers open"); return
        if np.any(self.ctl[:,1]>.025):
            self.fail("Expected retracted arms at start"); return
        self.grid=NavigationGrid(np.mean(self.initial[:,:2],axis=0),half=7.)
        self.grid.robot_geometry=self.robot_geometry
        self.hit_last_seen=np.full(self.grid.hits.shape,-1000000,dtype=np.int32)
        self.fresh_hit_count=0
        self.hit_provenance={}
        self.camera_frames={}
        self.observation_step=-1
        try:
            self.mask_transforms=self.robot_geometry.prepare(obs)
        except RobotMaskValidationError as exc:
            self.fail(str(exc)); return
        self.last_yaw=yaw_from_pose(self.initial[0])
        if self.raise_enabled:
            lows=self.travel_bounds(obs)
            if any(x is None for x in lows):
                self.fail("No protruding moving geometry"); return
            self.raise_reference=np.asarray(obs["grasp_pose_base"],float)[:,2].copy()
            self.result["travel_initial_low_m"]=lows
            self.change("raise_travel")
        else:
            self.change("scan")

    def travel_bounds(self,obs):
        # Conservative lowest world Z of moving boxes exceeding planner radius.
        lows=[]
        for i,pose in enumerate(obs["base_pose_world"]):
            t=self.physical.transforms(obs["joint_position"][i])
            r=rotation_wxyz(pose[3:])
            z=[]
            for link,name,lo,hi in self.physical.boxes:
                v=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
                v=v@t[link][:3,:3].T+t[link][:3,3]
                if np.max(np.linalg.norm(v[:,:2],axis=1))>self.clearance:
                    z.append(float((v@r.T+pose[:3])[:,2].min()))
            lows.append(min(z) if z else None)
        return lows

    def travel_raise_clear(self,obs,i,command):
        p=self.grid.obstacle_points
        if not len(p): return True
        pose=obs["base_pose_world"][i]
        local=(p-pose[:3])@rotation_wxyz(pose[3:])
        q=np.asarray(obs["joint_position"][i],float)
        now=self.physical.transforms(q)
        for fraction in (.5,1.):
            future=q.copy(); future[3]+=fraction*command*1.54*.10
            t=self.physical.transforms(future)
            for link,name,lo,hi in self.physical.boxes:
                if np.allclose(now[link],t[link],atol=1e-7): continue
                xyz=(local-t[link][:3,3])@t[link][:3,:3]
                hit=np.all((xyz>=lo-.01)&(xyz<=hi+.01),axis=1)
                if np.any(hit):
                    self.result["travel_raise_collision"]=dict(
                        robot=i,component=name,step=self.total,observation_step=self.observation_step,
                        fraction=fraction,points_world_m=p[hit][:20].tolist(),
                        points_base_m=local[hit][:20].tolist(),sources=self.grid.obstacle_sources[hit][:20].tolist())
                    return False
        return True

    def observe_grid(self,obs,reset=False):
        # Grid.observe accumulates hits by default. Capture only this frame,
        # then reconstruct a bounded-lifetime map; coverage remains cumulative.
        if reset:
            self.hit_last_seen.fill(-1000000)
            self.hit_provenance.clear()
            self.camera_frames.clear()
        self.grid.hits.fill(False)
        self.grid.observe(obs,self.matrix,self.hfov,self.mask_transforms)
        self.fresh_hit_count=int(self.grid.hits.sum())
        self.hit_last_seen[self.grid.hits]=self.total
        self.grid.hits[:]=(self.total-self.hit_last_seen)<=self.hit_ttl
        # Preserve confirmed scan evidence across allocation reset, but do not
        # resurrect unconfirmed pre-reset rows. Fresh points stay separate for
        # telemetry and lift sweep checks.
        self.persistent_cells=set()
        if self.persistence_enabled:
            if reset:
                self.memory.rows={k:r for k,r in self.memory.rows.items() if r["persistent"]}
            self.memory.update(self.grid.obstacle_points,self.grid.obstacle_sources,
                np.asarray(obs["base_pose_world"]),self.total,np.asarray(obs["rgb"]))
            self.memory.contradict(obs,self.matrix,self.hfov,self.total,self.grid.obstacle_points)
            for row in self.memory.rows.values():
                if not row["persistent"]: continue
                cell=self.grid.cell(row["point"][:2])
                if self.grid.inside(cell):
                    self.persistent_cells.add(cell)
                    self.grid.hits[cell]=True
        self.observation_step=self.total
        # Keep the latest supporting pixels for each cell and camera
        # independently, until that observation's own TTL expires.
        g=self.grid
        cells=np.rint((g.obstacle_points[:,:2]-g.origin)/g.res).astype(int)
        current={}
        poses=np.asarray(obs["base_pose_world"],float)
        for point,cell,source in zip(g.obstacle_points,cells,g.obstacle_sources):
            camera,u,v=map(int,source)
            key=(int(cell[0]),int(cell[1]),camera)
            current.setdefault(key,[]).append((point.tolist(),u,v))
        for key,rows in current.items():
            self.hit_provenance[key]=(self.total,rows)
        self.hit_provenance={k:v for k,v in self.hit_provenance.items()
                             if self.total-v[0]<=self.hit_ttl and g.hits[k[:2]]}
        self.camera_frames[self.total]=(np.asarray(obs["rgb"])[3:5].copy(),poses.copy())
        self.camera_frames={k:v for k,v in self.camera_frames.items()
                            if self.total-k<=self.hit_ttl}

    def observe(self,obs,reset=False):
        self.observe_grid(obs,reset=reset)
        for i in (0,1):
            try:
                h=estimate_hem(obs,i,self.matrix,self.hfov)
            except (ValueError,np.linalg.LinAlgError):
                continue
            if not h["confident"]: continue
            # Prefer long, well-observed hem rather than partial detections.
            score=h["length_m"]*h["blue_inside_fraction"]
            if score>self.hem_score:
                self.hem=h; self.hem_score=score

    def generate(self,obs):
        h=self.hem
        c=np.asarray(h["center_world_m"],float)
        t=np.asarray(h["tangent_world_xy"],float)
        t/=np.linalg.norm(t)
        # Stable side numbering, independent of PCA sign.
        if t[0]<0 or (abs(t[0])<1e-6 and t[1]<0): t=-t
        inward=np.asarray(h["inward_normal_world_xy"],float)
        inward/=np.linalg.norm(inward)
        self.targets=[]; self.goals={}
        for side in (-1,1):
            out=side*t
            target=c.copy()
            target[:2]+=out*(h["length_m"]/2-self.inset)+inward*self.hem_offset
            target[2]=h["surface_m"]
            self.targets.append(target.tolist())
            yaw=float(np.arctan2(-out[1],-out[0]))
            left=np.array([np.sin(yaw)*-1,np.cos(yaw)])
            for i in (0,1):
                # Gripper is laterally offset from base center; account for
                # measured fingertip midpoint rather than centering the base.
                y=float(np.mean(obs["fingertip_position_base"][i],axis=0)[1])
                goal=target[:2]+self.standoff*out-y*left
                stage=goal+.25*out
                self.goals[i,side]=dict(side=side,robot=i,target_world_m=target.tolist(),
                    goal_world_xy=goal.tolist(),stage_world_xy=stage.tolist(),yaw=yaw)

    def route(self,start,candidate,other):
        g=self.grid
        g.inflate(self.clearance,other,max(.48,2*self.clearance))
        goal=np.asarray(candidate["goal_world_xy"])
        stage=np.asarray(candidate["stage_world_xy"])
        a,b=g.cell(stage),g.cell(goal)
        if not g.clear(a,b): return None
        paths=g.search(start,[a])
        if a not in paths: return None
        cost,path=paths[a]
        # Keep short segments and check diagonals before simplifying.
        short=[]; k=0
        while k<len(path)-1:
            j=min(k+5,len(path)-1)
            while j>k+1 and not g.clear(g.cell(path[k]),g.cell(path[j]),escape=(k==0)):
                j-=1
            short.append(np.asarray(path[j])); k=j
        if not short or np.linalg.norm(short[-1]-stage)>.001: short.append(stage)
        # Every installed segment must pass the same predicate as execution.
        prev=np.asarray(start)
        for waypoint in short:
            if not g.clear(g.cell(prev),g.cell(waypoint),escape=True):
                return None
            prev=waypoint
        return float(cost+np.linalg.norm(stage-goal)),short

    def allocate(self,obs):
        self.generate(obs)
        poses=obs["base_pose_world"][:,:2]
        self.options=[]; best=None
        for side0 in (-1,1):
            assignment=[self.goals[0,side0],self.goals[1,-side0]]
            for first in (0,1):
                second=1-first
                r0=self.route(poses[first],assignment[first],poses[second])
                r1=self.route(poses[second],assignment[second],assignment[first]["goal_world_xy"])
                entry=dict(sides=[side0,-side0],order=[first,second],
                           first_cost_m=r0[0] if r0 else None,
                           second_cost_m=r1[0] if r1 else None)
                self.options.append(entry)
                if r0 is None or r1 is None: continue
                score=r0[0]+r1[0]
                entry["combined_cost_m"]=score
                # Prefer shorter first leg only when total costs tie.
                key=(score,r0[0])
                if best is None or key<best[0]:
                    best=(key,assignment,[first,second],r0)
        if best is None: return False
        _,self.assignment,self.order,r0=best
        self.robot=self.order[0]
        self.install(r0)
        return True

    def install(self,route):
        self.path=route[1]; self.index=0
        self.best_distance=float("inf"); self.last_progress=self.total
        self.history.append(dict(step=self.total,robot=self.robot,
            path_world_xy=[p.tolist() for p in self.path]))
        self.change("navigate")

    def refresh(self,obs):
        self.observe_grid(obs)
        self.grid.inflate(self.clearance,obs["base_pose_world"][1-self.robot,:2],
                          max(.48,2*self.clearance))

    def plan_current(self,obs):
        self.refresh(obs)
        r=self.route(obs["base_pose_world"][self.robot,:2],self.assignment[self.robot],
                     obs["base_pose_world"][1-self.robot,:2])
        if r is None: return False
        self.install(r); return True

    def replan(self,obs,reason):
        self.replans+=1
        g=self.grid
        start=obs["base_pose_world"][self.robot,:2]
        dest=(self.path[self.index] if self.phase=="navigate" and self.index<len(self.path)
              else self.assignment[self.robot]["goal_world_xy"])
        a,b=g.cell(start),g.cell(dest)
        cells=set(g.line(a,b))
        # Include diagonal corner cells, which the segment predicate also checks.
        line=g.line(a,b)
        for u,v in zip(line[:-1],line[1:]):
            cells.update(((u[0],v[1]),(v[0],u[1])))
        blocked=[c for c in sorted(cells) if g.inside(c) and g.blocked[c]]
        raw=np.argwhere(g.hits)
        contributing=set()
        for c in blocked:
            contributing.update(map(tuple,raw[np.linalg.norm(raw-np.asarray(c),axis=1)*g.res<=self.clearance]))
        points=g.obstacle_points
        pc=np.rint((points[:,:2]-g.origin)/g.res).astype(int)
        sources=[p.tolist() for p,q in zip(points,pc) if tuple(q) in contributing]
        # Attribution is recorded before replanning changes the occupancy map.
        attributed=[]
        camera_counts={}
        for key,(step,rows) in sorted(self.hit_provenance.items()):
            if key[:2] not in contributing: continue
            camera=key[2]; observer=camera-3
            camera_counts[str(camera)]=camera_counts.get(str(camera),0)+len(rows)
            frame,poses=self.camera_frames[step]
            for point,u,v in rows:
                world=np.asarray(point)
                local=[((world-pose[:3])@rotation_wxyz(pose[3:])).tolist() for pose in poses]
                attributed.append(dict(camera_index=camera,observing_robot=observer,
                    observation_step=step,age_steps=self.total-step,pixel_uv=[u,v],
                    rgb=frame[observer,v,u,:3].tolist(),world_xyz_m=point,
                    point_in_robot_base_frames_m=local))
        persistent_attributed=[]
        if self.persistence_enabled:
            for row in self.memory.rows.values():
                if not row["persistent"] or g.cell(row["point"][:2]) not in contributing: continue
                k,u,v=map(int,row["source"])
                persistent_attributed.append(dict(camera_index=k,observing_robot=k-3,
                    observation_step=int(row["last"]),age_steps=int(self.total-row["last"]),
                    pixel_uv=[u,v],rgb=row["rgb"],world_xyz_m=row["point"].tolist(),
                    persistent=True))
        self.last_collision_frames={}
        for row in attributed:
            step=row["observation_step"]; i=row["observing_robot"]
            key=(step,i)
            if key not in self.last_collision_frames:
                self.last_collision_frames[key]=self.camera_frames[step][0][i].copy()
            im=self.last_collision_frames[key]
            u,v=row["pixel_uv"]
            im[max(0,v-2):v+3,max(0,u-2):u+3,:3]=[255,0,255]
        self.history.append(dict(step=self.total,robot=self.robot,reason=reason,
              base_world_xy=start.tolist(),destination_world_xy=np.asarray(dest).tolist(),
              blocked_cells=[list(map(int,c)) for c in blocked],
              raw_contributors=[dict(world_xy=g.world(c).tolist(),
                    age_steps=int(self.total-self.hit_last_seen[c])) for c in sorted(contributing)],
              persistent_obstacle_source_count=len(persistent_attributed),
              persistent_obstacle_source_samples=persistent_attributed[:300],
              obstacle_source_counts_by_camera=camera_counts,
              obstacle_source_count=len(attributed),
              obstacle_source_samples=attributed[:300],
              current_supported_points_world_m=sources[:300],
              current_supported_point_count=len(sources),
              start_raw=bool(g.hits[a]) if g.inside(a) else None,
              start_inflated=bool(g.blocked[a]) if g.inside(a) else None,
              start_partner=bool(g.holder_exclusion[a]) if g.inside(a) else None))
        if self.replans>5 or not self.plan_current(obs):
            self.fail("Cannot replan: "+reason)

    def hold(self,obs,a,i):
        pose=obs["base_pose_world"][i]
        r=rotation_wxyz(pose[3:])
        e=r.T@np.r_[self.park[i,:2]-pose[:2],0.]
        a[i,:2]=np.clip(2.*e[:2],-.025,.025)
        a[i,2]=np.clip(1.2*wrap_angle(yaw_from_pose(self.park[i])-yaw_from_pose(pose)),-.015,.015)

    def drive(self,obs,a,i,goal,limit):
        pose=obs["base_pose_world"][i]
        e=rotation_wxyz(pose[3:]).T@np.r_[np.asarray(goal)-pose[:2],0.]
        a[i,:2]=np.clip(2.5*e[:2],-limit,limit)

    def errors(self,obs,i):
        p=obs["base_pose_world"][i]; goal=self.assignment[i]
        return (float(np.linalg.norm(p[:2]-goal["goal_world_xy"])),
                float(abs(wrap_angle(goal["yaw"]-yaw_from_pose(p)))),
                float(np.linalg.norm(obs["base_twist_world"][i,:3])))

    def arrived(self,obs,i):
        d,y,s=self.errors(obs,i)
        return d<.035 and y<.045 and s<.02

    def guard(self,obs):
        p=obs["base_pose_world"]
        if np.any(obs["gripper_close_command"]): self.fail("Unexpected closed gripper")
        elif np.linalg.norm(p[0,:2]-p[1,:2])<.43: self.fail("Robot separation guard")
        elif np.max(abs(p[:,2]-self.initial[:,2]))>.025: self.fail("Base elevation guard")
        elif any(rotation_wxyz(q[3:])[2,2]<.995 for q in p): self.fail("Base tilt guard")
        elif np.max(abs(obs["controller_target"][:,1:5]-self.ctl[:,1:5]))>.025 or (
                self.phase!="raise_travel" and np.max(abs(obs["controller_target"][:,0]-self.ctl[:,0]))>.025):
            self.fail("Unexpected manipulation target change")
        return self.phase!="failure"

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success" and self.raise_enabled and any(
                x is None or x<self.travel_low-.025 for x in self.travel_bounds(obs)):
            self.fail("Travel clearance lost during settling")
        if self.phase=="success" and not all(self.arrived(obs,i) for i in (0,1)):
            self.fail("Arrival lost during settling")
        return self.phase if self.phase in ("success","failure") else "running"

    def __call__(self,obs):
        # Capture the target before the controller can advance its waypoint.
        phase=self.phase
        robot=getattr(self,"robot",None)
        goal=None
        if phase=="navigate" and self.index<len(self.path):
            goal=self.path[self.index]
        elif phase=="approach" and self.assignment is not None:
            goal=self.assignment[robot]["goal_world_xy"]
        try:
            a=self._control(obs)
        except RobotMaskValidationError as exc:
            self.fail(str(exc))
            a=np.zeros((2,9),np.float32)
        self.telemetry.sample(self.total,phase,robot,goal,obs,a,
                              getattr(self,"grid",None),getattr(self,"observation_step",-1))
        return a

    def _control(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running" or not self.guard(obs): return a
        self.total+=1
        self.mask_transforms=self.robot_geometry.prepare(obs,runtime=True)
        if self.robot_geometry.runtime_hold:
            if self.mask_hold_steps==0:
                self.mask_hold_events.append(dict(step=self.total,event="hold_started",
                    phase=self.phase,validation=self.robot_geometry.last_validation))
            self.mask_hold_steps+=1
            if self.mask_hold_steps>=self.mask_hold_limit:
                self.fail("Persistent grasp FK disagreement during navigation hold")
            # No map update, movement, or phase progression with invalid geometry.
            return a
        if self.mask_hold_steps:
            self.mask_hold_events.append(dict(step=self.total,event="hold_recovered",
                duration_steps=self.mask_hold_steps,phase=self.phase))
            self.mask_hold_steps=0
            self.stable=Stable(12)
            # Refresh before driving again, including after a short pause.
            if self.phase in ("navigate","orient","approach","verify","verify_both"):
                self.refresh(obs)
            elif self.phase=="scan":
                self.observe(obs)
        self.n+=1
        p=obs["base_pose_world"]
        if self.raise_enabled and self.phase!="raise_travel" and self.n%10==1:
            lows=self.travel_bounds(obs)
            self.result["travel_low_m"]=lows
            if any(x is None or x<self.travel_low-.025 for x in lows):
                self.fail("Raised travel clearance lost"); return a
        if self.phase=="raise_travel":
            if np.max(np.linalg.norm(p[:,:2]-self.initial[:,:2],axis=1))>.02:
                self.fail("Base drift during travel lift"); return a
            lows=self.travel_bounds(obs)
            if any(x is None for x in lows):
                self.fail("Missing travel geometry"); return a
            ctl=np.asarray(obs["controller_target"],float)[:,0]
            moved=np.asarray(obs["grasp_pose_base"],float)[:,2]-self.raise_reference
            pending=ctl-self.ctl[:,0]-moved
            self.result["travel_low_m"]=lows
            if self.n%5==1: self.observe_grid(obs)
            for i in (0,1):
                self.hold(obs,a,i)
                a[i,3]=max(0.,bounded_position(self.travel_low-lows[i],pending[i],1.54,.10,4.))
                if a[i,3]>0 and not self.travel_raise_clear(obs,i,a[i,3]):
                    self.fail("Observed obstacle in travel lift sweep"); return np.zeros_like(a)
            if self.stable.update(min(lows)>=self.travel_low-.012 and np.max(abs(pending))<.012):
                self.ctl=np.asarray(obs["controller_target"],float).copy()
                self.park=p.copy()
                self.last_yaw=yaw_from_pose(p[0])
                self.result["travel_raise_steps"]=self.n
                self.result["travel_achieved_lift_target"]=self.ctl[:,0].tolist()
                self.change("scan"); a[:]=0
            elif self.n>350:
                self.fail("Travel lift did not converge"); a[:]=0
        elif self.phase=="scan":
            i=self.scan_robot; self.hold(obs,a,1-i)
            yaw=yaw_from_pose(p[i])
            self.scan_angle+=abs(wrap_angle(yaw-self.last_yaw)); self.last_yaw=yaw
            if self.n%10==1: self.observe(obs)
            if self.scan_angle>=2*np.pi-.10:
                self.park[i]=p[i].copy()
                if i==0:
                    self.scan_robot=1; self.scan_angle=0.; self.last_yaw=yaw_from_pose(p[1])
                elif self.hem is None: self.fail("No confident tabletop hem after both scans")
                else: self.change("allocate")
            else: a[i,2]=.18
            if self.n>1000: self.fail("Scan timeout")
        elif self.phase=="allocate":
            # Start planning with current observations, not scan artifacts.
            self.observe(obs,reset=True)
            if not self.allocate(obs): self.fail("No feasible two-robot assignment and execution order")
        elif self.phase in ("navigate","orient","approach","verify"):
            i=self.robot; other=1-i; self.hold(obs,a,other)
            candidate=self.assignment[i]
            if self.n%10==1: self.refresh(obs)
            if self.phase=="navigate":
                goal=self.path[self.index]
                distance=float(np.linalg.norm(p[i,:2]-goal))
                if distance<self.best_distance-.01:
                    self.best_distance=distance; self.last_progress=self.total
                if distance<.015:
                    self.index+=1; self.best_distance=float("inf"); self.last_progress=self.total
                    if self.index>=len(self.path): self.change("orient")
                elif not self.grid.clear(self.grid.cell(p[i,:2]),self.grid.cell(goal),escape=True):
                    self.replan(obs,"Waypoint blocked")
                elif self.total-self.last_progress>120: self.replan(obs,"Waypoint stalled")
                else: self.drive(obs,a,i,goal,.15)
            elif self.phase=="orient":
                error=wrap_angle(candidate["yaw"]-yaw_from_pose(p[i]))
                if self.stable.update(abs(error)<.035 and np.linalg.norm(obs["base_twist_world"][i,:3])<.02):
                    self.change("approach")
                else: a[i,2]=np.clip(1.2*error,-.15,.15)
                if self.n>500: self.fail("Orientation timeout")
            elif self.phase=="approach":
                goal=np.asarray(candidate["goal_world_xy"])
                d,y,s=self.errors(obs,i)
                cell=self.grid.cell(p[i,:2])
                safe=self.grid.inside(cell) and not self.grid.hits[cell] and not self.grid.holder_exclusion[cell]
                if d<.025 and y<.04 and safe: self.change("verify")
                elif not self.grid.clear(cell,self.grid.cell(goal),escape=True):
                    self.replan(obs,"Final approach blocked")
                else:
                    self.drive(obs,a,i,goal,.06)
                    a[i,2]=np.clip(1.2*wrap_angle(candidate["yaw"]-yaw_from_pose(p[i])),-.08,.08)
                if self.n>400: self.fail("Final approach timeout")
            elif self.phase=="verify":
                if self.stable.update(self.arrived(obs,i)):
                    self.done.append(i); self.park[i]=p[i].copy()
                    if len(self.done)==2:
                        self.change("verify_both")
                    else:
                        self.robot=self.order[1]
                        if not self.plan_current(obs): self.fail("Second route blocked after first arrival")
                elif self.n>100: self.replan(obs,"Arrival unstable")
        elif self.phase=="verify_both":
            for i in (0,1): self.hold(obs,a,i)
            if self.stable.update(all(self.arrived(obs,i) for i in (0,1))):
                self.change("success"); a[:]=0
            elif self.n>120: self.fail("Both arrivals did not stabilize")
        if self.total>5000: self.fail("Navigation step budget exceeded")
        if self.phase=="failure": a[:]=0
        return a

    def diagnostics(self,obs):
        d=dict(self.result,phase=self.phase,steps=self.total,hem=self.hem,
               assignment=self.assignment,order=self.order,completed_robots=self.done,
               allocation_options=self.options,replans=self.replans,history=self.history,
               active_robot=getattr(self,"robot",None),waypoint_index=self.index)
        d["navigation_telemetry"]=self.telemetry.summary()
        d["obstacle_persistence"]=dict(enabled=self.persistence_enabled,
            retained_cells=len(self.persistent_cells),retained_voxels=sum(r["persistent"] for r in self.memory.rows.values()),
            promoted=self.memory.promoted,cleared=self.memory.cleared,expired=self.memory.expired,
            clear_events=self.memory.clear_events)
        d["robot_mask"]=dict(mode="articulated_link_boxes",asset_sha256=self.robot_geometry.source,
            model_sha256=self.robot_geometry.model_sha256,padding_m=self.robot_geometry.padding,
            moving_box_count=len(self.robot_geometry.boxes),public_pose_validation=self.robot_geometry.last_validation,
            runtime_warning_frames=self.robot_geometry.warning_frames,
            consecutive_grasp_mismatch_frames=self.robot_geometry.bad_grasp_frames,
            runtime_frames=self.robot_geometry.runtime_frames,hold_steps=self.mask_hold_steps,
            hold_events=self.mask_hold_events,hold_limit_steps=self.mask_hold_limit)
        if self.assignment is not None:
            d["errors_by_robot"]=[dict(position_m=e[0],yaw_deg=float(np.degrees(e[1])),speed_m_s=e[2])
                                  for e in (self.errors(obs,0),self.errors(obs,1))]
        if hasattr(self,"grid"):
            d.update(map_hits=int(self.grid.hits.sum()),map_seen=int(self.grid.seen.sum()),
                     fresh_hit_count=self.fresh_hit_count,occupancy_hit_ttl_steps=self.hit_ttl,
                     unsupported_depth_samples=self.grid.unsupported_samples,
                     wrist_filtered_samples=self.grid.wrist_filtered)
        return d

    def save_debug_map(self,obs,path):
        if not hasattr(self,"grid"): return
        g=self.grid
        from pathlib import Path
        path=Path(path)
        for (step,i),frame in getattr(self,"last_collision_frames",{}).items():
            h,w=frame.shape[:2]
            with path.with_name(f"{path.stem}_obstacle_step{step}_head{i}.ppm").open("wb") as f:
                f.write(f"P6\n{w} {h}\n255\n".encode())
                f.write(np.ascontiguousarray(frame[:,:,:3],dtype=np.uint8).tobytes())
        im=np.full((g.n,g.n,3),[52,57,65],np.uint8)
        im[g.seen]=[215,220,225]; im[g.blocked]=[239,174,125]; im[g.hits]=[80,38,35]
        def mark(p,color,r=2):
            x,y=g.cell(p)
            if g.inside((x,y)):
                im[max(0,x-r):min(g.n,x+r+1),max(0,y-r):min(g.n,y+r+1)]=color
        self.telemetry.save(path.with_name(f"{path.stem}_telemetry.json"))
        for i,trail in enumerate(self.telemetry.trajectory):
            color=[0,190,190] if i==0 else [245,200,40]
            for a,b in zip(trail[:-1],trail[1:]):
                for c in g.line(g.cell(a),g.cell(b)):
                    if g.inside(c): im[c]=color
        for a,b in zip(self.path[:-1],self.path[1:]):
            for c in g.line(g.cell(a),g.cell(b)):
                if g.inside(c): im[c]=[30,155,230]
        if self.assignment:
            for c in self.assignment:
                mark(c["goal_world_xy"],[30,210,80])
                mark(c["target_world_m"][:2],[255,70,200])
        for i,p in enumerate(obs["base_pose_world"]):
            mark(p[:2],[15,45,240] if i==0 else [120,20,180],0)
        im=np.repeat(np.repeat(im.transpose(1,0,2)[::-1],3,0),3,1)
        with open(path,"wb") as f:
            f.write(("P6\n%d %d\n255\n"%(im.shape[1],im.shape[0])).encode())
            f.write(im.tobytes())

def make_controller(params):
    return DualTabletopNavigation(params)
