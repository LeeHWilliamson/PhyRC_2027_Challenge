"""Navigation-only suspended seam approach, public observations only.
Stops with open helper gripper; never releases the holder.
"""
import numpy as np
from suspended_grasp import SuspendedGrasp
from occupancy_nav import Grid
from geometry import rotation_wxyz,yaw_from_pose,wrap_angle,world_to_base
from perception import blue_mask,gold_mask
from controller import Stable,bounded_position

class SeamNavigation(SuspendedGrasp):
    def __init__(self,params):
        self.clearance=float(params.get("navigation_clearance_m",.26))
        self.hfov=float(params.get("horizontal_fov_deg",70))
        self.scan_steps=int(params.get("scan_steps",300))
        self.max_replans=5
        super().__init__(params)

    def reset(self):
        super().reset()
        self.total=0
        self.replans=0
        self.path=[]
        self.index=0
        self.candidates=[]
        self.best_distance=None
        self.last_progress=0
        self.scan_angle=0.
        self.last_yaw=None
        self.selected=None
        self.min_clearance=None
        self.observed_candidates=[]
        self.replan_history=[]
        self.plan_history=[]
        self.arrival_mode=None
        self.arrival_base=None
        self.arrival_blocked=False
        self.arrival_checks=None

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        self.grid=Grid(np.mean(obs["base_pose_world"][:,:2],axis=0))
        self.change("scan")
        self.last_yaw=yaw_from_pose(self.start)
        self.holder_base=obs["base_pose_world"][self.holder,:2].copy()
        self.holder_yaw=yaw_from_pose(obs["base_pose_world"][self.holder])
        self.max_holder_drift=0.
        self.max_holder_gripper_drift=0.
        self.travel_height=float(np.mean(obs['fingertip_position_base'][self.robot],axis=0)[2])

    def guard_measurements(self,obs):
        i=self.robot; h=self.holder
        pose=obs["base_pose_world"][i]
        hp=obs["base_pose_world"][h]
        return dict(holder_closed=self.closed(obs,h),helper_closed=self.closed(obs,i),
                    holder_gripper_drift_m=float(np.linalg.norm(self.mid(obs,h)-self.holder_mid)),
                    holder_base_drift_m=float(np.linalg.norm(hp[:2]-self.holder_base)),
                    holder_yaw_error_deg=float(np.degrees(wrap_angle(self.holder_yaw-yaw_from_pose(hp)))),
                    helper_elevation_change_m=float(abs(pose[2]-self.start[2])),
                    helper_tilt_deg=float(np.degrees(np.arccos(np.clip(rotation_wxyz(pose[3:])[2,2],-1.,1.)))),
                    base_separation_m=float(np.linalg.norm(pose[:2]-hp[:2])))

    def hold_position(self,obs,a):
        h=self.holder; pose=obs["base_pose_world"][h]
        e=world_to_base(np.r_[self.holder_base,pose[2]],pose)[:2]
        # Small proportional correction, no arm motion or change of grasp.
        a[h,:2]=np.clip(2.0*e,-.025,.025)
        a[h,2]=np.clip(1.2*wrap_angle(self.holder_yaw-yaw_from_pose(pose)),-.015,.015)

    def generate(self,obs):
        p=self.points(obs,blue_mask); g=self.points(obs,gold_mask)
        anchor=self.mid(obs,self.holder)
        def crop(q):
            return q[(np.linalg.norm(q[:,:2]-anchor[:2],axis=1)<.65)&(q[:,2]>anchor[2]-.70)&(q[:,2]<anchor[2]+.10)]
        p=crop(p); g=crop(g)
        if len(p)<80 or len(g)<12: return []
        center=np.median(g[:,:2],axis=0)
        _,_,vt=np.linalg.svd(g[:,:2]-center,full_matrices=False)
        candidates=[]
        for side in (-1,1):
            axis=side*vt[0]
            q=(g[:,:2]-center)@axis
            end=np.median(g[q>=np.quantile(q,.85)],axis=0)
            band=p[(abs(p[:,2]-end[2]-self.height)<.04)&(np.linalg.norm(p[:,:2]-end[:2],axis=1)<.15)]
            if len(band)<8: continue
            proj=(band[:,:2]-center)@axis
            target=np.median(band[proj>=np.quantile(proj,.8)],axis=0)
            if np.linalg.norm(target-anchor)<.09: continue
            for angle in (0,-20,20,-40,40,-60,60):
                rad=np.deg2rad(angle); c,s=np.cos(rad),np.sin(rad)
                out=np.array([[c,-s],[s,c]])@axis
                goal=target[:2]+.79*out
                stage=goal+.30*out
                candidates.append(dict(side=side,angle_deg=angle,target_world_m=target.tolist(),
                     approach_out=out.tolist(),goal_world_xy=goal.tolist(),stage_world_xy=stage.tolist(),
                     yaw=float(np.arctan2(-out[1],-out[0]))))
        return candidates

    def update_map(self,obs):
        self.grid.observe(obs,self.matrix,self.hfov)
        self.grid.inflate(self.clearance,obs["base_pose_world"][self.holder,:2],max(.48,2*self.clearance))

    def plan(self,obs):
        self.update_map(obs)
        fresh=self.generate(obs)
        self.candidates=fresh or [dict(c) for c in self.observed_candidates]
        start=obs["base_pose_world"][self.robot,:2]
        goals=[]
        for c in self.candidates:
            a=self.grid.cell(c["stage_world_xy"]); b=self.grid.cell(c["goal_world_xy"])
            c["status"]="blocked final approach"
            if self.grid.clear(a,b):
                goals.append(a); c["status"]="unreachable"
        paths=self.grid.search(start,goals)
        best=None
        for c in self.candidates:
            key=self.grid.cell(c["stage_world_xy"])
            if c["status"]!="unreachable" or key not in paths: continue
            cost,path=paths[key]
            c["status"]="reachable"; c["weighted_path_cost_m"]=float(cost)
            score=cost+.003*abs(c["angle_deg"])
            if best is None or score<best[0]: best=(score,c,path)
        if best is None: return False
        _,self.selected,path=best
        self.target=np.array(self.selected["target_world_m"])
        self.out=np.array(self.selected["approach_out"])
        self.goal=np.array(self.selected["goal_world_xy"])
        self.stage_goal=np.array(self.selected["stage_world_xy"])
        self.yaw=self.selected["yaw"]
        # Use short, collision-checked waypoint segments; do not skip corners.
        self.path=[]; k=0
        while k<len(path)-1:
            j=min(k+5,len(path)-1)
            while j>k+1 and not self.grid.clear(self.grid.cell(path[k]),self.grid.cell(path[j])): j-=1
            self.path.append(path[j]); k=j
        self.path.append(self.stage_goal)
        self.index=0
        self.best_distance=None; self.last_progress=self.total
        self.plan_history.append(dict(step=self.total,candidate=dict(self.selected),path_world_xy=[p.tolist() for p in self.path]))
        self.change("navigate")
        return True

    def reachability(self,obs):
        i=self.robot
        pose=obs["base_pose_world"][i]
        local=np.mean(obs["fingertip_position_base"][i],axis=0)
        error=world_to_base(self.target,pose)-local
        # Same longitudinal pregrasp and penetration used by SuspendedGrasp.
        # Reserve margin below the observed ~0.489 m usable extension.
        ext=float(obs["controller_target"][i,1])
        pre=ext+float(error[0])-.09
        end=ext+float(error[0])+self.penetration
        # Check live blue fabric in the prepositioned grasp corridor, shifted
        # forward to the hypothetical 90 mm standoff, without moving the arm.
        forward=rotation_wxyz(pose[3:])[:,0]
        hypothetical=self.mid(obs,i)+forward*(float(error[0])-.09)
        delta=self.points(obs,blue_mask)-hypothetical
        along=delta@forward
        cross=np.linalg.norm(delta-along[:,None]*forward,axis=1)
        corridor=int(np.count_nonzero((along>.04)&(along<.15)&(cross<.035)))
        return dict(target_error_base_m=error.tolist(),
                    projected_pregrasp_extension_m=pre,
                    projected_pinch_extension_m=end,
                    corridor_points=corridor,
                    reachable=bool(.04<=error[0] and abs(error[1])<.025
                        and abs(error[2])<.025 and .005<=pre<=end<=.46
                        and corridor>=8))

    def arrival_geometry(self,obs):
        pose=obs["base_pose_world"][self.robot]
        return (abs(wrap_angle(self.yaw-yaw_from_pose(pose)))<.05
                and self.closed(obs,self.holder) and not self.closed(obs,self.robot)
                and np.linalg.norm(self.mid(obs,self.holder)-self.holder_mid)<.05
                and abs(self.mid(obs,self.robot)[2]-self.target[2])<.025)

    def valid_arrival(self,obs):
        pose=obs["base_pose_world"][self.robot]
        position_ok=(np.linalg.norm(pose[:2]-self.goal)<.04 if self.arrival_mode!="reachable_stop"
                     else np.linalg.norm(pose[:2]-self.arrival_base)<.015 and self.reachability(obs)["reachable"])
        return (position_ok and self.arrival_geometry(obs)
                and np.linalg.norm(obs["base_twist_world"][self.robot,:3])<.025)

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success" and not self.valid_arrival(obs):
            self.fail("Arrival geometry lost during settle")
        return self.phase if self.phase in ("success","failure") else "running"

    def replan(self,obs,reason,destination):
        pose=obs["base_pose_world"][self.robot]
        cell=self.grid.cell(pose[:2])
        dest=self.grid.cell(destination)
        inside=self.grid.inside(cell)
        self.replan_history.append(dict(step=self.total,phase=self.phase,reason=reason,
             base_world_xy=pose[:2].tolist(),destination_world_xy=np.asarray(destination).tolist(),
             start_blocked=bool(self.grid.blocked[cell]) if inside else None,
             start_raw_hit=bool(self.grid.hits[cell]) if inside else None,
             start_holder_exclusion=bool(self.grid.holder_exclusion[cell]) if inside else None,
             blocked_segment_cells=[[int(v) for v in c] for c in self.grid.line(cell,dest) if self.grid.inside(c) and self.grid.blocked[c]],
             candidate=dict(self.selected) if self.selected is not None else None))
        self.replans+=1
        if self.replans>self.max_replans:
            self.fail("Replanning budget exhausted: "+reason)
        elif abs(float(np.mean(obs["fingertip_position_base"][self.robot],axis=0)[2])-self.travel_height)>.025:
            self.reference(obs)
            self.change("lower_for_replan")
        else: self.change("plan")

    def save_debug_map(self,obs,path):
        # Called only by the local debug harness. PPM requires no extra dependencies.
        if not hasattr(self,"grid"): return
        g=self.grid
        im=np.full((g.n,g.n,3),[52,57,65],dtype=np.uint8)
        im[g.seen]=[215,220,225]
        im[g.blocked]=[239,174,125]
        im[g.holder_exclusion]=[185,135,210]
        im[g.hits]=[80,38,35]
        def mark(p,color,r=1):
            x,y=g.cell(p)
            if g.inside((x,y)):
                im[max(0,x-r):min(g.n,x+r+1),max(0,y-r):min(g.n,y+r+1)]=color
        for a,b in zip(self.path[:-1],self.path[1:]):
            for c in g.line(g.cell(a),g.cell(b)):
                if g.inside(c): im[c]=[30,155,230]
        if self.path and self.index<len(self.path):
            mark(self.path[self.index],[255,230,0],2)
        if self.selected is not None:
            mark(self.goal,[30,210,80],2)
            mark(self.stage_goal,[30,170,130],2)
            mark(self.target[:2],[255,70,200],2)
        for j,p in enumerate(obs["base_pose_world"]):
            mark(p[:2],[15,45,240] if j==self.robot else [120,20,180],3)
        # World +X right, +Y up.
        im=np.repeat(np.repeat(im.transpose(1,0,2)[::-1],3,axis=0),3,axis=1)
        with open(path,"wb") as f:
            f.write(f"P6\\n{im.shape[1]} {im.shape[0]}\\n255\\n".replace("\\n","\n").encode())
            f.write(im.tobytes())

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        i=self.robot; pose=obs["base_pose_world"][i]
        a[self.holder,8]=1.
        self.total+=1; self.n+=1
        sep=float(np.linalg.norm(pose[:2]-obs["base_pose_world"][self.holder,:2]))
        self.closest=min(self.closest,sep)
        g=self.guard_measurements(obs)
        self.max_holder_drift=max(self.max_holder_drift,g["holder_base_drift_m"])
        self.max_holder_gripper_drift=max(self.max_holder_gripper_drift,g["holder_gripper_drift_m"])
        failures=[]
        if not g["holder_closed"]: failures.append("holder gripper opened")
        if g["helper_closed"]: failures.append("helper gripper closed")
        if g["holder_gripper_drift_m"]>.05: failures.append("holder gripper drift > 50 mm")
        if g["holder_base_drift_m"]>.035: failures.append("holder base drift > 35 mm")
        if g["helper_elevation_change_m"]>.025: failures.append("helper elevation change > 25 mm")
        if rotation_wxyz(pose[3:])[2,2]<.995: failures.append("helper base tilt")
        if sep<.405: failures.append("base separation < 405 mm")
        if failures:
            self.result["triggered_guards"]=failures
            self.result["guard_at_failure"]=g
            self.fail("; ".join(failures)); return a
        self.hold_position(obs,a)
        if self.phase=="scan":
            yaw=yaw_from_pose(pose)
            self.scan_angle+=abs(wrap_angle(yaw-self.last_yaw)); self.last_yaw=yaw
            if self.n%10==1:
                self.update_map(obs)
                fresh=self.generate(obs)
                if fresh: self.observed_candidates=fresh
            if self.scan_angle>=2*np.pi-.15 or self.n>=self.scan_steps:
                self.change("plan")
            else: a[i,2]=.16
        elif self.phase=="plan":
            if not self.plan(obs): self.fail("No reachable visible seam candidate")
        elif self.phase=="navigate":
            if self.n%20==1:
                self.update_map(obs)
                if not self.grid.clear(self.grid.cell(pose[:2]),self.grid.cell(self.path[self.index]),escape=True):
                    self.replan(obs,"waypoint segment blocked",self.path[self.index]); return a
            goal=self.path[self.index]
            delta=goal-pose[:2]; distance=float(np.linalg.norm(delta))
            if self.best_distance is None or distance<self.best_distance-.01:
                self.best_distance=distance; self.last_progress=self.total
            if self.total-self.last_progress>100:
                self.replan(obs,"waypoint progress stalled",goal); return a
            if distance<.035:
                self.index+=1; self.best_distance=None; self.last_progress=self.total
                if self.index>=len(self.path):
                    self.change("orient"); return a
            else:
                e=world_to_base(np.r_[goal,pose[2]],pose)[:2]
                a[i,:2]=np.clip(2.5*e,-.12,.12)
        elif self.phase=="lower_for_replan":
            local=np.mean(obs["fingertip_position_base"][i],axis=0)
            ctl=obs["controller_target"][i]
            err=self.travel_height-local[2]
            pending=ctl[0]-self.ref_ctl[0]-(local[2]-self.ref_local[2])
            a[i,3]=bounded_position(err,pending,1.54,.12,4.)
            if self.stable.update(abs(err)<.018 and abs(pending)<.018): self.change("plan")
            elif self.n>400: self.fail("Travel posture recovery timeout")
        elif self.phase=="orient":
            ctl=obs["controller_target"][i]
            err=wrap_angle(self.yaw-yaw_from_pose(pose))
            a[i,2]=np.clip(1.3*err,-.12,.12)
            a[i,5:8]=np.clip(-.8*ctl[2:5],-.10,.10)
            if self.stable.update(abs(err)<.035 and np.max(abs(ctl[2:5]))<.025):
                self.reference(obs); self.change("raise")
            elif self.n>400: self.fail("Orientation timeout")
        elif self.phase=="raise":
            local=np.mean(obs["fingertip_position_base"][i],axis=0)
            ctl=obs["controller_target"][i]
            err=self.target[2]-self.mid(obs,i)[2]
            pending=ctl[0]-self.ref_ctl[0]-(local[2]-self.ref_local[2])
            a[i,3]=bounded_position(err,pending,1.54,.12,4.)
            if self.stable.update(abs(err)<.018 and abs(pending)<.018):
                self.change("final_approach")
            elif self.n>400: self.fail("Lift timeout")
        elif self.phase=="final_approach":
            # Arrival takes priority over routing. Brake first, then require
            # consecutive stable observations; never drive into blocked cells.
            distance=float(np.linalg.norm(pose[:2]-self.goal))
            if self.n%10==1 or distance<.04:
                self.update_map(obs)
                self.arrival_blocked=not self.grid.clear(self.grid.cell(pose[:2]),self.grid.cell(self.goal))
            cell=self.grid.cell(pose[:2])
            safe_stop=(self.grid.inside(cell) and not self.grid.hits[cell]
                       and not self.grid.holder_exclusion[cell])
            if safe_stop and distance<.04 and self.arrival_geometry(obs):
                self.arrival_mode="nominal"
                self.arrival_base=pose[:2].copy()
                self.change("verify_arrival")
                return a
            if self.arrival_blocked:
                self.arrival_checks=self.reachability(obs)
                if safe_stop and distance<=.12 and self.arrival_geometry(obs) and self.arrival_checks["reachable"]:
                    self.arrival_mode="reachable_stop"
                    self.arrival_base=pose[:2].copy()
                    self.change("verify_arrival")
                    return a
                self.replan(obs,"final approach segment blocked",self.goal); return a
            self.drive(obs,a,self.goal,self.yaw,.05)
            if self.n>400: self.fail("Final approach timeout")
        elif self.phase=="verify_arrival":
            # No helper base, lift, wrist, or arm movement in this phase.
            # Keep the holder actively stabilized while the helper settles.
            if self.n%10==1: self.update_map(obs)
            cell=self.grid.cell(pose[:2])
            safe_stop=(self.grid.inside(cell) and not self.grid.hits[cell]
                       and not self.grid.holder_exclusion[cell])
            self.arrival_checks=self.reachability(obs)
            if self.stable.update(safe_stop and self.valid_arrival(obs)
                                  and np.linalg.norm(obs["base_twist_world"][self.holder,:3])<.025):
                self.change("success"); a[:,:8]=0
            elif self.n>60:
                self.arrival_mode=None
                self.replan(obs,"arrival could not stabilize",self.goal); return a
        return a

    def diagnostics(self,obs):
        d=super().diagnostics(obs)
        d.update(replans=self.replans,replan_history=self.replan_history,plan_history=self.plan_history,scan_deg=float(np.degrees(self.scan_angle)),
                 selected_candidate=self.selected,candidates=self.candidates,
                 path_world_xy=[p.tolist() for p in self.path],waypoint_index=self.index)
        if hasattr(self,"grid"):
            d.update(self_filtered_samples=self.grid.self_filtered,map_hits=int(self.grid.hits.sum()),map_seen=int(self.grid.seen.sum()),
                     map_blocked=int(self.grid.blocked.sum()),
                     grid_origin_world_xy=self.grid.origin.tolist(),grid_resolution_m=self.grid.res)
        if hasattr(self,"holder_yaw"):
            d.update(guard_measurements=self.guard_measurements(obs),
                     max_holder_base_drift_m=self.max_holder_drift,
                     max_holder_gripper_drift_m=self.max_holder_gripper_drift)
        if self.selected is not None:
            pose=obs["base_pose_world"][self.robot]
            d.update(arrival_mode=self.arrival_mode,arrival_segment_blocked=self.arrival_blocked,
                     arrival_reachability=self.arrival_checks)
            d.update(goal_error_m=float(np.linalg.norm(pose[:2]-self.goal)),
                     yaw_error_deg=float(np.degrees(wrap_angle(self.yaw-yaw_from_pose(pose)))))
        return d

def make_controller(params):
    return SeamNavigation(params)
