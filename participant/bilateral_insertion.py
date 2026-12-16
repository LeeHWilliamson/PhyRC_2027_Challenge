"""Best-effort bilateral preparation and straight insertion experiment.

Public observations only. Geometric objectives are soft; collision/retention
guards are hard. Success denotes completed motion, not verified threading.
"""
import numpy as np
from controller import bounded_position
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle
from insertion_widen import InsertionWiden
from insertion_alignment import frame, measure_alignment
from dressing_collision import cloth_mask


def local_metrics(points, hands, band=.045):
    """Horizontal-view hem envelope; visible band is not a certified hole."""
    bounds=np.percentile(points[:,0],[5,95])
    sides=[]
    for h in hands:
        q=points[abs(points[:,0]-h[0])<=band]
        if len(q)<6:
            sides.append(None)
            continue
        z=np.percentile(q[:,2],[10,90])
        sides.append(dict(samples=int(len(q)),lower_m=float(z[0]),upper_m=float(z[1]),
                          center_m=float(z.mean()),height_m=float(z[1]-z[0]),
                          straddles=bool(z[0]<h[2]<z[1])))
    return dict(width_m=float(np.ptp(bounds)),center_m=float(bounds.mean()),
                bounds_m=bounds.tolist(),sides=sides)


class BilateralInsertion(InsertionWiden):
    def __init__(self,params):
        super().__init__(params)
        self.roll_limits=np.deg2rad(np.asarray(params["wrist_roll_limits_deg"],float))
        self.dense_sweep=True
        self.dressing_collision_enabled=bool(params.get("dressing_collision_enabled",True))
        self.insert_speed=float(params.get("insertion_speed_m_s",.25))
        if not .03<=self.insert_speed<=.616:
            raise ValueError("Invalid insertion speed")
        if self.roll_limits.shape!=(2,) or not np.isfinite(self.roll_limits).all() or self.roll_limits[0]>=self.roll_limits[1]:
            raise ValueError("Invalid wrist roll limits")

    def reset(self):
        super().reset()
        self.warnings=[]; self.latest=None; self.roll_samples=[]
        self.roll_jobs=[]; self.roll_index=0; self.roll_best=None
        self.roll_target=None; self.lift_target=None
        self.forward_history=[]
        self.advance_pause_ticks=0
        self.advance_pause_active=False
        self.narrow_phase_events=[]; self.narrow_phase_rejections=0
        self.cloth_filter_events=[]; self.cloth_memory_removed=0

    def refresh(self,obs):
        if not self.dressing_collision_enabled:
            return super().refresh(obs)
        # Compare against the original mask for exact current-frame provenance.
        # Use only current public RGB-D, no projected-hole deletion.
        from approach_mapping import shaded_fabric_mask
        self.grid.fabric_mask_fn=cloth_mask
        super().refresh(obs)
        # Prior colored returns may survive in memory after the cloth moves.
        # Remove only rows whose stored color is fabric-like AND whose
        # position is currently reobserved as cloth at matching depth.
        poses=np.asarray(obs["base_pose_world"],float)
        keys=list(self.memory.rows)
        if not keys: return
        points=np.asarray([self.memory.rows[k]["point"] for k in keys])
        colors=np.asarray([self.memory.rows[k]["rgb"] or [0,0,0] for k in keys],float)
        r,g,b=colors.T
        eligible=((b>=np.maximum(r,g)*1.10+3)&(b-np.minimum(r,g)>=7))|((np.minimum(r,g)>=1.15*b+5)&(np.minimum(r,g)-b>=12))
        eligible &= np.asarray([self.memory.rows[k]['last']<self.total for k in keys])
        reobserved=np.zeros(len(keys),bool)
        for i in (0,1):
            k=i+3; pose=poses[i]
            q=((points-pose[:3])@rotation_wxyz(pose[3:])-self.matrix[:3,3])@self.matrix[:3,:3]
            z=obs["depth"][k,...,0]; valid=obs["depth_valid"][k,...,0]
            mask=cloth_mask(obs["rgb"][k],z,valid)
            h,w=z.shape; f=w/(2*np.tan(np.deg2rad(self.hfov)/2))
            ids=np.flatnonzero(eligible&(q[:,2]>.08)&(q[:,2]<8.))
            u=np.rint(q[ids,0]*f/q[ids,2]+(w-1)/2).astype(int)
            v=np.rint(q[ids,1]*f/q[ids,2]+(h-1)/2).astype(int)
            inside=(u>=0)&(u<w)&(v>=0)&(v<h)
            ids,u,v=ids[inside],u[inside],v[inside]
            good=mask[v,u]&(abs(z[v,u]-q[ids,2])<=.02)
            reobserved[ids[good]]=True
        removed=[]
        for j in np.flatnonzero(reobserved):
            row=self.memory.rows[keys[j]]
            removed.append(dict(source=row["source"].tolist(),rgb=row["rgb"],
                                point_world_m=row["point"].tolist(),last_seen_step=int(row["last"])))
            del self.memory.rows[keys[j]]
        self.cloth_memory_removed+=len(removed)
        # Quantify changes in mask pixels independently from obstacle sampling.
        counts={}
        for k in (3,4):
            rgb=obs["rgb"][k]; z=obs["depth"][k,...,0]; valid=obs["depth_valid"][k,...,0]
            old=shaded_fabric_mask(rgb,z,valid); new=cloth_mask(rgb,z,valid)
            added=new&~old
            v,u=np.nonzero(added)
            counts[str(k)]=dict(added=int(added.sum()),restored=int((old&~new).sum()),
                                added_examples_uv=np.column_stack((u,v))[:20].tolist(),
                                added_examples_rgb=rgb[v[:20],u[:20],:3].tolist())
        self.result["cloth_mask_delta_pixels"]=counts
        if len(self.cloth_filter_events)<100 and removed:
            self.cloth_filter_events.append(dict(step=self.total,removed=removed[:20],count=len(removed)))
        self.points,self.sources,self.source_steps,self.persistent,self.memory_rows=self.memory.arrays()

    def warn(self,reason,**details):
        self.warnings.append(dict(step=self.total,phase=self.phase,reason=reason,**details))

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        try:
            if self.hands.get("status")!="provisional": raise ValueError("No hand reference")
            hands=np.asarray([h["center_world_m"] for h in sorted(self.hands["hands"],key=lambda h:h["side"])],float)
            self.origin,self.R=frame(hands,np.asarray(self.hands["head_proxy_world_m"],float))
            self.hl=(hands-self.origin)@self.R.T
        except (ValueError,KeyError) as exc:
            self.fail(str(exc)); return
        self.side_order=np.argsort((self.m0-self.origin)@self.R[0])
        self.width_target=float(np.ptp(self.hl[:,0])+.08)
        self.base_start=self.pose0.copy()
        self.base_goal=self.pose0[:,:2].copy()
        self.result.update(width_target_m=self.width_target,hand_frame_world=self.R.tolist(),
                           hand_centers_local_m=self.hl.tolist(),insertion_speed_m_s=self.insert_speed,
                           limitation="Motion only; visually verify hand insertion")
        self.change("lateral")

    def observe_rim(self,obs):
        try:
            report,p,h,m=measure_alignment(obs,self.cal,self.rim_model,self.hands)
            self.latest=local_metrics(p,h)
            self.latest["grasp_local_m"]=m.tolist()
            self.latest["step"]=self.total
            return self.latest
        except (ValueError,StopIteration) as exc:
            self.latest=None
            self.result["last_rim_error"]=str(exc)
            return None

    def guard(self,obs,settled=False):
        m,_,c=self.measure(obs)
        p=np.asarray(obs["base_pose_world"],float)
        gap=np.asarray(obs["fingertip_origin_distance"],float).reshape(2)
        ctl=np.asarray(obs["controller_target"],float)
        checks=[
            (not np.all(obs["gripper_close_command"]),"Grip intent lost"),
            (min(c)<8 if settled else self.loss.update(min(c)<8),"Prolonged bilateral cloth evidence loss"),
            (np.max(abs(gap-self.gap0))>.025,"Finger gap drift"),
            (np.linalg.norm(p[1,:2]-p[0,:2])<.52,"Base proximity"),
            (any(rotation_wxyz(x[3:])[2,2]<.995 for x in p),"Base tilt"),
            (max(abs(wrap_angle(yaw_from_pose(p[i])-self.yaw0[i])) for i in (0,1))>np.deg2rad(6),"Yaw drift"),
            (np.max(abs(ctl[:,[1,2,3,5]]-self.ctl0[:,[1,2,3,5]]))>.03,"Uncommanded arm/wrist/grip target drift")]
        for bad,reason in checks:
            if bad:
                if not getattr(self,"best_effort_dressing",False) or reason=="Grip intent lost": self.fail(reason); return False
                d=self.result.setdefault("guard_advisories",{})
                d[reason]=d.get(reason,0)+1
        return True

    def base_commands(self,obs,goal,cap,feed=None):
        p=np.asarray(obs["base_pose_world"],float)
        a=np.zeros((2,9),np.float32)
        for i in (0,1):
            v=3.5*(goal[i]-p[i,:2])
            if feed is not None: v+=feed
            v*=min(1.,cap/max(np.linalg.norm(v),1e-9))
            a[i,:2]=(rotation_wxyz(p[i,3:]).T@np.r_[v,0.])[:2]/.616
            a[i,2]=np.clip(1.2*wrap_angle(self.yaw0[i]-yaw_from_pose(p[i])),-.04,.04)
        return a

    def hold_here(self,obs):
        self.base_goal=np.asarray(obs["base_pose_world"],float)[:,:2].copy()

    def start_roll(self,obs):
        self.hold_here(obs)
        self.roll_target=np.asarray(obs["joint_position"],float)[:,10].copy()
        self.roll_robot_index=0
        self.start_roll_side(obs)

    def start_roll_side(self,obs):
        i=int(self.side_order[self.roll_robot_index])
        q=float(np.asarray(obs["joint_position"])[i,10])
        lo,hi=self.roll_limits+np.array([.035,-.035])
        # Baseline plus bounded coordinate search, alternating sides.
        self.roll_jobs=list(dict.fromkeys(float(np.clip(q+np.deg2rad(d),lo,hi))
                           for d in (0,15,-15,30,-30,60,-60)))
        self.roll_index=0; self.roll_best=None
        self.roll_target[i]=self.roll_jobs[0]
        self.change("roll_sample")

    def score_roll(self,metrics):
        j=self.roll_robot_index
        if metrics is None or metrics["sides"][j] is None: return None
        own=metrics["sides"][j]["height_m"]
        other=metrics["sides"][1-j]
        # Own-side vertical span dominates, but discourage collapsing partner.
        return own+.25*(other["height_m"] if other is not None else 0.)

    def start_height(self,obs):
        q=np.asarray(obs["joint_position"],float)
        self.lift_target=q[:,3].copy()
        self.change("height")

    def start_advance(self,obs):
        self.hold_here(obs)
        self.advance_start=self.base_goal.copy()
        m,_,_=self.measure(obs)
        gap=float((self.origin[:2]-m[:,:2].mean(0))@self.R[1,:2])
        self.distance=float(np.clip(gap+.08,.05,.40))
        self.progress=0.
        self.advance_joint_reference=np.asarray(obs["joint_position"],float)[:,[3,10]].copy()
        self.result.update(advance_distance_m=self.distance,advance_initial_gap_m=gap)
        self.change("advance")

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success": self.guard(obs,settled=True)
        return self.phase if self.phase in ("success","failure") else "running"

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        if not self.guard(obs): return a
        # Refresh every tick during fast insertion; normal cadence elsewhere.
        if self.phase=="advance" or self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        p=np.asarray(obs["base_pose_world"],float)
        q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float)
        m,_,_=self.measure(obs)
        if self.phase=="lateral":
            metrics=self.observe_rim(obs) if self.n==1 or self.n%10==0 else self.latest
            ml=(m-self.origin)@self.R[0]
            center=float(ml.mean()) if metrics is None else metrics["center_m"]
            width=float(np.ptp(ml)-.14) if metrics is None else metrics["width_m"]
            deficit=max(0.,self.width_target-width)
            # Increment each base along the hand-to-hand axis only.
            delta=np.zeros(2)
            for j,i in enumerate(self.side_order):
                delta[i]=np.clip(-center+(2*j-1)*deficit*.5,-.02,.02)
            candidate=p[:,:2]+delta[:,None]*self.R[0,:2]
            offset=(candidate-self.base_start[:,:2])@self.R[0,:2]
            self.base_goal=self.base_start[:,:2]+np.clip(offset,-.15,.15)[:,None]*self.R[0,:2]
            ready=metrics is not None and abs(center)<.02 and deficit<.015
            self.result["lateral_measurement"]=dict(center_m=center,width_m=width,deficit_m=deficit,
                                                   visible=metrics is not None)
            if self.stable.update(ready) or self.n>=240:
                if not ready: self.warn("Lateral target incomplete; continue",**self.result["lateral_measurement"])
                self.milestones.append(dict(step=self.total,phase="lateral",metrics=metrics))
                self.hold_here(obs); self.change("base_settle")
                return a
            a=self.base_commands(obs,self.base_goal,.08)
        elif self.phase=="base_settle":
            a=self.base_commands(obs,self.base_goal,.04)
            if self.n>=15: self.start_roll(obs); return np.zeros_like(a)
        elif self.phase in ("roll_sample","roll_restore"):
            a=self.base_commands(obs,self.base_goal,.04)
            for i in (0,1):
                a[i,7]=bounded_position(self.roll_target[i]-q[i,10],ctl[i,4]-q[i,10],5.5,.12,4.)
            ready=max(abs(self.roll_target-q[:,10]))<np.deg2rad(3)
            if self.stable.update(ready) or self.n>=120:
                i=int(self.side_order[self.roll_robot_index])
                if not ready: self.warn("Wrist target not reached",robot=i)
                if self.phase=="roll_restore":
                    self.roll_robot_index+=1
                    if self.roll_robot_index>=2: self.start_height(obs)
                    else: self.start_roll_side(obs)
                    return np.zeros_like(a)
                metrics=self.observe_rim(obs)
                score=self.score_roll(metrics)
                self.roll_samples.append(dict(step=self.total,robot=i,roll_deg=float(np.degrees(q[i,10])),
                                              score=score,metrics=metrics))
                if score is not None and (self.roll_best is None or score>self.roll_best[0]):
                    self.roll_best=(score,float(q[i,10]))
                self.roll_index+=1
                if self.roll_index<len(self.roll_jobs):
                    self.roll_target[i]=self.roll_jobs[self.roll_index]
                    self.change("roll_sample")
                else:
                    if self.roll_best is None:
                        self.warn("No reliable local opening score",robot=i)
                        self.roll_target[i]=self.roll_jobs[0]
                    else: self.roll_target[i]=self.roll_best[1]
                    self.change("roll_restore")
                return np.zeros_like(a)
        elif self.phase=="height":
            a=self.base_commands(obs,self.base_goal,.04)
            if self.n==1 or self.n%15==0:
                metrics=self.observe_rim(obs)
                if metrics is not None:
                    for j,i in enumerate(self.side_order):
                        s=metrics["sides"][j]
                        if s is not None:
                            error=self.hl[j,2]-s["center_m"]
                            self.lift_target[i]=np.clip(q[i,3]+error,self.q0[i,3]-.12,self.q0[i,3]+.12)
            for i in (0,1):
                a[i,3]=bounded_position(self.lift_target[i]-q[i,3],ctl[i,0]-q[i,3],1.54,.06,4.)
            ready=(self.latest is not None and all(s is not None and s["straddles"] for s in self.latest["sides"])
                   and max(abs(self.lift_target-q[:,3]))<.008 and max(abs(ctl[:,0]-q[:,3]))<.008)
            if self.stable.update(ready) or self.n>=180:
                if not ready: self.warn("Vertical straddling incomplete; continue",metrics=self.latest)
                self.milestones.append(dict(step=self.total,phase="height",metrics=self.latest))
                self.change("height_settle"); return np.zeros_like(a)
        elif self.phase=="height_settle":
            a=self.base_commands(obs,self.base_goal,.04)
            lag=(max(abs(ctl[:,0]-q[:,3]))>.012 or max(abs(ctl[:,4]-q[:,10]))>np.deg2rad(5))
            if self.n>=15 and (not lag or self.n>=60):
                if lag: self.warn("Residual joint tracking lag before advance")
                self.start_advance(obs); return np.zeros_like(a)
        elif self.phase=="advance":
            direction=self.R[1,:2]
            if max(abs(q[:,3]-self.advance_joint_reference[:,0]))>.035 or max(abs(q[:,10]-self.advance_joint_reference[:,1]))>np.deg2rad(12):
                if not getattr(self,"best_effort_dressing",False): self.fail("Excess lift or wrist drift during straight insertion"); return a
                self.result["advance_joint_drift_advisory"]=True
            forward=(p[:,:2]-self.advance_start)@direction
            lateral=(p[:,:2]-self.advance_start)@self.R[0,:2]
            if max(abs(lateral))>.06 or np.ptp(forward)>.08:
                if not getattr(self,"best_effort_dressing",False): self.fail("Excess insertion formation drift"); return a
                self.result["advance_formation_drift_advisory"]=True
            if not self.advance_pause_active:
                self.forward_history.append(forward.copy())
                self.forward_history=self.forward_history[-40:]
            if min(forward)>=self.distance-.012:
                self.change("hold"); return a
            if self.n>=200 or (len(self.forward_history)==40 and np.max(forward-self.forward_history[0])<.005):
                self.warn("Straight advance stalled or timed out",actual_forward_m=forward.tolist())
                if not getattr(self,"best_effort_dressing",False): self.fail("Insertion travel incomplete"); return a
                self.result["advance_incomplete"]=True
                self.change("hold"); return a
            previous_progress=self.progress
            self.progress=min(self.distance,self.progress+self.insert_speed*.05,float(min(forward))+.10)
            goal=self.advance_start+self.progress*direction
            # Feedforward until braking distance; lateral feedback maintains width.
            feed=direction*min(self.insert_speed,max(0.,(self.distance-max(forward))*3.))
            a=self.base_commands(obs,goal,self.insert_speed,feed)
        elif self.phase=="hold":
            if self.n>=20:
                self.result["completion"]="Best-effort insertion ended; threading unverified" if self.result.get("advance_incomplete") else "Straight insertion motion completed; threading unverified"
                self.change("success")
            return a
        if self.phase in ("advance","hold"):
            # Check measured velocity as well as the next commanded velocity;
            # reducing a command cannot instantly stop the physical bases.
            v=np.asarray(obs["base_twist_world"],float)
            coast=np.zeros_like(a)
            for i in (0,1):
                coast[i,:2]=(rotation_wxyz(p[i,3:]).T@v[i,:3])[:2]/.616
                coast[i,2]=v[i,5]/2.86
            if not self.sweep(obs,coast):
                self.fail("Observed obstruction in measured-velocity sweep"); return np.zeros_like(a)
        if not self.sweep(obs,a):
            self.refresh(obs)
            if not self.sweep(obs,a):
                # Never bypass an observed obstruction. Optional preparation
                # movements can be abandoned only if stationary pose is clear.
                collision=self.last_collision
                if self.phase in ("lateral","roll_sample","roll_restore","height") and self.sweep(obs,np.zeros_like(a)):
                    self.warn("Preparation motion blocked; abandon adjustment",collision=collision)
                    if self.phase=="lateral":
                        self.hold_here(obs); self.change("base_settle")
                    elif self.phase.startswith("roll"):
                        self.roll_target=q[:,10].copy()
                        self.start_height(obs)
                    else: self.change("height_settle")
                    return np.zeros_like(a)
                if (self.phase=="advance" and getattr(self,"best_effort_dressing",False)
                        and self.advance_pause_ticks<20):
                    # The measured-velocity sweep already passed this tick.
                    # Never wait in a pose predicted unsafe even with zero action.
                    if self.sweep(obs,np.zeros_like(a)):
                        self.advance_pause_ticks+=1
                        self.advance_pause_active=True
                        self.progress=previous_progress
                        self.n=max(0,self.n-1)
                        self.forward_history=[]
                        self.result.setdefault("advance_recovery",[]).append(dict(
                            step=self.total,event="blocked_hold",used_ticks=self.advance_pause_ticks,
                            blocker=collision))
                        self.last_collision=collision
                        return np.zeros_like(a)
                    self.result.setdefault("advance_recovery",[]).append(dict(
                        step=self.total,event="unsafe_stationary",blocker=collision,
                        stationary_blocker=self.last_collision))
                self.last_collision=collision
                self.fail("Observed obstruction in articulated sweep"); return np.zeros_like(a)
        if self.phase=="advance" and self.advance_pause_active:
            self.advance_pause_active=False
            self.result.setdefault("advance_recovery",[]).append(dict(
                step=self.total,event="resumed",used_ticks=self.advance_pause_ticks))
        return a

    def diagnostics(self,obs):
        out=dict(self.result,phase=self.phase,steps=self.total,transitions=self.history,
                 warnings=self.warnings,milestones=self.milestones,roll_samples=self.roll_samples,
                 latest_local_metrics=self.latest,last_collision=self.last_collision,
                 garment_contact_exception_count=self.contact_count,
                 geometry_warning_frames=self.mask.warning_frames,
                 narrow_phase_rejections=int(self.narrow_phase_rejections),narrow_phase_events=self.narrow_phase_events,
                 cloth_memory_removed=self.cloth_memory_removed,cloth_filter_events=self.cloth_filter_events)
        if self.m0 is not None:
            m,_,c=self.measure(obs)
            out.update(grasp_midpoints_world_m=m.tolist(),near_blue_points=c,
                       grasp_span_m=float(np.linalg.norm(m[1,:2]-m[0,:2])))
        if hasattr(self,"advance_start"):
            out["actual_forward_m"]=((np.asarray(obs["base_pose_world"])[:,:2]-self.advance_start)@self.R[1,:2]).tolist()
        return out


def make_controller(params):
    return BilateralInsertion(params)
