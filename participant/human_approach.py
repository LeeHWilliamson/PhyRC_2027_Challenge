"""G7: approach a human-relative observation waypoint, without dressing contact.

Only public RGB-D and robot measurements. Fixed formation orientation in
this stage; hand-relative destination from public observations. Reuses
FormationTurn's feedback, retention checks and live collision memory.
"""
import numpy as np
from controller import Stable
from occupancy_nav import Grid
from geometry import yaw_from_pose, wrap_angle
from robot_mask_model import RobotMaskModel
from formation_turn import (FormationTurn, footprint, blocked_centers,
                            reachable, simplify, rotated_boxes)
from human_localization import localize
from hand_localization import OnlineHands
from human_memory import agrees as shift_compatible_pose
from pickup_policy import cloud
from approach_mapping import shaded_fabric_mask, ClearingObstacleMemory

def grasp_anchored_cloud(points, midpoints, link_radius=.045):
    """Keep blue depth points connected in 3D to either measured grasp.

    Exact Euclidean neighbor tests inside adjacent spatial hash buckets.
    Both grasp neighborhoods must retain evidence. Disconnected blue objects
    are not garment extent; occluded fabric can still be missing.
    """
    p=np.asarray(points,float).reshape(-1,3)
    m=np.asarray(midpoints,float).reshape(2,3)
    p=p[np.isfinite(p).all(axis=1)]
    near=[(np.linalg.norm(p[:,:2]-x[:2],axis=1)<.12)&
          (abs(p[:,2]-x[2])<.10) for x in m]
    seeds=np.flatnonzero(near[0]|near[1])
    keys=np.floor(p/link_radius).astype(int)
    buckets={}
    for i,k in enumerate(keys): buckets.setdefault(tuple(k),[]).append(i)
    keep=np.zeros(len(p),bool); keep[seeds]=True
    queue=list(seeds)
    while queue:
        i=queue.pop()
        k=keys[i]
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for dz in (-1,0,1):
                    ids=buckets.get((k[0]+dx,k[1]+dy,k[2]+dz),[])
                    if not ids: continue
                    ids=np.asarray(ids,int); ids=ids[~keep[ids]]
                    ids=ids[np.sum((p[ids]-p[i])**2,axis=1)<=link_radius**2]
                    keep[ids]=True; queue.extend(ids.tolist())
    return p[keep],[int((keep&n).sum()) for n in near]

def departure_clear(points,parts,center,delta):
    """Conservative swept boxes from a measured pose inside grid padding.
    Match G7's square column and the live 12 mm veto, including both ends.
    """
    shift=np.r_[delta,0.]
    at=np.r_[center,0.]
    for _,_,lo,hi in rotated_boxes(parts,center,0.):
        low=at+lo+np.minimum(shift,0)-.012
        high=at+hi+np.maximum(shift,0)+.012
        if np.any(np.all((points>=low)&(points<=high),axis=1)):
            return False
    return True


def observation_route(grid, blocked, seen, center, head, forward, keepout, standoff, radius,
                      *, fallback_radius=None, diagnostics=None, hand_mid=None,
                      hand_floor=None, escape=None):
    """Select a reachable front observation cell, never cross the cloth keepout."""
    xy=grid.origin+np.moveaxis(np.indices(blocked.shape),0,-1)*grid.res
    # Include half-cell diagonal and tracking tolerance in the path keepout.
    unsafe=np.linalg.norm(xy-head,axis=-1)<keepout+.025+grid.res/np.sqrt(2)
    if hand_mid is not None:
        unsafe |= (xy-hand_mid)@forward < hand_floor+.025+grid.res/np.sqrt(2)
    blocked=blocked|unsafe
    start=grid.cell(center)
    departures=[]
    if escape is not None and blocked[start] and not unsafe[start]:
        # Only remove surplus grid padding at the measured start. Never
        # exempt a human keepout or jump across an unchecked obstruction.
        if escape(start):
            blocked[start]=False
            for dx in (-2,0,2):
                for dy in (-2,0,2):
                    cell=(start[0]+dx,start[1]+dy)
                    if (dx or dy) and grid.inside(cell) and not blocked[cell] and escape(cell):
                        departures.append(cell)
    dist,prev=reachable(blocked,start,grid.res,seen,escape,departures)
    target=(head if hand_mid is None else hand_mid)+standoff*forward
    # Reachability already covers the full grid. Keep the original ordering
    # and score, and use farther endpoints only when the near set is empty.
    limit=radius if fallback_radius is None else max(radius,fallback_radius)
    options=[]; farther=[]
    for cell,cost in dist.items():
        if escape is not None and cell==start: continue
        x=grid.world(cell)
        error=np.linalg.norm(x-target)
        if error>.22: continue
        distance=np.linalg.norm(x-center)
        if distance>limit: continue
        if hand_mid is None:
            if (x-head)@forward<standoff-.12: continue
        elif (x-hand_mid)@forward<.40: continue
        bucket=options if distance<=radius else farther
        bucket.append((float(error+.08*cost),cost,cell))
    if diagnostics is not None:
        diagnostics.update(approach_primary_candidates=len(options),
                           approach_search_radius_m=radius if options else limit,
                           approach_fallback_used=bool(not options and farther))
    if not options: options=farther
    if not options: return blocked,None,len(dist),0
    _,_,cell=min(options)
    path=[cell]
    while path[-1]!=start: path.append(prev[path[-1]])
    return blocked,simplify(path[::-1]),len(dist),len(options)

class HumanApproach(FormationTurn):
    def __init__(self,params):
        super().__init__(params)
        self.track_hands = params.get("track_hands", False)
        self.human_model=RobotMaskModel.load(params["robot_mask_model_path"],.025)
        self.standoff=float(params.get("approach_standoff_m",1.15))
        if not 1.0<=self.standoff<=1.6: raise ValueError("Expected approach standoff 1.0..1.6 m")

    def reset(self):
        super().reset()
        self.memory=ClearingObstacleMemory()
        self.hands = OnlineHands()
        self.early_reference = None
        self.hand_mid=None
        self.close_attempted=False
        self.head=None; self.forward=None; self.keepout=None
        self.localization_history=[]; self.last_localization=-100

    def estimate(self,obs):
        r=localize(obs,self.matrix,self.hfov,self.human_model)
        candidates=[{k:v for k,v in x.items() if not k.endswith("_indices")} for x in r["candidates"]]
        self.localization_history.append(dict(step=self.total,candidates=candidates,
                                              geometry_hold=r["geometry_hold"]))
        entry=self.last_localization<0
        self.last_localization=self.total
        valid=[c["orientation"] for c in candidates if c["orientation"]["status"]=="provisional"]
        live=valid[0] if len(valid)==1 else None
        if entry:
            self.result.update(entry_candidates=len(candidates),entry_orientations=len(valid),
                entry_geometry_hold=r["geometry_hold"],
                entry_reasons=[c["orientation"]["reason"] for c in candidates])
            if r["geometry_hold"] or len(valid)>1:
                return None
            ref=self.early_reference
            if live is not None and ref is not None:
                shift=float(np.linalg.norm(np.subtract(live["head_proxy_world_m"],ref["head_proxy_world_m"])))
                angle=float(np.degrees(np.arccos(np.clip(np.dot(live["forward_xy"],ref["forward_xy"]),-1,1))))
                self.result.update(entry_shift_m=shift,entry_angle_deg=angle)
                if shift>.25 or angle>35:
                    self.result["entry_conflict"]=True
                    return None
            if live is None and ref is None:
                return None
            # Keep the established G7 path for a clear, unambiguous current view.
            # Reject multiple raw candidates without independent corroboration.
            if len(candidates)>1 and ref is None:
                return None
            selected=live if live is not None else ref
            self.result["orientation_source"]="live" if live is not None else "early_consensus"
            if self.track_hands:
                self.hands.head=np.array(selected["head_proxy_world_m"],float)
                self.hands.forward=np.array(selected["forward_xy"],float)
                if ref is not None and shift_compatible_pose(self.hands.head, self.hands.forward,
                        np.asarray(ref["head_proxy_world_m"],float), np.asarray(ref["forward_xy"],float)):
                    self.hands.seed_early(ref.get("early_hand_proposals", []))
        else:
            selected=live if not r["geometry_hold"] and len(candidates)==1 else None
        if self.track_hands and self.total % 40 == 0:
            self.hands.observe(self.total,r)
        if selected is None: return None
        return np.asarray(selected["head_proxy_world_m"])[:2],np.asarray(selected["forward_xy"])

    def initialize(self,obs):
        m,local,counts=self.measure(obs)
        if not np.all(obs["gripper_close_command"]) or min(counts)<8:
            self.fail("Expected retained bilateral grasp"); return
        self.center=m[:,:2].mean(axis=0)
        self.span=float(np.linalg.norm(m[1,:2]-m[0,:2]))
        self.pose0=np.asarray(obs["base_pose_world"],float).copy()
        self.yaw0=np.array([yaw_from_pose(x) for x in self.pose0])
        self.ctl0=np.asarray(obs["controller_target"],float).copy(); self.local0=local.copy()
        self.gap0=np.asarray(obs["fingertip_origin_distance"],float).reshape(2)
        if self.span<.18 or abs(m[1,2]-m[0,2])>.035:
            self.fail("Expected separated, leveled grasp"); return
        self.m0=m.copy()
        estimate=self.estimate(obs)
        if estimate is None:
            self.fail("Live human orientation conflicts with earlier observations"
                      if self.result.get("entry_conflict") else "No unique provisional human orientation"); return
        self.head,self.forward=estimate
        span_axis=(m[1,:2]-m[0,:2])/self.span
        alignment=float(np.degrees(np.arcsin(np.clip(abs(span_axis@self.forward),0,1))))
        self.result.update(human_head_proxy_world_xy=self.head.tolist(),
            human_forward_world_xy=self.forward.tolist(),
            span_transverse_error_deg=alignment)
        # This observation stage preserves orientation even when imperfectly
        # transverse; no threading or assumption of correct shirt facing.
        blue=np.concatenate([cloud(obs,i,self.matrix) for i in (0,1)])
        raw_radius=float(np.max(np.linalg.norm(blue[:,:2]-self.center,axis=1))) if len(blue) else None
        cloth,retained=grasp_anchored_cloud(blue,m)
        self.result.update(raw_cloth_radius_m=raw_radius,raw_blue_points=len(blue),
            retained_cloth_points=len(cloth),rejected_blue_points=len(blue)-len(cloth),
            retained_near_grippers=retained,cloth_link_radius_m=.045)
        if min(retained)<8 or len(cloth)<100:
            self.fail("Insufficient grasp-connected garment observations"); return
        cloth_radius=float(np.max(np.linalg.norm(cloth[:,:2]-self.center,axis=1)))
        # Provisional observation-only buffer, not a human dimension obtained
        # from simulator internals. Include observed cloth radius + 70 cm.
        self.keepout=.70+max(.25,cloth_radius)
        standoff=max(self.standoff,self.keepout+.16)
        self.result.update(observed_cloth_radius_m=cloth_radius,cloth_center_keepout_m=self.keepout,
            observation_standoff_m=standoff,desired_observation_world_xy=(self.head+standoff*self.forward).tolist())
        if standoff>1.8:
            self.fail("Observed cloth extent too large for bounded observation approach"); return
        self.grid=Grid(self.center,res=.05,half=4.,local_height_aware=True)
        self.grid.robot_geometry=self.mask
        self.grid.fabric_mask_fn=shaded_fabric_mask
        self.refresh(obs)
        self.outer_keepout=self.keepout
        self.outer_standoff=standoff
        self.plan_approach(obs,m,initial=True)

    def close_geometry(self,obs,m):
        report=self.hands.report()
        if report["status"]!="provisional": return None
        hands=np.array([h["center_world_m"] for h in report["hands"]])
        mid=hands[:,:2].mean(axis=0)
        blue=np.concatenate([cloud(obs,i,self.matrix) for i in (0,1)])
        cloth,counts=grasp_anchored_cloud(blue,m)
        if min(counts)<8 or len(cloth)<100: return None
        xy=cloth[:,:2]-m[:,:2].mean(axis=0)
        # Full horizontal extent protects the body. Only the fabric near
        # hand height determines how far it projects into the hand plane.
        band=(cloth[:,2]>=min(hands[:,2])-.15)&(cloth[:,2]<=max(hands[:,2])+.15)
        if not band.any(): return None
        reach=max(0.,float(np.max(-xy[band]@self.forward)))
        stagger=float(np.max((hands[:,:2]-mid)@self.forward))
        radius=max(self.result["observed_cloth_radius_m"],float(np.linalg.norm(xy,axis=1).max()))
        floor=reach+stagger+.08
        return mid,.35+max(.25,radius),floor

    def plan_approach(self,obs,m,initial=False,optional=False):
        origin=m[:,:2].mean(axis=0)
        grid=self.grid
        if not initial:
            # Keep observation history in the original world map. Anchor a
            # separate planning grid exactly at the stopped formation.
            grid=Grid(origin,res=self.grid.res,half=4.,local_height_aware=True)
            shift=np.rint((grid.origin-self.grid.origin)/grid.res).astype(int)
            x,y=np.indices(grid.seen.shape)
            x+=shift[0]; y+=shift[1]
            valid=(x>=0)&(x<self.grid.n)&(y>=0)&(y<self.grid.n)
            grid.seen[valid]=self.grid.seen[x[valid],y[valid]]
        parts=footprint(self.physical,obs)
        margin=.03+grid.res/np.sqrt(2)
        blocked=blocked_centers(grid,self.points,parts,origin,0.,margin)
        if initial and blocked[grid.cell(origin)]:
            self.record_collision(obs,np.zeros((2,9)),margin=margin)
            self.fail("Initial formation intersects conservative observed obstacle envelope"); return
        def escape(cell):
            return departure_clear(self.points,parts,origin,grid.world(cell)-origin)
        seen=np.ones_like(blocked)
        for pose in obs["base_pose_world"]:
            shift=np.rint((pose[:2]-origin)/grid.res).astype(int)
            idx=np.indices(seen.shape); x=idx[0]+shift[0]; y=idx[1]+shift[1]
            inside=(x>=0)&(x<grid.n)&(y>=0)&(y<grid.n)
            seen &= inside & grid.seen[np.clip(x,0,grid.n-1),np.clip(y,0,grid.n-1)]
        close=None
        if not initial and self.track_hands:
            close=self.close_geometry(obs,m)
        choices=[]
        if close is not None:
            mid,keepout,floor=close
            choices.append((mid,keepout,floor,.425))
        if not optional and self.hand_mid is None:
            choices.append((None,self.outer_keepout,None,self.outer_standoff))
        for mid,keepout,floor,standoff in choices:
            info={}
            mask,path,n,candidates=observation_route(grid,blocked,seen,origin,
                self.head,self.forward,keepout,standoff,2.5,fallback_radius=4.,
                diagnostics=info,hand_mid=mid,hand_floor=floor,
                escape=None if initial else escape)
            if path is not None: break
        else:
            if optional:
                self.result["closer_goal_unavailable"]=True
                self.change(self.previous_phase)
                return
            self.fail("No reachable front observation waypoint outside cloth keepout"); return
        self.plan_grid=grid
        self.plan_blocked=mask
        self.hand_mid=mid
        self.hand_floor=floor
        self.keepout=keepout
        if mid is not None: self.close_attempted=True
        self.plan_start=origin.copy()
        self.leg=0; self.progress=0.
        self.offset=origin-self.center
        self.leg_start=self.offset.copy()
        self.waypoints=[grid.world(c)-self.center for c in path[1:]]
        self.turn_center=grid.world(path[-1])
        self.target_theta=0.
        anchor=self.head if mid is None else mid
        self.result.update(info,reachable_cells=n,observation_candidates=candidates,
            planning_margin_m=float(margin),initial_span_m=self.span,
            cloth_center_keepout_m=keepout,hand_plane_floor_m=floor,
            observation_reference="head" if mid is None else "hands",
            observation_standoff_m=standoff,
            desired_observation_world_xy=(anchor+standoff*self.forward).tolist(),
            observation_goal_world_xy=self.turn_center.tolist(),
            planned_forward_distance_m=float((self.turn_center-anchor)@self.forward),
            translation_waypoints_world_xy=[(self.center+x).tolist() for x in self.waypoints])
        self.change("g5_translate" if self.waypoints else "g6_hold")

    def refresh(self,obs):
        super().refresh(obs)
        self.memory.contradict(obs,self.matrix,self.hfov,self.total,self.grid.obstacle_points)
        self.points,self.sources,self.source_steps,self.persistent,self.memory_rows=self.memory.arrays()
        self.result.update(depth_cleared_obstacles=self.memory.cleared,
                           depth_clear_events=self.memory.clear_events)

    def change(self,phase):
        # Reuse the tested translation/hold state machine; no rotation.
        if phase=="g6_rotate": phase="g6_hold"
        super().change(phase)
        if phase=="g6_hold": self.stable=Stable(60)

    def goal_error(self,m):
        return float(np.linalg.norm(m[:,:2].mean(axis=0)-self.turn_center))

    def blocked_sweep(self,m,counts):
        # Only a predicted external hit on the last translation can shorten G7.
        hit=self.last_collision
        if (self.phase!="g5_translate" or not hit["fraction"]>0
                or "partner_component" in hit or min(counts)<8):
            return super().blocked_sweep(m,counts)
        if self.leg!=len(self.waypoints)-1 or self.goal_error(m)>.05:
            if self.replans>=2:
                return super().blocked_sweep(m,counts)
            self.replans+=1
            self.result.setdefault("approach_replans",[]).append(dict(
                step=self.total,obstruction=hit,old_goal_world_xy=self.turn_center.tolist(),
                old_leg=self.leg,remaining_m=self.goal_error(m)))
            self.blocked_since=None
            self.change("approach_replan")
            return
        if not self.track_hands or self.hands.report()["status"]!="provisional":
            return super().blocked_sweep(m,counts)
        center=m[:,:2].mean(axis=0)
        self.result["blocked_arrival"]=dict(step=self.total,error_m=self.goal_error(m),
            stopped_center_world_xy=center.tolist(),obstruction=hit)
        # Anchor the normal per-gripper stability checks here. Leave the
        # original observation goal intact for the independent 5 cm bound.
        self.offset=center-self.center
        self.blocked_since=None
        self.change("blocked_arrival_hold")
        self.stable=Stable(60)

    def __call__(self,obs):
        # Once per approach, replace the coarse destination when the
        # existing localization pass has a pair. No extra scans or motion.
        if (self.phase in ("g5_translate","g6_hold") and not self.close_attempted
                and self.track_hands and self.blocked_since is None
                and self.last_localization==self.total and self.total>0
                and self.result.get("human_head_to_grasp_center_m",np.inf)<1.7
                and self.hands.report()["status"]=="provisional"):
            self.close_attempted=True
            self.previous_phase=self.phase
            self.change("approach_refine")
        if self.phase not in ("blocked_arrival_hold","approach_replan","approach_refine"):
            return super().__call__(obs)
        neutral=np.zeros((2,9),np.float32)
        self.total+=1; self.n+=1
        m,local,counts=self.measure(obs)
        if not self.guard(obs,m,local,counts): return neutral
        if self.phase!="blocked_arrival_hold":
            twist=np.asarray(obs["base_twist_world"])
            ready=self.stable.update(min(counts)>=8 and
                np.max(np.linalg.norm(twist[:,:3],axis=1))<.02 and
                np.max(np.linalg.norm(twist[:,3:],axis=1))<.05)
            if ready or self.total-self.last_map>=5: self.refresh(obs)
            if self.mask.runtime_hold or not self.record_collision(obs,neutral):
                self.fail("Unsafe stationary formation during approach planning")
            elif ready:
                optional=self.phase=="approach_refine"
                self.plan_approach(obs,m,optional=optional)
                if not optional:
                    self.result["approach_replans"][-1].update(settled_step=self.total,
                        outcome=self.phase,new_goal_world_xy=self.turn_center.tolist())
            elif self.n>=60:
                self.fail("Formation did not settle for approach planning")
            return neutral
        ready=self.stable.update(self.valid(obs,m,counts))
        if ready or self.total-self.last_map>=5:
            self.refresh(obs)
        if self.mask.runtime_hold or not self.record_collision(obs,neutral):
            self.fail("Unsafe stationary formation at blocked arrival")
        elif ready:
            if self.guard(obs,m,local,counts,settled=True):
                self.result["blocked_arrival"].update(settled_error_m=self.goal_error(m))
                self.change("success")
        elif self.n>=160:
            self.fail("Could not settle at blocked arrival")
        return neutral

    def guard(self,obs,m,local,counts,settled=False):
        if not super().guard(obs,m,local,counts,settled): return False
        if self.head is not None and self.keepout is not None:
            distance=float(np.linalg.norm(m[:,:2].mean(axis=0)-self.head))
            self.result["human_head_to_grasp_center_m"]=distance
            if distance<self.keepout:
                self.fail("Entered conservative cloth center human keepout"); return False
        if self.head is not None and (self.total-self.last_localization>=40 or settled):
            estimate=self.estimate(obs)
            if estimate is not None:
                h,f=estimate
                shift=float(np.linalg.norm(h-self.head))
                angle=float(np.degrees(np.arccos(np.clip(f@self.forward,-1,1))))
                self.result.update(latest_head_shift_m=shift,latest_forward_difference_deg=angle)
                if shift>.25 or angle>35:
                    self.fail("New human estimate conflicts with cached approach reference"); return False
        if self.hand_mid is not None:
            center=m[:,:2].mean(axis=0)
            if (center-self.hand_mid)@self.forward<self.hand_floor:
                self.fail("Entered garment clearance buffer at hands"); return False
            if self.total==self.last_localization or settled:
                geometry=self.close_geometry(obs,m)
                if geometry is None:
                    self.fail("Lost bilateral observations on close approach"); return False
                mid,keepout,floor=geometry
                # Retain increases between sparse measurements. A new plan
                # can set a new reference after the formation has settled.
                self.keepout=max(self.keepout,keepout)
                self.hand_floor=max(self.hand_floor,floor+float((mid-self.hand_mid)@self.forward))
                if distance<self.keepout or (center-self.hand_mid)@self.forward<self.hand_floor:
                    self.fail("Updated cloth extent violates approach clearance"); return False
        if "blocked_arrival" in self.result:
            if not self.goal_error(m)<=.05:
                self.fail("Drifted outside blocked arrival tolerance"); return False
            if settled and self.hands.report()["status"]!="provisional":
                self.fail("Lost bilateral hand estimate at blocked arrival"); return False
        return True

    def diagnostics(self,obs):
        return dict(super().diagnostics(obs),localization_history=self.localization_history,
                    stage="G7 observation approach; translation only")

def make_controller(params):
    return HumanApproach(params)
