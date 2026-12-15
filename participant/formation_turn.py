"""G5/G6: plan translation and signed turn of a fixed bilateral grasp.
Public head RGB-D, robot FK, measured base and fingertip state only.
Garment/table overlap intentionally not constrained. Unknown space is risky,
not certified free. Requested rotation is a development task, not shirt perception.
"""
import heapq
import numpy as np
from controller import Stable, bounded_position
from geometry import inside_box, rotation_wxyz, yaw_from_pose, wrap_angle
from occupancy_nav import Grid
from robot_mask_model import RobotMaskModel
from pickup_policy import cloud
from perception import blue_mask, gold_mask
from geometry import rot

def transport_fabric_mask(rgb,depth,valid,max_depth_delta=.025):
    """Two-pixel boundary expansion anchored to confident fabric depth.

    Compare every candidate directly with an original confident pixel, not
    a previously expanded pixel: no chained depth drift or wraparound.
    """
    depth=np.asarray(depth,float)
    valid=np.asarray(valid,bool)&np.isfinite(depth)&(depth>.08)&(depth<8.)
    confident=blue_mask(rgb)|gold_mask(rgb)
    seed=confident&valid
    out=confident.copy()
    h,w=depth.shape
    for dv in range(-2,3):
        for du in range(-2,3):
            if not 0<du*du+dv*dv<=4: continue
            dst=(slice(max(0,dv),min(h,h+dv)),slice(max(0,du),min(w,w+du)))
            src=(slice(max(0,-dv),min(h,h-dv)),slice(max(0,-du),min(w,w-du)))
            with np.errstate(invalid="ignore"):
                compatible=abs(depth[dst]-depth[src])<=max_depth_delta
            out[dst]|=valid[dst]&seed[src]&compatible
    return out

def held_fabric_returns(obs,points,sources):
    """Additional transport-only filter on supported obstacle samples.

    Require a closed grasp, proximity, matching hue and two original fabric
    pixels at compatible depth. Never grow from another inferred edge pixel.
    """
    remove=np.zeros(len(points),bool)
    near=np.zeros(len(points),bool)
    for i,pose in enumerate(obs["base_pose_world"]):
        if not np.asarray(obs["gripper_close_command"]).reshape(2)[i]:
            continue
        mid=np.mean(obs["fingertip_position_base"][i],axis=0)@rotation_wxyz(pose[3:]).T+pose[:3]
        near |= (np.linalg.norm(points[:,:2]-mid[:2],axis=1)<.12)&(abs(points[:,2]-mid[2])<.10)
    for index in np.flatnonzero(near):
        k,u,v=map(int,sources[index])
        rgb=obs["rgb"][k]
        r,g,b=map(float,rgb[v,u,:3])
        # Allow muted blue, shadowed blue and yellow-white edge blends.
        blue=b>=max(r,g)*1.12+4 and b-min(r,g)>=12
        gold=min(r,g)>=b*1.12+4 and min(r,g)-b>=12
        if not (blue or gold): continue
        region=np.s_[max(0,v-4):v+5,max(0,u-4):u+5]
        z=obs["depth"][k,...,0]
        depth=z[region].astype(float)
        valid=obs["depth_valid"][k,...,0][region].astype(bool)
        anchors=(blue_mask if blue else gold_mask)(rgb[region])
        with np.errstate(invalid="ignore"):
            compatible=valid&np.isfinite(depth)&(depth>.08)&(depth<8.)&(abs(depth-z[v,u])<=.025)
        remove[index]=np.count_nonzero(anchors&compatible)>=2
    return remove


def column_radius(vertices):
    # Authored mast visual/collision radii <= .170 m. Keep .180 m around
    # the axis, plus half the horizontal displacement due to measured tilt.
    # corners() alternates the low/high z vertices of each vertical edge.
    return .18 + .5*np.linalg.norm(vertices[1,:2]-vertices[0,:2])


def column_hits(points, center, radius, delta=(0.,0.)):
    """Distance to the horizontal axis track, after a padded box test."""
    d=np.asarray(delta,float)
    q=points[:,:2]-center
    t=np.clip((q@d)/max(float(d@d),1.e-15),0.,1.)
    return np.sum((q-t[:,None]*d)**2,axis=1)<=radius**2+1.e-12


def start_hits(points,parts,center,margin,delta=(0.,0.)):
    """Measured formation or conservative swept box to a neighboring cell."""
    shift=np.r_[delta,0.]
    pad=np.array([margin,margin,.025])
    for robot,name,lo,hi in rotated_boxes(parts,center,0.,round_column=True):
        hit=inside_box(points,lo+np.minimum(shift,0)+np.r_[center,0.]-pad,
                       hi+np.maximum(shift,0)+np.r_[center,0.]+pad)
        if name=="column" and hit.any():
            axis=center+(lo[:2]+hi[:2])/2
            hit[hit]=column_hits(points[hit],axis,(hi[0]-lo[0])/2+margin,delta)
        if hit.any():
            yield robot,name,np.flatnonzero(hit)


def corners(lo,hi):
    return np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])

def footprint(model,obs):
    """World corners grouped by robot and component; static bodies included."""
    out=[]
    for i,pose in enumerate(obs["base_pose_world"]):
        r=rotation_wxyz(pose[3:])
        t=model.transforms(obs["joint_position"][i])
        local=[(name,corners(lo,hi)@t[link][:3,:3].T+t[link][:3,3])
               for link,name,lo,hi in model.boxes]
        for name,radius,zlo,zhi in (("base",.22,.02,.24),("column",.18,.24,1.65),("head",.22,1.48,1.65)):
            local.append((name,corners([-radius,-radius,zlo],[radius,radius,zhi])))
        out.append([(name,v@r.T+pose[:3]) for name,v in local])
    return out

def rotated_boxes(parts,center,theta,round_column=False):
    r=rot(theta)
    for i,row in enumerate(parts):
        for name,v in row:
            w=v.copy(); w[:,:2]=(v[:,:2]-center)@r.T
            if name in ("base","column","head"):
                radius=.18 if name=="column" else .22
                if round_column and name=="column": radius=column_radius(v)
                c=w[:,:2].mean(axis=0)
                yield i,name,np.r_[c-radius,w[:,2].min()],np.r_[c+radius,w[:,2].max()]
            else:
                yield i,name,w.min(axis=0),w.max(axis=0)

def planning_boxes(parts,center,theta,margin,round_column):
    for _,name,lo,hi in rotated_boxes(parts,center,theta,round_column):
        if name!="column" or not round_column:
            yield lo,hi,margin
            continue
        # Four concentric rectangles cover the padded disk conservatively.
        # At each x band use the largest y extent anywhere in that band.
        c=(lo[:2]+hi[:2])/2
        r=(hi[0]-lo[0])/2+margin
        for x,y in ((.383,1.),(.708,.924),(.924,.708),(1.,.383)):
            half=r*np.array([x,y])
            yield np.r_[c-half,lo[2]],np.r_[c+half,hi[2]],0.


def blocked_centers(grid,points,parts,center,theta,margin,round_column=False):
    """Rasterize forbidden formation centers using height-stratified rectangles.
    Each depth point stamps the inverse component footprint; difference arrays
    make all candidate centers cheap to evaluate at once.
    """
    n=grid.n; res=grid.res; origin=grid.origin
    diff=np.zeros((n+1,n+1),np.int32)
    for lo,hi,pad in planning_boxes(parts,center,theta,margin,round_column):
        p=points[(points[:,2]>=lo[2]-.025)&(points[:,2]<=hi[2]+.025),:2]
        if not len(p): continue
        a=np.ceil((p-hi[:2]-pad-origin)/res-1e-8).astype(int)
        b=np.floor((p-lo[:2]+pad-origin)/res+1e-8).astype(int)
        good=np.all(b>=0,axis=1)&np.all(a<n,axis=1)&np.all(a<=b,axis=1)
        a=np.clip(a[good],0,n-1); b=np.clip(b[good],0,n-1)+1
        np.add.at(diff,(a[:,0],a[:,1]),1)
        np.add.at(diff,(b[:,0],a[:,1]),-1)
        np.add.at(diff,(a[:,0],b[:,1]),-1)
        np.add.at(diff,(b[:,0],b[:,1]),1)
    return diff.cumsum(0).cumsum(1)[:n,:n]>0

def reachable(blocked,start,res,seen,departure_ok=None,departures=()):
    """Dijkstra in fixed-orientation configuration space; no corner cutting."""
    n=len(blocked); dist={start:0.}; prev={}; queue=[(0.,start)]
    if blocked[start]: return {},{}
    # Only explicit swept-clear escape segments may cross a padded start.
    for q in departures:
        cost=res*np.hypot(q[0]-start[0],q[1]-start[1])*(1. if seen[q] else 2.5)
        dist[q]=cost; prev[q]=start; heapq.heappush(queue,(cost,q))
    while queue:
        cost,c=heapq.heappop(queue)
        if cost!=dist[c]: continue
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            q=(c[0]+dx,c[1]+dy)
            if not (0<=q[0]<n and 0<=q[1]<n) or blocked[q]: continue
            if dx and dy and (blocked[c[0]+dx,c[1]] or blocked[c[0],c[1]+dy]): continue
            if c==start and departure_ok is not None and not departure_ok(q): continue
            d=cost+res*np.hypot(dx,dy)*(1. if seen[q] else 2.5)
            if d<dist.get(q,np.inf):
                dist[q]=d; prev[q]=c; heapq.heappush(queue,(d,q))
    return dist,prev

def simplify(path):
    """Only merge collinear grid edges; never shortcut unchecked cells."""
    if len(path)<3: return path
    out=[path[0]]
    for a,b,c in zip(path[:-2],path[1:-1],path[2:]):
        if tuple(np.subtract(b,a))!=tuple(np.subtract(c,b)): out.append(b)
    return out+[path[-1]]

class ObstacleMemory:
    """Recent returns plus world-stationary evidence, keyed by voxel/camera.

    A voxel earns persistence only after distinct observations spanning at
    least 1 s AND camera motion of at least 8 cm or 8 degrees. Repeated
    views from a stationary robot alone cannot promote a carried artifact.
    Unconfirmed returns expire after 1 s. Evidence gaps restart promotion.
    """
    def __init__(self,ttl=20,confirm_span=20,min_views=4):
        self.ttl=ttl; self.confirm_span=confirm_span; self.min_views=min_views
        self.rows={}; self.expired=0; self.promoted=0

    def update(self,points,sources,poses,step,rgb=None):
        for key,row in list(self.rows.items()):
            if not row["persistent"] and step-row["last"]>self.ttl:
                del self.rows[key]; self.expired+=1
        if not len(points): return
        keys=np.column_stack((np.floor(points/.025).astype(int),sources[:,0]))
        _,idx=np.unique(keys,axis=0,return_index=True)
        for j in idx:
            key=tuple(keys[j]); source=sources[j]; pose=poses[int(source[0])-3]
            row=self.rows.get(key)
            if row is None:
                row=dict(first=step,last=step,count=1,pose=pose.copy(),persistent=False)
                self.rows[key]=row
            elif step>row["last"]:
                row["count"]+=1
                row["last"]=step
                if (not row["persistent"] and row["count"]>=self.min_views
                        and step-row["first"]>=self.confirm_span):
                    moved=(np.linalg.norm(pose[:2]-row["pose"][:2])>=.08 or
                        abs(wrap_angle(yaw_from_pose(pose)-yaw_from_pose(row["pose"])))>=np.deg2rad(8))
                    if moved:
                        row["persistent"]=True; self.promoted+=1
            row.update(point=points[j].copy(),source=source.copy(),
                rgb=None if rgb is None else rgb[source[0],source[2],source[1],:3].tolist())

    def arrays(self):
        rows=list(self.rows.values())
        return (np.asarray([r["point"] for r in rows],float).reshape(-1,3),
                np.asarray([r["source"] for r in rows],int).reshape(-1,3),
                np.asarray([r["last"] for r in rows],int),
                np.asarray([r["persistent"] for r in rows],bool),rows)

class FormationTurn:
    def __init__(self,params):
        self.matrix=np.asarray(params["head_base_from_optical"],float)
        self.hfov=float(params.get("horizontal_fov_deg",70.))
        self.mask=RobotMaskModel.load(params["robot_mask_model_path"],.025)
        self.physical=RobotMaskModel.load(params["robot_mask_model_path"],0.)
        self.angle=np.deg2rad(float(params.get("turn_angle_deg",180.)))
        self.radius=float(params.get("turn_search_radius_m",2.5))
        self.speed=float(params.get("turn_translation_speed_m_s",.07))
        self.omega=np.deg2rad(float(params.get("turn_rotation_speed_deg_s",3.75)))
        if not (5<=np.degrees(self.angle)<=180.000001 and .5<=self.radius<=3.
                and .02<=self.speed<=.10 and np.deg2rad(1)<=self.omega<=np.deg2rad(6)):
            raise ValueError("Invalid formation planning limits")
        self.reset()

    def reset(self):
        self.phase="init"; self.total=0; self.n=0; self.result={}; self.history=[]
        self.robot=None; self.m0=None; self.stable=Stable(10); self.loss=Stable(20)
        self.mask.reset_monitor(); self.last_map=-100; self.last_collision=None
        self.theta=0.; self.offset=np.zeros(2); self.leg=0; self.progress=0.
        self.points=np.empty((0,3)); self.sources=np.empty((0,3),int)
        self.source_steps=np.empty(0,int)
        self.plan_blocked=None; self.turn_masks=[]; self.plan_grid=None
        self.memory=ObstacleMemory(); self.memory_rows=[]
        self.persistent=np.empty(0,bool); self.sweep_rechecks=[]
        self.blocked_since=None
        self.turn_memory=None
        self.turn_active=False
        self.replans=0

    def change(self,phase):
        self.phase=phase; self.n=0; self.stable=Stable(10)
        self.history.append(dict(step=self.total,phase=phase))

    def fail(self,reason):
        self.result.update(reason=reason,failed_phase=self.phase)
        self.change("failure")

    def measure(self,obs):
        poses=np.asarray(obs["base_pose_world"],float)
        local=np.asarray(obs["fingertip_position_base"],float).mean(axis=1)
        m=np.array([local[i]@rotation_wxyz(poses[i,3:]).T+poses[i,:3] for i in (0,1)])
        p=np.concatenate([cloud(obs,i,self.matrix) for i in (0,1)])
        counts=[int(np.count_nonzero((np.linalg.norm(p[:,:2]-x[:2],axis=1)<.12)&(abs(p[:,2]-x[2])<.10))) for x in m]
        return m,local,counts

    def refresh(self,obs):
        t=self.mask.prepare(obs,runtime=True)
        self.grid.observe(obs,self.matrix,self.hfov,t)
        points,sources=self.grid.obstacle_points,self.grid.obstacle_sources
        if self.grid.fabric_mask_fn is transport_fabric_mask:
            fabric=held_fabric_returns(obs,points,sources)
            filtered=dict(step=self.total,count=int(fabric.sum()),sources=sources[fabric][:20].tolist(),
                          points_world_m=points[fabric][:20].tolist())
            self.result["held_fabric_filter"]=filtered
            self.result.setdefault("initial_held_fabric_filter",filtered)
            points,sources=points[~fabric],sources[~fabric]
        self.memory.update(points,sources,
            np.asarray(obs["base_pose_world"],float),self.total,np.asarray(obs["rgb"]))
        self.points,self.sources,self.source_steps,self.persistent,self.memory_rows=self.memory.arrays()
        self.last_map=self.total
        self.result['fabric_boundary_sample_counts_by_camera']={str(k):v for k,v in self.grid.fabric_boundary_counts.items()}
        if self.total==0:
            self.result['initial_fabric_boundary_sample_counts_by_camera']=dict(self.result['fabric_boundary_sample_counts_by_camera'])

    def human_hint(self,obs):
        """Optional coarse skin-colour cluster from public head depth.
        Never used for contact targets; ambiguous/missing detections ignored.
        """
        p=self.grid.obstacle_points; s=self.grid.obstacle_sources
        if not len(p): return None
        rgb=np.asarray(obs["rgb"])[s[:,0],s[:,2],s[:,1]].astype(float)
        r,g,b=rgb.T
        mask=(r>95)&(r>1.10*g)&(g>1.06*b)&(r-b>25)&(p[:,2]>.75)&(p[:,2]<1.55)
        q=p[mask]
        if len(q)<25: return None
        c=np.median(q[:,:2],axis=0)
        near=q[np.linalg.norm(q[:,:2]-c,axis=1)<.35]
        if len(near)<25 or len(near)<.75*len(q) or np.ptp(near[:,2])<.10: return None
        return np.median(near[:,:2],axis=0)

    def start_evidence(self,obs,hits,start):
        evidence=[]
        for robot,name,ids in hits:
            pose=obs["base_pose_world"][robot]
            p=self.points[ids[:20]]
            evidence.append(dict(robot=robot,component=name,point_count=len(ids),
                points_world_m=p.tolist(),points_base_m=((p-pose[:3])@rotation_wxyz(pose[3:])).tolist(),
                sources=self.sources[ids[:20]].tolist(),observation_steps=self.source_steps[ids[:20]].tolist(),
                rgb=[self.memory_rows[j]["rgb"] for j in ids[:20]],
                cell=list(map(int,start)),step=self.total))
        return evidence

    def planning_points(self):
        """Use public, corroborated human observations only as extra occupancy.
        Never mix estimated locations with measured collision evidence.
        """
        reference=self.turn_memory.consensus() if self.turn_memory is not None else {}
        anchors=[]
        if reference.get("status")=="provisional":
            for key in ("head_proxy_world_m","torso_proxy_world_m"):
                if key in reference:
                    anchors.append(dict(kind=key,xyz=reference[key]))
            for hand in reference.get("early_hands",{}).get("hands",[]):
                if hand.get("status")=="provisional":
                    anchors.append(dict(kind="hand",xyz=hand["center_world_m"],
                        cameras=hand["cameras"],frames=hand["frames"],spread_m=hand["spread_m"]))
        self.result["turn_human_estimates"]=anchors
        if not anchors: return self.points
        # Sample a 6 cm planning allowance around each proxy, including
        # its center. This is an uncertainty allowance, not an anatomy model.
        offsets=np.indices((3,3,3)).reshape(3,-1).T*.06-.06
        return np.concatenate([self.points]+[offsets+row["xyz"] for row in anchors])

    def initialize(self,obs):
        self.turn_active=True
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
        self.grid=Grid(self.center,res=.05,half=4.,local_height_aware=True)
        self.grid.robot_geometry=self.mask
        self.grid.fabric_mask_fn=transport_fabric_mask
        self.refresh(obs)
        self.plan_turn(obs,m,False)

    def plan_turn(self,obs,m,retry):
        origin=m[:,:2].mean(axis=0)
        grid=self.grid
        if retry:
            # Anchor planning cells at measured grasp center without shifting
            # the observation map, carried evidence, grasp or angle references.
            grid=Grid(origin,res=self.grid.res,half=4.,local_height_aware=True)
            shift=np.rint((grid.origin-self.grid.origin)/grid.res).astype(int)
            x,y=np.indices(grid.seen.shape)
            x+=shift[0]; y+=shift[1]
            valid=(x>=0)&(x<grid.n)&(y>=0)&(y<grid.n)
            grid.seen[valid]=self.grid.seen[x[valid],y[valid]]
        self.plan_grid=grid
        points=self.planning_points()
        parts=footprint(self.physical,obs)
        rad=max(np.linalg.norm(v[:,:2]-origin,axis=1).max() for row in parts for _,v in row)
        start=grid.cell(origin)
        # 3 cm control margin plus half-cell diagonal covers grid edges;
        # rotation uses additional angular interpolation margin.
        margin=.03+grid.res/np.sqrt(2)
        blocked=blocked_centers(grid,points,parts,origin,0.,margin,True)
        self.plan_blocked=blocked.copy()
        # The grid is anchored at the measured center. Its initial pose has
        # no half-cell uncertainty. Keep full padding everywhere else.
        departure_ok=None; departures=[]
        self.result.update(initial_control_margin_m=.03,planning_margin_m=float(margin))
        if blocked[start]:
            # In a replan we may already be inside the planning buffer.
            # Never start inside the physical sweep veto. Verify the entire
            # exit to normal padded space, including the initial pose.
            clearance=.012 if retry else .03
            exact=list(start_hits(self.points,parts,origin,clearance))
            padded=list(start_hits(self.points,parts,origin,margin))
            evidence=self.start_evidence(obs,exact or padded,start)
            self.result.setdefault("start_checks",[]).append(dict(step=self.total,
                overlap=bool(exact),hits=evidence,filtered=self.result["held_fabric_filter"]))
            if not retry and padded and self.total<self.memory.ttl+1:
                self.change("g5_reobserve")
                return
            if exact:
                self.result["initial_blocked"]=True
                self.last_collision=evidence[0]
                self.fail("Measured formation blocked after reobservation"); return
            self.result["padding_only_start"]=True
            blocked[start]=False
            self.plan_blocked[start]=False
            def departure_ok(cell):
                delta=grid.world(cell)-origin
                return next(start_hits(points,parts,origin,clearance,delta),None) is None
            if retry:
                for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                    cell=(start[0]+2*dx,start[1]+2*dy)
                    if not blocked[cell] and departure_ok(cell):
                        departures.append(cell)
        self.result["start_check_step"]=self.total
        seen=np.ones_like(blocked)
        # Coverage of both base-center tracks, not merely the garment center.
        for pose in obs["base_pose_world"]:
            shift=np.rint((pose[:2]-origin)/grid.res).astype(int)
            idx=np.indices(seen.shape); x=idx[0]+shift[0]; y=idx[1]+shift[1]
            inside=(x>=0)&(x<grid.n)&(y>=0)&(y<grid.n)
            seen &= inside & grid.seen[np.clip(x,0,grid.n-1),np.clip(y,0,grid.n-1)]
        dist,prev=reachable(blocked,start,grid.res,seen,departure_ok,departures)
        human=self.human_hint(obs)
        candidates=[]; best=None; self.turn_masks=[]
        # After a partial rotation, complete the original signed turn.
        remaining=abs(self.target_theta-self.theta) if retry and self.theta else self.angle
        angles=np.linspace(0,remaining,max(1,int(np.ceil(remaining/np.deg2rad(5))))+1)
        extra=rad*(angles[1]-angles[0])/2
        signs=(int(np.sign(self.target_theta)),) if retry and self.theta else (1,-1)
        for sign in signs:
            bad=np.zeros_like(blocked)
            for theta in sign*angles:
                bad |= blocked_centers(grid,points,parts,origin,theta,margin+extra,True)
            self.turn_masks.append(bad)
            for cell,cost in dist.items():
                xy=grid.world(cell); delta=xy-origin
                if bad[cell] or np.linalg.norm(delta)>self.radius or np.linalg.norm(xy-self.center)>self.radius: continue
                # Stay within mapped bounds for all rotation samples.
                if np.any(abs(xy-self.center)+rad+margin>4.): continue
                human_cost=0. if human is None else 1.25*np.linalg.norm(xy-human)
                score=cost+human_cost
                key=(score,cost,0 if sign==1 else 1,cell)
                candidates.append(dict(center_world_xy=xy.tolist(),sign=sign,cost=float(cost),score=float(score)))
                if best is None or key<best[0]: best=(key,cell,sign)
        self.result.update(observed_obstacle_points=len(self.points),planning_samples=len(points),
            formation_radius_m=float(rad),
            human_hint_world_xy=None if human is None else human.tolist(),
            human_hint_method="optional head RGB-D skin cluster; unverified",
            reachable_cells=len(dist),feasible_turn_candidates=len(candidates),
            best_candidates=sorted(candidates,key=lambda x:x["score"])[:20],
            planning_margin_m=float(margin),rotation_interpolation_margin_m=float(extra),
            initial_span_m=self.span,initial_midpoints_world_m=self.m0.tolist())
        if best is None:
            self.fail("No reachable turnaround within bounded observed map"); return
        _,cell,sign=best
        path=[cell]
        while path[-1]!=start: path.append(prev[path[-1]])
        path=simplify(path[::-1])
        self.leg=0; self.progress=0.
        self.plan_start=origin.copy()
        self.offset=origin-self.center
        self.waypoints=[grid.world(c)-self.center for c in path[1:]]
        self.turn_center=grid.world(cell)
        self.target_theta=sign*self.angle
        self.leg_start=self.offset.copy()
        self.result.update(turn_center_world_xy=self.turn_center.tolist(),
            planned_rotation_deg=float(np.degrees(self.target_theta)),
            translation_waypoints_world_xy=[(self.center+x).tolist() for x in self.waypoints])
        self.change("g5_translate" if self.waypoints else "g6_rotate")

    def goals(self):
        g=self.m0.copy()
        g[:,:2]=self.center+self.offset+(self.m0[:,:2]-self.center)@rot(self.theta).T
        return g

    def blocked_sweep(self,m,counts):
        self.fail("Observed obstruction in live formation sweep")

    def record_collision(self,obs,a,margin=.012):
        """Live short-horizon check in measured robot link-local envelopes.
        Test current, half and full 150 ms predicted pose. Include partner AABBs.
        """
        parts=footprint(self.physical,obs)
        poses=np.asarray(obs["base_pose_world"],float)
        points=self.points
        for f in (0.,.5,1.):
            world=[[],[]]
            for i,row in enumerate(parts):
                shift=(rotation_wxyz(poses[i,3:])@np.r_[a[i,:2]*.616*.15*f,0.])
                # Backend public BASE_ANGULAR_RATE default: 2.86 rad/s.
                yaw=a[i,2]*2.86*.15*f
                for name,v in row:
                    w=v.copy()
                    w[:,:2]=(v[:,:2]-poses[i,:2])@rot(yaw).T+poses[i,:2]+shift[:2]
                    if name not in ("base","column","head"):
                        w[:,2]+=a[i,3]*1.54*.15*f
                    lo=w.min(axis=0); hi=w.max(axis=0)
                    if name in ("base","column","head"):
                        radius=.18 if name=="column" else .22
                        if self.turn_active and name=="column":
                            radius=column_radius(v)
                        c=w[:,:2].mean(axis=0); lo[:2]=c-radius; hi[:2]=c+radius
                    hit=inside_box(points,lo-margin,hi+margin)
                    if self.turn_active and name=="column" and hit.any():
                        ids=np.flatnonzero(hit)
                        hits=column_hits(points[ids],c,radius+margin)
                        hit[ids]=hits
                        if not hits.all():
                            j=int(ids[~hits][0])
                            self.result["last_column_corner_clear"]=dict(step=self.total,robot=i,
                                fraction=f,axis_world_xy=c.tolist(),radius_with_margin_m=float(radius+margin),
                                point_world_m=points[j].tolist(),source=self.sources[j].tolist(),
                                observation_step=int(self.source_steps[j]),
                                distance_m=float(np.linalg.norm(points[j,:2]-c)))
                    if np.any(hit):
                        self.last_collision=dict(step=self.total,robot=i,component=name,fraction=f,
                            point_count=int(hit.sum()),points_world_m=points[hit][:50].tolist(),
                            sources=self.sources[hit][:50].tolist(),observation_steps=self.source_steps[hit][:50].tolist(),
                            point_evidence=[dict(first_step=int(row["first"]),last_step=int(row["last"]),
                                distinct_views=int(row["count"]),persistent=bool(row["persistent"]),
                                age_steps=int(self.total-row["last"]),rgb=row["rgb"])
                                for row in [self.memory_rows[j] for j in np.flatnonzero(hit)[:50]]])
                        return False
                    world[i].append((name,lo,hi))
            lo0,hi0=[np.array([b[k] for b in world[0]]) for k in (1,2)]
            lo1,hi1=[np.array([b[k] for b in world[1]]) for k in (1,2)]
            hit=np.all(hi0[:,None,:]+.005>=lo1[None,:,:],axis=2)&np.all(hi1[None,:,:]+.005>=lo0[:,None,:],axis=2)
            if np.any(hit):
                k,l=np.argwhere(hit)[0]
                self.last_collision=dict(step=self.total,component=world[0][k][0],
                    partner_component=world[1][l][0],fraction=f)
                return False
        return True

    def valid(self,obs,m,counts):
        poses=np.asarray(obs["base_pose_world"],float)
        return (min(counts)>=8 and np.all(obs["gripper_close_command"])
                and np.max(np.linalg.norm(m-self.goals(),axis=1))<.025
                and max(abs(wrap_angle(self.yaw0[i]+self.theta-yaw_from_pose(poses[i]))) for i in (0,1))<np.deg2rad(4)
                and abs(np.linalg.norm(m[1,:2]-m[0,:2])-self.span)<.025
                and np.max(np.linalg.norm(obs["base_twist_world"][:,:3],axis=1))<.025)

    def guard(self,obs,m,local,counts,settled=False):
        poses=np.asarray(obs["base_pose_world"],float); ctl=np.asarray(obs["controller_target"],float)
        gap=np.asarray(obs["fingertip_origin_distance"],float).reshape(2)
        pending=ctl[:,0]-self.ctl0[:,0]-(local[:,2]-self.local0[:,2])
        checks=[
            (not np.all(obs["gripper_close_command"]),"Grip intent lost"),
            (min(counts)<8 if settled else self.loss.update(min(counts)<8),"Bilateral cloth evidence lost"),
            (abs(np.linalg.norm(m[1,:2]-m[0,:2])-self.span)>.06,"Span drift"),
            (max(abs(m[:,2]-self.m0[:,2]))>.04,"Height drift"),
            (np.linalg.norm(poses[1,:2]-poses[0,:2])<.52,"Base proximity"),
            (max(abs(poses[:,2]-self.pose0[:,2]))>.025 or any(rotation_wxyz(x[3:])[2,2]<.995 for x in poses),"Base tilt/elevation"),
            (np.max(abs(ctl[:,1:6]-self.ctl0[:,1:6]))>.02,"Arm/wrist/grip target drift"),
            (max(abs(gap-self.gap0))>.025,"Finger gap change"),
            (max(abs(pending))>.035,"Lift tracking lag"),
            (np.max(np.linalg.norm(m-self.goals(),axis=1))>.12,"Formation tracking error")]
        for bad,why in checks:
            if bad: self.fail(why); return False
        return True

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success":
            m,local,c=self.measure(obs)
            if self.guard(obs,m,local,c,settled=True) and not self.valid(obs,m,c):
                self.fail("Final formation lost during settling")
        return self.phase if self.phase in ("success","failure") else "running"

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        m,local,c=self.measure(obs)
        if not self.guard(obs,m,local,c): return a
        if self.phase=="turn_replan":
            # Zero base/arm commands preserve grip intent. Keep checking the
            # original bilateral guards while both bases decelerate.
            if self.total-self.last_map>=5: self.refresh(obs)
            twist=np.asarray(obs["base_twist_world"],float)
            quiet=(min(c)>=8 and np.max(np.linalg.norm(twist[:,:3],axis=1))<.02
                   and np.max(np.linalg.norm(twist[:,3:],axis=1))<.05)
            if self.stable.update(quiet):
                if self.last_map!=self.total: self.refresh(obs)
                if self.mask.runtime_hold:
                    self.fail("Invalid robot geometry during turn replan"); return a
                self.plan_turn(obs,m,True)
                entry=self.result["replans"][-1]
                entry.update(settled_step=self.total,outcome=self.phase)
                if self.phase!="failure":
                    entry.update(new_center_world_xy=self.turn_center.tolist(),
                                 waypoints=self.result["translation_waypoints_world_xy"])
            elif self.n>=60:
                self.fail("Formation did not settle for turn replan")
            return a
        if self.phase=="g5_reobserve":
            # Keep the grippers latched and remeasure while stationary. A
            # transient loss of cloth evidence must not authorize departure.
            if self.total-self.last_map>=5 or self.total>=self.memory.ttl+1:
                self.initialize(obs)
            return a
        if self.total-self.last_map>=5: self.refresh(obs)
        poses=np.asarray(obs["base_pose_world"],float)
        ctl=np.asarray(obs["controller_target"],float)
        yaw_error=np.array([wrap_angle(self.yaw0[i]+self.theta-yaw_from_pose(poses[i])) for i in (0,1)])
        tracking=np.max(np.linalg.norm(m[:,:2]-self.goals()[:,:2],axis=1))
        advance=self.blocked_since is None and tracking<.025 and max(abs(yaw_error))<np.deg2rad(4) and min(c)>=8
        if self.phase=="g5_translate":
            end=self.waypoints[self.leg]; d=end-self.leg_start; length=np.linalg.norm(d)
            if advance: self.progress=min(length,self.progress+self.speed/20.)
            self.offset=self.leg_start+d*self.progress/length
            if self.stable.update(self.progress>=length-1e-8 and self.valid(obs,m,c)):
                self.leg+=1; self.leg_start=end.copy(); self.progress=0.
                self.change("g6_rotate" if self.leg==len(self.waypoints) else "g5_translate")
            elif self.n>int(20*(length/self.speed+15)):
                self.fail("Translation waypoint stalled"); return a
        elif self.phase=="g6_rotate":
            if advance: self.theta=np.sign(self.target_theta)*min(abs(self.target_theta),abs(self.theta)+self.omega/20.)
            if self.stable.update(abs(self.theta-self.target_theta)<1e-8 and self.valid(obs,m,c)):
                self.change("g6_hold"); self.stable=Stable(60)
            elif self.n>int(20*(abs(self.target_theta)/self.omega+25)):
                self.fail("Rotation stalled"); return a
        elif self.phase=="g6_hold":
            if self.stable.update(self.valid(obs,m,c)):
                self.change("success"); return a
            if self.n>160:
                self.fail("Could not sustain final rotated formation"); return a
        goals=self.goals()
        for i in (0,1):
            r=rotation_wxyz(poses[i,3:])
            dyaw=wrap_angle(self.yaw0[i]+self.theta-yaw_from_pose(poses[i]))
            desired_offset=rot(dyaw)@(r@local[i])[:2]
            base_goal=goals[i,:2]-desired_offset
            base_e=r.T@np.r_[base_goal-poses[i,:2],0.]
            tip_e=r.T@(goals[i]-m[i])
            a[i,:2]=np.clip(3.5*(.65*base_e[:2]+.35*tip_e[:2]),-.12,.12)
            a[i,2]=np.clip(1.2*dyaw,-.085,.085)
            pending=ctl[i,0]-self.ctl0[i,0]-(local[i,2]-self.local0[i,2])
            a[i,3]=bounded_position(tip_e[2],pending,1.54,.06,4.)
        if not self.record_collision(obs,a):
            first=self.last_collision
            # Refresh the latest public frame; do not erase confirmed or
            # still-recent obstacles just because they are now occluded.
            if self.last_map!=self.total: self.refresh(obs)
            if not self.record_collision(obs,a):
                evidence=self.last_collision.get("point_evidence",[])
                # Only unconfirmed, non-current returns can be waited out.
                # Current evidence, persistent evidence and partner overlap
                # remain hard stops. Freeze shared reference during the wait.
                stale_only=bool(evidence) and self.last_collision["point_count"]<=len(evidence) and all(
                    not x["persistent"] and x["age_steps"]>0 for x in evidence)
                if self.blocked_since is None:
                    self.blocked_since=self.total
                    self.sweep_rechecks.append(dict(step=self.total,initial=first,
                        refreshed=self.last_collision,waiting=stale_only))
                if stale_only and self.total-self.blocked_since<=self.memory.ttl+5:
                    return np.zeros_like(a)
                # Only a predicted environmental conflict can trigger a
                # detour. Never retry current contact, inter-robot overlap,
                # or the approach/dressing controllers sharing this class.
                hit=self.last_collision
                if (self.turn_active and self.phase in ("g5_translate","g6_rotate")
                    and hit["fraction"]>0 and "partner_component" not in hit
                    and self.replans<2):
                    self.replans+=1
                    self.result.setdefault("replans",[]).append(dict(
                        step=self.total,phase=self.phase,initial=first,refreshed=hit,
                        old_center_world_xy=self.turn_center.tolist(),
                        rotation_deg=float(np.degrees(self.theta))))
                    self.blocked_since=None
                    self.change("turn_replan")
                    return np.zeros_like(a)
                self.blocked_sweep(m,c); return np.zeros_like(a)
            self.sweep_rechecks.append(dict(step=self.total,initial=first,cleared_on_refresh=True))
        if self.blocked_since is not None:
            self.sweep_rechecks.append(dict(step=self.total,waited_steps=self.total-self.blocked_since,cleared=True))
            self.blocked_since=None
        return a

    def save_debug_map(self,obs,path):
        if self.plan_blocked is None: return
        g=self.plan_grid or self.grid
        im=np.full((g.n,g.n,3),[44,44,44],np.uint8)
        im[g.seen]=[90,90,90]
        im[self.plan_blocked]=[160,55,55]
        if len(self.turn_masks)==2:
            feasible=~self.plan_blocked & (~self.turn_masks[0]|~self.turn_masks[1])
            im[feasible]=[35,100,75]
        def mark(x,color,r=1):
            u,v=g.cell(x)
            im[max(0,u-r):min(g.n,u+r+1),max(0,v-r):min(g.n,v+r+1)]=color
        mark(self.center,[255,255,255],2)
        if hasattr(self,"waypoints"):
            prev=getattr(self,"plan_start",self.center)
            for d in self.waypoints:
                end=self.center+d
                for xy in np.linspace(prev,end,max(2,int(np.linalg.norm(end-prev)/.02)+1)):
                    mark(xy,[80,200,255],0)
                prev=end
            mark(self.turn_center,[255,220,30],3)
        if self.result.get("human_hint_world_xy") is not None:
            mark(self.result["human_hint_world_xy"],[255,120,220],2)
        mark(np.mean(self.measure(obs)[0][:,:2],axis=0),[255,255,255],1)
        image=np.ascontiguousarray(im.transpose(1,0,2)[::-1])
        with open(path,"wb") as f:
            f.write(("P6\n%d %d\n255\n"%(g.n,g.n)).encode())
            f.write(image.tobytes())

    def diagnostics(self,obs):
        out=dict(self.result,phase=self.phase,steps=self.total,transitions=self.history,
            last_collision=self.last_collision,geometry_warning_frames=self.mask.warning_frames,
            reference_rotation_deg=float(np.degrees(self.theta)),leg_index=self.leg,
            obstacle_memory=dict(recent_unconfirmed=int((~self.persistent).sum()),
                persistent=int(self.persistent.sum()),expired=self.memory.expired,promoted=self.memory.promoted,
                ttl_steps=self.memory.ttl,confirmation_span_steps=self.memory.confirm_span,
                min_distinct_views=self.memory.min_views),sweep_rechecks=self.sweep_rechecks)
        if self.m0 is not None:
            m,_,c=self.measure(obs)
            out.update(midpoints_world_m=m.tolist(),near_blue_points=c,
                actual_center_world_xy=m[:,:2].mean(axis=0).tolist(),
                reference_center_world_xy=(self.center+self.offset).tolist(),
                actual_rotation_deg=float(np.degrees(wrap_angle(np.arctan2(*(m[1,:2]-m[0,:2])[::-1])-np.arctan2(*(self.m0[1,:2]-self.m0[0,:2])[::-1])))),
                span_m=float(np.linalg.norm(m[1,:2]-m[0,:2])),tracking_error_m=np.linalg.norm(m-self.goals(),axis=1).tolist())
        return out

def make_controller(params):
    return FormationTurn(params)
