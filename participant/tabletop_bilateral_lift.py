"""G4: lift a table-supported bilateral grasp, level, optionally expand.
All geometry and feedback derive from public observations and robot geometry.
Visible cloth clearance is a proxy, not proof of complete suspension.
"""
import numpy as np
from controller import Stable, bounded_position
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle
from pickup_policy import cloud
from occupancy_nav import Grid
from robot_mask_model import RobotMaskModel

class BilateralLift:
    def __init__(self,params):
        self.matrix=np.asarray(params["head_base_from_optical"],float)
        self.hfov=float(params.get("horizontal_fov_deg",70.))
        self.model=RobotMaskModel.load(params["robot_mask_model_path"],.025)
        self.physical=RobotMaskModel.load(params["robot_mask_model_path"],0.)
        self.lift=float(params.get("g4_lift_m",.42))
        self.max_lift=float(params.get("g4_max_lift_m",.55))
        self.expansion=float(params.get("g4_expand_m",.03)) if params.get("g4_expand_enabled",True) else 0.
        self.clearance=float(params.get("g4_visible_clearance_m",.04))
        if not (.15<=self.lift<=self.max_lift<=.55 and 0<=self.expansion<=.08 and .02<=self.clearance<=.10):
            raise ValueError("Invalid G4 lift, expansion or clearance")
        self.reset()

    def reset(self):
        self.phase="init"; self.n=0; self.total=0
        self.result={}; self.transitions=[]; self.history=[]
        self.stable=Stable(10); self.loss=[Stable(20),Stable(20)]
        self.model.reset_monitor(); self.last_sweep=None; self.map_step=-100
        self.m0=None; self.robot=None; self.expansion_progress=0.
        self.clearance_loss=Stable(20)

    def change(self,phase):
        self.phase=phase; self.n=0; self.stable=Stable(60 if phase=="g4_hold" else 10)
        self.transitions.append(dict(step=self.total,phase=phase))

    def fail(self,reason):
        self.result.update(reason=reason,failed_phase=self.phase)
        self.change("failure")

    def measure(self,obs):
        poses=np.asarray(obs["base_pose_world"],float)
        local=np.asarray(obs["fingertip_position_base"],float).mean(axis=1)
        m=np.array([local[i]@rotation_wxyz(poses[i,3:]).T+poses[i,:3] for i in (0,1)])
        p=np.concatenate([cloud(obs,i,self.matrix) for i in (0,1)])
        return m,local,p

    def evidence(self,obs,m,p):
        near=[int(np.count_nonzero((np.linalg.norm(p[:,:2]-x[:2],axis=1)<.12)&
                       (abs(p[:,2]-x[2])<.10))) for x in m]
        q=np.quantile(p[:,2],[.02,.25,.5,.98]).tolist() if len(p) else None
        return dict(near_blue_points=near,visible_blue_points=len(p),height_quantiles_m=q,
            visible_clearance_m=None if q is None else float(q[0]-self.table_z),
            low_fraction=float(np.mean(p[:,2]<self.table_z+self.clearance)) if len(p) else 1.,
            visible_hanging_depth_m=None if q is None else float(min(m[:,2])-q[0]),
            gap_m=np.asarray(obs["fingertip_origin_distance"]).reshape(2).tolist())

    def retained(self,e):
        return min(e["near_blue_points"])>=8

    def clear_cloth(self,e):
        return (e["visible_blue_points"]>=100 and e["visible_clearance_m"] is not None
                and e["visible_clearance_m"]>=self.clearance and e["low_fraction"]<=.02
                and e["visible_hanging_depth_m"]>=.15)

    def refresh(self,obs):
        self.transforms=self.model.prepare(obs,runtime=True)
        self.grid.observe(obs,self.matrix,self.hfov,self.transforms)
        self.map_step=self.total

    def initialize(self,obs):
        if not np.all(obs["gripper_close_command"]):
            self.fail("Expected two closed grippers"); return
        m,local,p=self.measure(obs)
        if len(p)<100 or np.linalg.norm(m[1,:2]-m[0,:2])<.18:
            self.fail("Insufficient bilateral cloth or grasp separation"); return
        self.pose0=np.asarray(obs["base_pose_world"],float).copy()
        self.ctl0=np.asarray(obs["controller_target"],float).copy()
        self.local0=local.copy()
        self.grid=Grid(self.pose0[:,:2].mean(axis=0),half=3.,local_height_aware=True)
        self.grid.robot_geometry=self.model
        self.refresh(obs)
        # Find exposed horizontal support within the observed garment footprint
        # (plus margin); never read a table pose from the environment.
        low=float(np.quantile(p[:,2],.25))
        q=self.grid.obstacle_points
        lo=p[:,:2].min(axis=0)-.15; hi=p[:,:2].max(axis=0)+.15
        q=q[np.all((q[:,:2]>=lo)&(q[:,:2]<=hi),axis=1)&
            (q[:,2]>low-.11)&(q[:,2]<low+.008)]
        if len(q)<30:
            self.fail("Insufficient observed exposed tabletop"); return
        bins=np.arange(low-.115,low+.016,.005)
        hist,_=np.histogram(q[:,2],bins)
        k=int(np.argmax(hist)); z=(bins[k]+bins[k+1])/2
        plane=q[abs(q[:,2]-z)<.0075]
        if len(plane)<30 or min(np.ptp(plane[:,:2],axis=0))<.025:
            self.fail("No supported tabletop height estimate"); return
        self.table_z=float(np.median(plane[:,2]))
        e=self.evidence(obs,m,p)
        if not self.retained(e):
            self.result["grasp_warnings"]=[dict(reason="Weak initial lift evidence",evidence=e)]
        self.m0=m.copy()
        self.span0=float(np.linalg.norm(m[1,:2]-m[0,:2]))
        self.axis=(m[1,:2]-m[0,:2])/self.span0
        self.center=m[:,:2].mean(axis=0)
        self.lift_progress=0.
        self.lift_goal=self.lift
        self.goals=m.copy()
        self.level_z=None
        self.result.update(initial_midpoints_world_m=m.tolist(),initial_span_m=self.span0,
            initial_evidence=e,table_surface_m=self.table_z,table_plane_points=len(plane),
            requested_lift_m=self.lift,max_lift_m=self.max_lift,
            requested_expansion_m=self.expansion,visible_clearance_threshold_m=self.clearance)
        self.change("g4_lift")

    def check_follow(self,m,e):
        # Let the existing lift ramp separate the moving observation windows
        # from tabletop fabric. Count consecutive misses independently per side.
        rise=m[:,2]-self.m0[:,2]
        if self.phase=="g4_lift" and min(rise)<.060:
            return True
        misses=[counter.update(n<8) for counter,n in zip(self.loss,e["near_blue_points"])]
        if any(misses):
            self.result["retention_loss"]=dict(step=self.total,rise_m=rise.tolist(),
                robots=[i for i,bad in enumerate(misses) if bad],evidence=e,
                consecutive_misses=[counter.count for counter in self.loss])
            self.fail("Fabric absent near gripper for 20 frames after lift began (slip or occlusion)")
            return False
        return True

    def pending(self,obs,local):
        return np.asarray(obs["controller_target"],float)[:,0]-self.ctl0[:,0]-(local[:,2]-self.local0[:,2])

    def valid(self,obs,m,local,e):
        # Precise span convergence is meaningful only when XY is controlled.
        # During leveling (and expansion-disabled hold), preserve the existing
        # 25 mm individual XY tolerance and independent hard span guard.
        strict_span=self.expansion>0 and self.phase in ("g4_expand","g4_hold","success")
        span_error=abs(np.linalg.norm(m[1,:2]-m[0,:2])-np.linalg.norm(self.goals[1,:2]-self.goals[0,:2]))
        return (np.all(obs["gripper_close_command"]) and self.retained(e) and self.clear_cloth(e)
                and np.max(abs(m[:,2]-self.goals[:,2]))<.015
                and np.max(np.linalg.norm(m[:,:2]-self.goals[:,:2],axis=1))<.025
                and (not strict_span or span_error<.008)
                and abs(m[1,2]-m[0,2])<.02
                and np.max(abs(self.pending(obs,local)))<.015
                and np.max(np.linalg.norm(obs["base_twist_world"][:,:3],axis=1))<.025)

    def guards(self,obs,m,local,e):
        poses=np.asarray(obs["base_pose_world"],float)
        ctl=np.asarray(obs["controller_target"],float)
        travel=np.linalg.norm(poses[:,:2]-self.pose0[:,:2],axis=1)
        span=float(np.linalg.norm(m[1,:2]-m[0,:2]))
        limit=.035 if self.phase in ("g4_lift","g4_level") else self.expansion/2+.045
        checks=[
            (not np.all(obs["gripper_close_command"]),"Closure intent lost"),
            (np.max(abs(ctl[:,1:6]-self.ctl0[:,1:6]))>.02,"Arm, wrist or gripper target drift"),
            (max(travel)>limit,"Base travel limit"),
            (np.max(abs(poses[:,2]-self.pose0[:,2]))>.018 or any(rotation_wxyz(x[3:])[2,2]<.995 for x in poses),"Base elevation or tilt"),
            (max(abs(wrap_angle(yaw_from_pose(poses[i])-yaw_from_pose(self.pose0[i]))) for i in (0,1))>np.deg2rad(4),"Base yaw drift"),
            (np.linalg.norm(poses[1,:2]-poses[0,:2])<.52,"Base separation"),
            (span<self.span0-.035 or span>self.span0+self.expansion+.035,"Horizontal span guard"),
            (abs((m[1,2]-m[0,2])-(self.goals[1,2]-self.goals[0,2]))>.035,"Differential lift tracking"),
            (np.max(abs(self.pending(obs,local)))>.035,"Lift tracking lag"),
            (max(m[:,2]-self.m0[:,2])>self.max_lift+abs(self.m0[1,2]-self.m0[0,2])+.025,"Lift travel limit"),
            (np.max(abs(np.asarray(e["gap_m"])-np.asarray(self.result["initial_evidence"]["gap_m"])))>.025,"Gripper separation changed")]
        for bad,why in checks:
            if bad:
                self.fail(why); return False
        return True

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success":
            m,local,p=self.measure(obs); e=self.evidence(obs,m,p)
            if not self.guards(obs,m,local,e) or not self.valid(obs,m,local,e):
                if self.phase!="failure": self.fail("Bilateral clearance or retention lost during settling")
        return self.phase if self.phase in ("success","failure") else "running"

    def sweep(self,obs,a):
        """Short predictive robot/obstacle checks, excluding target fabric.
        World AABBs for partner checks; link-local boxes for depth checks.
        No guarantee about unobserved obstacles or cloth snagging.
        """
        if not np.any(a[:,:5]): return True
        if self.total-self.map_step>=5: self.refresh(obs)
        poses=np.asarray(obs["base_pose_world"],float)
        rs=[rotation_wxyz(x[3:]) for x in poses]
        points=self.grid.obstacle_points
        locals_=[(points-poses[i,:3])@rs[i] for i in (0,1)]
        qs=np.asarray(obs["joint_position"],float)
        dqs=np.zeros((2,13))
        dqs[:,3]=a[:,3]*1.54*.10
        shifts=np.column_stack((a[:,:2]*.616*.10,np.zeros(2)))
        old=[self.physical.transforms(qs[i]) for i in (0,1)]
        end=[self.physical.transforms(qs[i]+dqs[i]) for i in (0,1)]
        moving=[[np.linalg.norm(shifts[i])>1e-8 or not np.allclose(old[i][link],end[i][link],atol=1e-7)
                 for link,_,_,_ in self.physical.boxes] for i in (0,1)]
        for f in (.5,1.):
            world=[[],[]]
            for i in (0,1):
                ts=self.physical.transforms(qs[i]+f*dqs[i])
                for k,(link,name,lo,hi) in enumerate(self.physical.boxes):
                    t=ts[link]
                    if moving[i][k]:
                        xyz=(locals_[i]-f*shifts[i]-t[:3,3])@t[:3,:3]
                        hit=np.all((xyz>=lo-.006)&(xyz<=hi+.006),axis=1)
                        if np.any(hit):
                            self.last_sweep=dict(step=self.total,phase=self.phase,robot=i,component=name,
                                fraction=f,points_world_m=points[hit][:30].tolist(),
                                observation_step=self.map_step,points_base_m=locals_[i][hit][:30].tolist(),
                                sources=self.grid.obstacle_sources[hit][:30].tolist())
                            return False
                    corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
                    w=(corners@t[:3,:3].T+t[:3,3]+f*shifts[i])@rs[i].T+poses[i,:3]
                    world[i].append((name,w.min(axis=0),w.max(axis=0)))
            lo0,hi0=[np.array([b[k] for b in world[0]]) for k in (1,2)]
            lo1,hi1=[np.array([b[k] for b in world[1]]) for k in (1,2)]
            hit=(np.all(hi0[:,None,:]+.005>=lo1[None,:,:],axis=2)&
                 np.all(hi1[None,:,:]+.005>=lo0[:,None,:],axis=2)&
                 (np.asarray(moving[0])[:,None]|np.asarray(moving[1])[None,:]))
            if np.any(hit):
                k,l=np.argwhere(hit)[0]
                self.last_sweep=dict(step=self.total,phase=self.phase,component=world[0][k][0],
                    partner_component=world[1][l][0],fraction=f)
                return False
        return True

    def start_clearance_recovery(self,e):
        # Only measured low cloth justifies lifting. Missing depth or a
        # collapsed hanging profile does not establish table proximity.
        if (not self.retained(e) or e["visible_blue_points"]<100
                or e["visible_hanging_depth_m"]<.15):
            self.fail("Insufficient garment evidence for clearance recovery")
            return
        # Preserve the leveled formation and cap each side relative to its
        # own starting height, including any extra travel used to level it.
        ceiling=float(min(self.m0[:,2]))+self.max_lift
        target=min(self.level_z+.04,ceiling)
        if target<=self.level_z+1e-8:
            self.result["clearance_limit_evidence"]=e
            self.fail("Visible clearance lost at bounded lift limit")
            return
        if self.phase!="g4_recover":
            self.resume_phase=self.phase
        self.result.setdefault("clearance_recoveries",[]).append(dict(
            step=self.total,resume_phase=self.resume_phase,evidence=e,
            expansion_progress_m=self.expansion_progress,
            rise_m=target-self.level_z,target_z_m=target))
        self.level_z=target
        self.clearance_loss=Stable(20)
        self.change("g4_recover")

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        m,local,p=self.measure(obs); e=self.evidence(obs,m,p)
        if not self.guards(obs,m,local,e): return a
        if not self.check_follow(m,e): return a
        if self.n>600 or self.total>1600:
            self.fail("G4 convergence budget exhausted"); return a
        pending=self.pending(obs,local)
        if self.total%10==0:
            self.history.append(dict(step=self.total,phase=self.phase,midpoints=m.tolist(),
                goals=self.goals.tolist(),pending_lift_m=pending.tolist(),**e))
        if self.phase in ("g4_expand","g4_hold"):
            if self.clearance_loss.update(not self.clear_cloth(e)):
                self.start_clearance_recovery(e)
                return a
            if not self.clear_cloth(e):
                self.stable.update(False)
                return a
        if self.phase=="g4_recover":
            # No XY commands until both sides track the raised target and
            # clearance is verified. Use the initial lift's ramp and sweep.
            if not self.retained(e):
                self.stable.update(False)
                return a
            if np.max(abs(m[:,2]-self.goals[:,2]))<.018:
                self.goals[:,2]=np.minimum(self.level_z,self.goals[:,2]+.025/20.)
            arrived=(min(self.goals[:,2])>=self.level_z-1e-8
                     and np.max(abs(m[:,2]-self.goals[:,2]))<.012
                     and np.max(abs(pending))<.012)
            if self.stable.update(arrived):
                attempt=self.result["clearance_recoveries"][-1]
                attempt.update(end_step=self.total,after=e,clear=self.clear_cloth(e))
                if attempt["clear"]:
                    self.change(self.resume_phase)
                else:
                    self.start_clearance_recovery(e)
                return a
        elif self.phase=="g4_lift":
            # Shared ramp: both grippers rise the same measured distance.
            if np.max(abs(m[:,2]-self.goals[:,2]))<.018:
                self.lift_progress=min(self.lift_goal,self.lift_progress+.025/20.)
            self.goals[:,2]=self.m0[:,2]+self.lift_progress
            arrived=self.lift_progress>=self.lift_goal-1e-8 and np.max(abs(m[:,2]-self.goals[:,2]))<.012 and np.max(abs(pending))<.012
            if self.stable.update(arrived):
                if self.clear_cloth(e):
                    self.result.update(lifted_evidence=e,actual_lift_m=(m[:,2]-self.m0[:,2]).tolist())
                    self.level_z=float(max(self.goals[:,2]))
                    self.change("g4_level")
                elif self.lift_goal<self.max_lift-1e-8:
                    self.lift_goal=min(self.max_lift,self.lift_goal+.04)
                    self.stable=Stable(10)
                    self.result["extended_lift_goal_m"]=self.lift_goal
                else:
                    self.fail("Visible garment not clear of table at bounded lift limit"); return a
        elif self.phase=="g4_level":
            # Raise only the lower grasp, gradually; preserve horizontal span.
            if np.max(abs(m[:,2]-self.goals[:,2]))<.018:
                self.goals[:,2]=np.minimum(self.level_z,self.goals[:,2]+.015/20.)
            if self.stable.update(np.max(abs(self.goals[:,2]-self.level_z))<1e-8 and self.valid(obs,m,local,e)):
                self.result["leveled_evidence"]=e
                self.result["leveled_span_m"]=float(np.linalg.norm(m[1,:2]-m[0,:2]))
                self.result["leveled_height_difference_m"]=float(abs(m[1,2]-m[0,2]))
                self.change("g4_expand" if self.expansion>0 else "g4_hold")
        elif self.phase=="g4_expand":
            if np.max(np.linalg.norm(m[:,:2]-self.goals[:,:2],axis=1))<.012 and self.retained(e):
                self.expansion_progress=min(self.expansion,self.expansion_progress+.008/20.)
            self.goals[:,:2]=self.m0[:,:2]+np.array([-1.,1.])[:,None]*self.axis*self.expansion_progress/2
            if self.stable.update(self.expansion_progress>=self.expansion-1e-8 and self.valid(obs,m,local,e)):
                self.change("g4_hold")
        elif self.phase=="g4_hold":
            if self.stable.update(self.valid(obs,m,local,e)):
                self.result["final_evidence"]=e
                self.change("success"); return a
        for i in (0,1):
            if self.phase in ("g4_expand","g4_hold") and self.expansion>0:
                err=(self.goals[i]-m[i])@rotation_wxyz(obs["base_pose_world"][i,3:])
                a[i,:2]=np.clip(3*err[:2],-.035,.035)
            a[i,3]=bounded_position(self.goals[i,2]-m[i,2],pending[i],1.54,.035,4.)
        if not self.sweep(obs,a):
            self.refresh(obs)
            if not self.sweep(obs,a):
                self.fail("Observed obstruction in G4 predicted robot sweep"); return np.zeros_like(a)
        # Both grip intents are already closed; zero holds without reissuing.
        return a

    def diagnostics(self,obs):
        d=dict(self.result,phase=self.phase,steps=self.total,transitions=self.transitions,
               history=self.history,last_sweep_rejection=self.last_sweep,
               geometry_warning_frames=self.model.warning_frames)
        if self.m0 is not None:
            m,local,p=self.measure(obs); e=self.evidence(obs,m,p)
            d.update(current_evidence=e,midpoints_world_m=m.tolist(),goals_world_m=self.goals.tolist(),
                horizontal_span_m=float(np.linalg.norm(m[1,:2]-m[0,:2])),
                height_difference_m=float(abs(m[1,2]-m[0,2])),
                lift_tracking_lag_m=self.pending(obs,local).tolist(),
                expansion_progress_m=self.expansion_progress,
                base_travel_m=np.linalg.norm(obs["base_pose_world"][:,:2]-self.pose0[:,:2],axis=1).tolist())
        return d

def make_controller(params):
    return BilateralLift(params)
