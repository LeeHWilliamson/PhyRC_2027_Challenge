"""G9a: rotate wrists toward human with base pose stabilization.
Wrist motion is not proof of aperture rotation. Public observations only.
"""
import numpy as np
from controller import Stable, bounded_position
from geometry import inside_box, rotation_wxyz, wrap_angle, yaw_from_pose
from formation_turn import FormationTurn, footprint
from occupancy_nav import Grid
from approach_mapping import ClearingObstacleMemory, shaded_fabric_mask
from garment_opening import inspect_opening
from robot_mask_model import RobotMaskModel, ANCHORS

def roll_directions(model,obs,toward):
    """Positive joint rotation axis from finite difference of grasp FK."""
    axes=[]; signs=[]
    for i in (0,1):
        q=np.asarray(obs["joint_position"][i],float).copy()
        link=model.anchors[ANCHORS[0]]
        a=model.transforms(q)[link][:3,:3]
        q[10]+=.001
        b=model.transforms(q)[link][:3,:3]
        d=b@a.T
        axis=np.array([d[2,1]-d[1,2],d[0,2]-d[2,0],d[1,0]-d[0,1]])
        axis=rotation_wxyz(obs["base_pose_world"][i,3:])@axis
        axis/=max(np.linalg.norm(axis),1e-12)
        effect=float(np.cross(axis,[0.,0.,1.])@toward)
        if abs(effect)<1e-8: raise ValueError("Wrist roll direction indeterminate")
        axes.append(axis.tolist()); signs.append(float(np.sign(effect)))
    return np.asarray(signs),axes

class OpeningRoll(FormationTurn):
    def __init__(self,params):
        super().__init__(params)
        self.hand_report=params["hand_reference"]
        self.rim_model=RobotMaskModel.load(params["robot_mask_model_path"],.025)
        self.request=params.get("opening_roll_deg","max")
        self.roll_limits=np.asarray(params["wrist_roll_limits_deg"],float)
        if self.roll_limits.shape!=(2,) or not np.isfinite(self.roll_limits).all() or self.roll_limits[0]>=self.roll_limits[1]:
            raise ValueError("Expected published wrist roll lower/upper limits in degrees")
        self.roll_limits=np.deg2rad(self.roll_limits)
        self.limit=0.
    def reset(self):
        super().reset()
        self.memory=ClearingObstacleMemory()
        self.milestones=[]; self.reference=0.; self.index=1
        self.yaw0=None
        self.roll_window=[]; self.convergence={}
    def refresh(self,obs):
        super().refresh(obs)
        self.memory.contradict(obs,self.matrix,self.hfov,self.total,self.grid.obstacle_points)
        self.points,self.sources,self.source_steps,self.persistent,self.memory_rows=self.memory.arrays()
    def sweep(self,obs,rolls,margin=.012,base_action=None):
        # Measured base pose, exact static articulated FK at sampled roll angles.
        q=np.asarray(obs["joint_position"],float)
        poses=np.asarray(obs["base_pose_world"],float)
        for j,values in enumerate(rolls):
            future=dict(obs); future["joint_position"]=q.copy()
            if base_action is not None:
                dt=.15*j/max(1,len(rolls)-1)
                future["base_pose_world"]=poses.copy()
                for i in (0,1):
                    p=poses[i]; d=base_action[i,2]*2.86*dt
                    future["base_pose_world"][i,:3]+=rotation_wxyz(p[3:])@np.r_[base_action[i,:2]*.616*dt,0.]
                    w,x,y,z=p[3:]; c,h=np.cos(d/2),np.sin(d/2)
                    future["base_pose_world"][i,3:]=[c*w-h*z,c*x-h*y,c*y+h*x,c*z+h*w]
            future["joint_position"][:,10]=values
            parts=footprint(self.physical,future)
            boxes=[]
            for i,row in enumerate(parts):
                bb=[]
                for name,v in row:
                    lo,hi=v.min(0),v.max(0)
                    if name in ("base","column","head"):
                        rad=.18 if name=="column" else .22
                        c=v[:,:2].mean(0); lo[:2]=c-rad; hi[:2]=c+rad
                    hit=inside_box(self.points,lo-margin,hi+margin)
                    if np.any(hit):
                        self.last_collision=dict(robot=i,component=name,step=self.total,
                            roll_deg=np.degrees(values).tolist(),points_world_m=self.points[hit][:30].tolist(),
                            sources=self.sources[hit][:30].tolist(),
                            observation_steps=self.source_steps[hit][:30].tolist())
                        return False
                    bb.append((name,lo,hi))
                boxes.append(bb)
            for name,lo,hi in boxes[0]:
                for other,l,h in boxes[1]:
                    if np.all(hi+.005>=l) and np.all(h+.005>=lo):
                        self.last_collision=dict(step=self.total,component=name,partner_component=other)
                        return False
        return True
    def initialize(self,obs):
        m,local,c=self.measure(obs)
        if min(c)<8: self.result["initial_low_cloth_evidence"]=list(map(int,c))
        if not np.all(obs["gripper_close_command"]):
            self.fail("Missing bilateral cloth evidence"); return
        self.m0=m.copy(); self.center=m[:,:2].mean(0); self.span=float(np.linalg.norm(m[1,:2]-m[0,:2]))
        self.pose0=np.asarray(obs["base_pose_world"],float).copy()
        self.ctl0=np.asarray(obs["controller_target"],float).copy()
        self.q0=np.asarray(obs["joint_position"],float).copy()
        self.gap0=np.asarray(obs["fingertip_origin_distance"],float).reshape(2)
        if self.hand_report.get("status")!="provisional":
            self.fail("Missing provisional human reference"); return
        toward=np.asarray(self.hand_report["hand_midpoint_world_m"])-m.mean(0); toward[2]=0
        toward/=max(np.linalg.norm(toward),1e-12)
        self.yaw0=np.array([yaw_from_pose(p) for p in self.pose0])
        try: self.signs,axes=roll_directions(self.physical,obs,toward)
        except ValueError as e:
            self.signs=np.zeros(2)
            self.result["completion_advisory"]=str(e); self.change("success"); return
        self.yaw0=np.array([yaw_from_pose(p) for p in self.pose0])
        # Use the shared available roll, leaving a small tracking margin at the limit.
        available=np.where(self.signs>0,self.roll_limits[1]-self.q0[:,10],self.q0[:,10]-self.roll_limits[0])
        if np.any(available<0):
            self.result["completion_advisory"]="Measured roll outside supplied static limits; no further roll"
            self.change("success"); return
        cap=float(np.degrees(min(available)))-2.
        self.limit=cap if self.request=="max" else min(float(self.request),cap)
        if not np.isfinite(self.limit): self.fail("Invalid available wrist roll"); return
        if self.limit<3.:
            self.result["completion_advisory"]="Insufficient available wrist roll; retain attained posture"
            self.change("success"); return
        self.targets=list(np.arange(15.,self.limit,15.))+[self.limit]
        samples=np.linspace(0,self.limit,int(np.ceil(self.limit/3))+1)
        self.result.update(roll_limit_deg=self.limit,available_roll_deg=np.degrees(available).tolist(),
            wrist_roll_limits_deg=np.degrees(self.roll_limits).tolist(),milestone_targets_deg=[float(x) for x in self.targets])
        self.result.update(roll_signs=self.signs.tolist(),positive_roll_axes_world=axes,
            toward_human_world=toward.tolist(),initial_roll_deg=np.degrees(self.q0[:,10]).tolist())
        self.grid=Grid(self.center,res=.05,half=3.,local_height_aware=True)
        self.grid.robot_geometry=self.mask; self.grid.fabric_mask_fn=shaded_fabric_mask
        self.refresh(obs)
        if self.mask.runtime_hold: self.fail("Initial FK mismatch"); return
        # Preflight the complete planned arc, including roll-induced tip drift.
        anchor=[self.physical.anchors[a] for a in ANCHORS[1:]]
        predicted=[]
        for angle in samples:
            tips=[]
            for i in (0,1):
                q=self.q0[i].copy(); q[10]+=self.signs[i]*np.deg2rad(angle)
                fk=self.physical.transforms(q); orig=self.physical.transforms(self.q0[i])
                delta=np.mean([fk[a][:3,3]-orig[a][:3,3] for a in anchor],axis=0)
                tips.append(m[i]+rotation_wxyz(self.pose0[i,3:])@delta)
            predicted.append(dict(angle_deg=float(angle),tip_drift_m=np.linalg.norm(np.asarray(tips)-m,axis=1).tolist(),
                span_m=float(np.linalg.norm(np.asarray(tips)[1,:2]-np.asarray(tips)[0,:2]))))
        self.result["predicted_geometry"]=predicted
        if max(max(x["tip_drift_m"]) for x in predicted)>.035:
            self.result["predicted_tip_drift_advisory"]=True
        if not self.sweep(obs,[self.q0[:,10]+self.signs*np.deg2rad(x) for x in samples],.02):
            self.result["preflight_obstruction_advisory"]=self.last_collision
            # Live sweep still vetoes every blocked command.
        self.record_milestone(obs,0)
        self.change("roll_%03d"%round(self.targets[0]))
    def base_diagnostics(self,obs):
        p=np.asarray(obs["base_pose_world"],float)
        d=p[:,:3]-self.pose0[:,:3]
        yaw=np.array([wrap_angle(yaw_from_pose(p[i])-self.yaw0[i]) for i in (0,1)])
        return dict(base_displacement_world_m=d.tolist(),base_displacement_m=np.linalg.norm(d,axis=1).tolist(),
            base_yaw_drift_deg=np.degrees(yaw).tolist(),base_separation_m=float(np.linalg.norm(p[1,:2]-p[0,:2])))
    def base_hold(self,obs):
        p=np.asarray(obs["base_pose_world"],float)
        a=np.zeros((2,3),np.float32)
        for i in (0,1):
            e=rotation_wxyz(p[i,3:]).T@np.r_[self.pose0[i,:2]-p[i,:2],0.]
            a[i,:2]=np.clip(3.5*e[:2],-.04,.04)
            a[i,2]=np.clip(1.2*wrap_angle(self.yaw0[i]-yaw_from_pose(p[i])),-.025,.025)
        return a
    def record_milestone(self,obs,angle):
        rim,_=inspect_opening(obs,self.matrix,self.hfov,self.rim_model)
        m,_,c=self.measure(obs)
        self.milestones.append(dict(angle_deg=angle,step=self.total,
            measured_roll_change_deg=np.degrees(np.asarray(obs["joint_position"])[:,10]-self.q0[:,10]).tolist(),
            tip_drift_m=np.linalg.norm(m-self.m0,axis=1).tolist(),near_blue_points=c,rim=rim,**self.base_diagnostics(obs)))
    def guard_roll(self,obs,settled=False):
        m,_,c=self.measure(obs); ctl=np.asarray(obs["controller_target"],float)
        pose=np.asarray(obs["base_pose_world"],float)
        q=np.asarray(obs["joint_position"],float)
        gap=np.asarray(obs["fingertip_origin_distance"],float).reshape(2)
        checks=[
            (not np.all(obs["gripper_close_command"]),"Grip intent lost"),
            (min(c)<8 if settled else self.loss.update(min(c)<8),"Bilateral visual evidence lost"),
            (np.max(np.linalg.norm(m-self.m0,axis=1))>.045,"Fingertip displacement"),
            (abs(np.linalg.norm(m[1,:2]-m[0,:2])-self.span)>.025,"Span drift"),
            (np.max(abs(gap-self.gap0))>.025,"Finger gap drift"),
            (np.max(np.linalg.norm(pose[:,:3]-self.pose0[:,:3],axis=1))>.02,"Base displacement"),
            (max(abs(wrap_angle(yaw_from_pose(pose[i])-self.yaw0[i])) for i in (0,1))>np.deg2rad(3),"Base yaw drift"),
            (np.max(abs(ctl[:,0:4]-self.ctl0[:,0:4]))>.02,"Nonroll target drift"),
            (np.max(abs(wrap_angle(ctl[:,4]-q[:,10])))>np.deg2rad(15),"Roll tracking lag")]
        for bad,reason in checks:
            if bad:
                if reason=="Grip intent lost": self.fail(reason); return False
                d=self.result.setdefault("guard_advisories",{})
                d[reason]=d.get(reason,0)+1
        return True
    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success" and self.yaw0 is not None: self.guard_roll(obs,settled=True)
        return self.phase if self.phase in ("success","failure") else "running"
    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        if not self.guard_roll(obs): return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold: self.fail("Runtime FK mismatch"); return a
        q=np.asarray(obs["joint_position"],float)[:,10]
        ctl=np.asarray(obs["controller_target"],float)[:,4]
        target=np.deg2rad(self.targets[self.index-1])
        actual=self.signs*(q-self.q0[:,10])
        if max(abs(actual-self.reference))<np.deg2rad(3):
            self.reference=min(target,self.reference+np.deg2rad(.4))
        desired=self.q0[:,10]+self.signs*self.reference
        a[:,:3]=self.base_hold(obs)
        for i in (0,1):
            a[i,7]=bounded_position(desired[i]-q[i],ctl[i]-q[i],5.5,.07,4.)
        if not self.sweep(obs,[q, q+a[:,7]*5.5*.075,q+a[:,7]*5.5*.15],base_action=a):
            self.refresh(obs)
            if not self.sweep(obs,[q,q+a[:,7]*5.5*.075,q+a[:,7]*5.5*.15],base_action=a):
                self.result["completion_advisory"]="Wrist sweep blocked; retain attained roll"
                self.change("success"); return np.zeros_like(a)
        self.roll_window.append(actual.copy())
        self.roll_window=self.roll_window[-10:]
        variation=np.ptp(np.asarray(self.roll_window),axis=0)
        reference_ready=bool(abs(self.reference-target)<1e-8)
        position_ready=bool(max(abs(actual-target))<np.deg2rad(2))
        window_ready=len(self.roll_window)==10 and bool(max(variation)<np.deg2rad(.5))
        stable=reference_ready and position_ready and window_ready
        self.convergence=dict(reference_deg=float(np.degrees(self.reference)),
            milestone_target_deg=float(np.degrees(target)),measured_roll_deg=np.degrees(q).tolist(),
            controller_target_deg=np.degrees(ctl).tolist(),
            signed_progress_deg=np.degrees(actual).tolist(),
            tracking_error_deg=np.degrees(actual-target).tolist(),
            window_variation_deg=np.degrees(variation).tolist(),
            window_samples=len(self.roll_window),reference_ready=reference_ready,
            position_ready=position_ready,window_ready=window_ready)
        if self.phase.startswith("roll_") and self.stable.update(stable):
            self.change("hold_%03d"%round(self.targets[self.index-1]))
        if self.phase.startswith("hold_") and self.n>=30 and stable:
            self.record_milestone(obs,float(self.targets[self.index-1]))
            if self.index>=len(self.targets):
                self.change("success"); return np.zeros_like(a)
            self.index+=1; self.roll_window=[]; self.change("roll_%03d"%round(self.targets[self.index-1]))
        # While holding, avoid repeatedly resetting the phase/milestone.
        if self.n>400:
            self.result["completion_advisory"]="Roll increment stalled; retain attained roll"
            self.change("success"); return np.zeros_like(a)
        return a
    def diagnostics(self,obs):
        out=dict(self.result,phase=self.phase,steps=self.total,transitions=self.history,
            milestones=self.milestones,last_collision=self.last_collision,geometry_warning_frames=self.mask.warning_frames,
            convergence=dict(self.convergence,stable_count=self.stable.count),
            measured_roll_deg=np.degrees(np.asarray(obs["joint_position"])[:,10]).tolist(),
            controller_roll_target_deg=np.degrees(np.asarray(obs["controller_target"])[:,4]).tolist())
        if self.m0 is not None:
            m,_,c=self.measure(obs)
            out.update(near_blue_points=c,tip_drift_m=np.linalg.norm(m-self.m0,axis=1).tolist(),
                span_m=float(np.linalg.norm(m[1,:2]-m[0,:2])))
            if self.yaw0 is not None: out.update(self.base_diagnostics(obs))
        return out

def make_controller(params):
    return OpeningRoll(params)
