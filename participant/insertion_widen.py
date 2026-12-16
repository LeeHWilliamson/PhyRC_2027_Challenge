"""G9b: bounded asymmetric hem alignment. Success means adjustment completed,
not verified aperture or threading. Only public observations and static robot FK."""
import numpy as np
from controller import bounded_position
from geometry import inside_box, rotation_wxyz, yaw_from_pose, wrap_angle
from formation_turn import FormationTurn, footprint
from opening_roll import OpeningRoll
from occupancy_nav import Grid
from approach_mapping import ClearingObstacleMemory, shaded_fabric_mask
from robot_mask_model import RobotMaskModel, ANCHORS
from insertion_alignment import measure_alignment, rank_retractions
from garment_contact import GarmentContact, FINGERS
from dressing_collision import DISTAL, distal_hits

class InsertionWiden(FormationTurn):
    base_hold=OpeningRoll.base_hold
    base_diagnostics=OpeningRoll.base_diagnostics
    def refresh(self,obs):
        super().refresh(obs)
        self.memory.contradict(obs,self.matrix,self.hfov,self.total,self.grid.obstacle_points)
        self.points,self.sources,self.source_steps,self.persistent,self.memory_rows=self.memory.arrays()

    def __init__(self,params):
        super().__init__(params)
        self.cal=params
        self.hands=params["hand_reference"]
        self.rim_model=RobotMaskModel.load(params["robot_mask_model_path"],.025)

    def reset(self):
        super().reset()
        self.memory=ClearingObstacleMemory()
        self.yaw0=None
        self.milestones=[]
        self.reference=np.zeros(2)
        self.target=np.zeros(2)
        self.retry=0
        self.previous_deficit=None
        self.contact_events=[]
        self.contact_count=0
        self.contact_keys=set()

    def initialize(self,obs):
        m,_,c=self.measure(obs)
        if min(c)<8 and getattr(self,"best_effort_dressing",False):
            self.result["initial_low_cloth_evidence"]=list(map(int,c))
        if (min(c)<8 and not getattr(self,"best_effort_dressing",False)) or not np.all(obs["gripper_close_command"]):
            self.fail("Missing bilateral cloth evidence"); return
        self.m0=m.copy()
        self.center=m[:,:2].mean(0)
        self.pose0=np.asarray(obs["base_pose_world"],float).copy()
        self.yaw0=np.array([yaw_from_pose(p) for p in self.pose0])
        self.q0=np.asarray(obs["joint_position"],float).copy()
        self.ctl0=np.asarray(obs["controller_target"],float).copy()
        self.gap0=np.asarray(obs["fingertip_origin_distance"],float).reshape(2)
        self.ext0=self.q0[:,4:8].sum(1)
        self.grid=Grid(self.center,res=.05,half=3.,local_height_aware=True)
        self.grid.robot_geometry=self.mask
        self.grid.fabric_mask_fn=shaded_fabric_mask
        self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Initial FK mismatch"); return
        self.change("assess")

    def tip_fk(self,q,poses):
        out=[]
        for i in (0,1):
            fk=self.physical.transforms(q[i])
            local=np.mean([fk[self.physical.anchors[k]][:3,3] for k in ANCHORS[1:]],axis=0)
            out.append(rotation_wxyz(poses[i,3:])@local+poses[i,:3])
        return np.asarray(out)

    def guard(self,obs,settled=False):
        m,_,c=self.measure(obs)
        q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float)
        poses=np.asarray(obs["base_pose_world"],float)
        gap=np.asarray(obs["fingertip_origin_distance"],float).reshape(2)
        actual=self.ext0-q[:,4:8].sum(1)
        expected=self.m0+self.tip_fk(q,poses)-self.tip_fk(self.q0,self.pose0)
        checks=[
            (not np.all(obs["gripper_close_command"]),"Grip intent lost"),
            (min(c)<8 if settled else self.loss.update(min(c)<8),"Bilateral cloth evidence lost"),
            (np.max(abs(gap-self.gap0))>.025,"Finger gap drift"),
            (np.max(np.linalg.norm(poses[:,:3]-self.pose0[:,:3],axis=1))>.02,"Base displacement"),
            (max(abs(wrap_angle(yaw_from_pose(poses[i])-self.yaw0[i])) for i in (0,1))>np.deg2rad(3),"Base yaw drift"),
            (np.max(abs(ctl[:,[0,2,3,4,5]]-self.ctl0[:,[0,2,3,4,5]]))>.02,"Nonarm target drift"),
            (np.max(np.linalg.norm(m-expected,axis=1))>.035,"Fingertip FK displacement residual"),
            (np.any(actual<-.012) or np.any(actual>.072),"Retraction outside bounded range"),
            (np.max(abs(ctl[:,1]-q[:,4:8].sum(1)))>.025,"Arm tracking lag")]
        for bad,why in checks:
            if bad: self.fail(why); return False
        return True

    def sweep(self,obs,a,*,horizons=None,base_offset=None,prospective=False):
        q0=np.asarray(obs["joint_position"],float)
        poses=np.asarray(obs["base_pose_world"],float).copy()
        if base_offset is not None: poses[:,:2]+=base_offset
        contact=None
        times=horizons if horizons is not None else (np.linspace(0.,.15,7) if getattr(self,"dense_sweep",False) else (0.,.075,.15))
        for dt in times:
            q=q0.copy()
            q[:,4:8]+=a[:,4,None]*1.21*dt/4
            q[:,3]+=a[:,3]*1.54*dt
            q[:,10]+=a[:,7]*5.5*dt
            q[:,8]+=a[:,5]*5.5*dt
            q[:,9]+=a[:,6]*5.5*dt
            if getattr(self,"dense_sweep",False) and not prospective:
                # Existing integrated setpoints may still be moving after zero action.
                ctl=np.asarray(obs["controller_target"],float)
                q[:,3]+=(ctl[:,0]-q0[:,3])*min(1.,dt/.075)
                q[:,10]+=(ctl[:,4]-q0[:,10])*min(1.,dt/.075)
                q[:,8]+=(ctl[:,2]-q0[:,8])*min(1.,dt/.075)
                q[:,9]+=(ctl[:,3]-q0[:,9])*min(1.,dt/.075)
            if np.any(q[:,4:8]<0): return False
            future=dict(obs,joint_position=q,base_pose_world=poses.copy())
            for i in (0,1):
                p=poses[i]; d=a[i,2]*2.86*dt
                future["base_pose_world"][i,:3]+=rotation_wxyz(p[3:])@np.r_[a[i,:2]*.616*dt,0.]
                w,x,y,z=p[3:]; c,h=np.cos(d/2),np.sin(d/2)
                future["base_pose_world"][i,3:]=[c*w-h*z,c*x-h*y,c*y+h*x,c*z+h*w]
            boxes=[]
            for i,row in enumerate(footprint(self.physical,future)):
                bb=[]
                for name,v in row:
                    lo,hi=v.min(0),v.max(0)
                    if name in ("base","column","head"):
                        rad=.18 if name=="column" else .22
                        c=v[:,:2].mean(0); lo[:2]=c-rad; hi[:2]=c+rad
                    hit=inside_box(self.points,lo-.012,hi+.012)
                    if getattr(self,"dressing_collision_enabled",False) and name in DISTAL and np.any(hit):
                        ids=np.flatnonzero(hit)
                        precise=distal_hits(self.points[ids],self.physical,future,i,name)
                        if getattr(self,'diagnose_distal_margin',False) and not prospective:
                            raw=distal_hits(self.points[ids],self.physical,future,i,name,margin=0.)
                            self.distal_margin_only_count+=int(np.count_nonzero(precise & ~raw))
                            if np.any(precise) and len(self.distal_margin_events)<100:
                                self.distal_margin_events.append(dict(step=self.total,robot=i,component=name,horizon_s=float(dt),margin_only=int(np.count_nonzero(precise & ~raw)),unpadded=int(np.count_nonzero(raw)),sources=self.sources[ids[precise]][:20].tolist()))
                        rejected=ids[~precise]
                        hit[rejected]=False
                        if not prospective: self.narrow_phase_rejections+=len(rejected)
                        if not prospective and len(rejected) and len(self.narrow_phase_events)<100:
                            self.narrow_phase_events.append(dict(step=self.total,robot=i,component=name,
                                horizon_s=float(dt),sources=self.sources[rejected][:20].tolist(),
                                points_world_m=self.points[rejected][:20].tolist()))
                    allow_contact=getattr(self,"allow_garment_contact",lambda robot: True)
                    if name in FINGERS and np.any(hit) and allow_contact(i):
                        if contact is None:
                            contact=GarmentContact(obs,self.matrix,self.hfov)
                        for j in np.flatnonzero(hit):
                            row=self.memory_rows[j]
                            evidence=contact.evidence(i,name,self.points[j],row.get("rgb"))
                            if evidence is None: continue
                            hit[j]=False
                            key=(self.total,i,name,tuple(self.sources[j]),int(self.source_steps[j]))
                            if not prospective and key not in self.contact_keys:
                                self.contact_keys.add(key)
                                self.contact_count+=1
                                self.contact_events.append(dict(step=self.total,robot=i,component=name,
                                    point_world_m=self.points[j].tolist(),source=self.sources[j].tolist(),
                                    source_step=int(self.source_steps[j]),rgb=row.get("rgb"),**evidence))
                    advisory=getattr(self,"advisory_hand_hit",None)
                    if advisory is not None and name in DISTAL and np.any(hit):
                        for j in np.flatnonzero(hit):
                            if advisory(i,name,int(j),float(dt),prospective): hit[j]=False
                    if np.any(hit):
                        self.last_collision=dict(step=self.total,robot=i,component=name,horizon_s=dt,
                            points_world_m=self.points[hit][:30].tolist(),sources=self.sources[hit][:30].tolist(),
                            observation_steps=self.source_steps[hit][:30].tolist(),
                            rgb=[self.memory_rows[j].get('rgb') for j in np.flatnonzero(hit)[:30]],
                            persistent=[bool(self.persistent[j]) for j in np.flatnonzero(hit)[:30]],
                            observation_counts=[int(self.memory_rows[j]["count"]) for j in np.flatnonzero(hit)[:30]],
                            age_ticks=[int(self.total-self.source_steps[j]) for j in np.flatnonzero(hit)[:30]],
                            clear_counts=[int(self.memory_rows[j].get("clear_count",0)) for j in np.flatnonzero(hit)[:30]])
                        evidence=getattr(self,"hand_advisory_evidence",None)
                        if evidence is not None:
                            self.last_collision["hand_advisory_rejections"]=[
                                evidence(i,name,int(j)) for j in np.flatnonzero(hit)[:30]]
                        return False
                    bb.append((name,lo,hi))
                boxes.append(bb)
            for name,lo,hi in boxes[0]:
                for other,l,h in boxes[1]:
                    if np.all(hi+.005>=l) and np.all(h+.005>=lo):
                        self.last_collision=dict(step=self.total,component=name,partner_component=other,horizon_s=dt)
                        return False
        return True

    def assess(self,obs):
        try:
            report,_,_,_=measure_alignment(obs,self.cal,self.rim_model,self.hands)
        except ValueError as e:
            self.retry+=1
            self.result["perception_retry_reason"]=str(e)
            if self.retry>=5: self.fail("No reliable hem after bounded retries")
            return
        self.retry=0
        actual=self.ext0-np.asarray(obs["joint_position"],float)[:,4:8].sum(1)
        deficit=sum(s["outer_edge_shortfall_m"] for s in report["sides"])
        self.milestones.append(dict(step=self.total,actual_retraction_m=actual.tolist(),
            alignment=report,**self.base_diagnostics(obs)))
        self.result["remaining_shortfall_m"]=float(deficit)
        if deficit<=.005:
            self.result["completion"]="visible hand-center coverage"
            self.change("success"); return
        if self.previous_deficit is not None and deficit>self.previous_deficit+.01:
            self.result["completion"]="visible alignment worsened; no further stretching"
            self.change("success"); return
        self.previous_deficit=deficit
        # Budget is absolute from stage start, not an extra 6 cm at each assessment.
        remaining=np.maximum(0.,.06-np.maximum(actual,self.reference))
        remaining[remaining<.003]=0.
        candidates,ranked=rank_retractions(obs,self.physical,self.points,report,remaining)
        self.milestones[-1]["ranked_candidates"]=ranked
        if not ranked:
            self.fail("No clear articulated retraction candidate"); return
        best=ranked[0]
        delta=np.asarray(best["retraction_m"],float)
        self.milestones[-1]["selected"]=best
        if max(delta)<.003:
            self.result["completion"]="no beneficial bounded retraction"
            self.change("success"); return
        # Execute only the first proportional <=2 cm increment; reobserve.
        step=delta*min(1.,.02/max(delta))
        self.target=np.minimum(.06,self.reference+step)
        self.change("retract")

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success": self.guard(obs,settled=True)
        return self.phase if self.phase in ("success","failure") else "running"

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        if not self.guard(obs): return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        if self.phase=="assess" and (self.n==1 or self.n%10==0):
            self.assess(obs)
            if self.phase in ("success","failure"): return a
        q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float)
        ext=q[:,4:8].sum(1)
        actual=self.ext0-ext
        if self.phase=="retract" and max(abs(actual-self.reference))<.006:
            self.reference=np.minimum(self.target,self.reference+.001)
        desired=self.ext0-self.reference
        a[:,:3]=self.base_hold(obs)
        for i in (0,1):
            a[i,4]=bounded_position(desired[i]-ext[i],ctl[i,1]-ext[i],1.21,.04,4.)
        if not self.sweep(obs,a):
            self.refresh(obs)
            if not self.sweep(obs,a):
                self.fail("Observed obstruction in combined base/arm sweep"); return np.zeros_like(a)
        ready=bool(max(abs(self.reference-self.target))<1e-7 and max(abs(actual-self.target))<.006
                   and max(abs(ctl[:,1]-desired))<.002)
        if self.phase=="retract" and self.stable.update(ready):
            self.change("hold")
        elif self.phase=="hold" and self.n>=15 and ready:
            self.change("assess")
        elif self.phase in ("retract","hold") and self.n>200:
            self.fail("Retraction increment stalled"); return np.zeros_like(a)
        return a

    def diagnostics(self,obs):
        out=dict(self.result,phase=self.phase,steps=self.total,transitions=self.history,
            milestones=self.milestones,last_collision=self.last_collision,geometry_warning_frames=self.mask.warning_frames,
            garment_contact_exception_count=self.contact_count,garment_contact_events=self.contact_events,
            reference_retraction_m=self.reference.tolist(),target_retraction_m=self.target.tolist())
        if self.m0 is not None:
            m,_,c=self.measure(obs)
            out.update(actual_retraction_m=(self.ext0-np.asarray(obs["joint_position"],float)[:,4:8].sum(1)).tolist(),
                near_blue_points=c,span_m=float(np.linalg.norm(m[1,:2]-m[0,:2])),**self.base_diagnostics(obs))
        return out

def make_controller(params):
    return InsertionWiden(params)
