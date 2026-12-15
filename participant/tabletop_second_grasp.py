"""G3: acquire the remaining supported garment edge after a verified first grasp.
Public observations and static robot geometry only. No checkpoint-specific targets.
"""
import numpy as np
from tabletop_first_grasp import FirstGrasp
from geometry import rotation_wxyz, world_to_base
from controller import bounded_position, Stable
from hem_perception import estimate_hem
from occupancy_nav import Grid

class SecondGrasp(FirstGrasp):
    def reset(self):
        super().reset()
        self.aligning=True
        self.holder=None
        self.holder_reference=None
        self.holder_bad=0
        self.alignment_steps=0
        self.realignments=0
        self.holder_evidence=None
        self.partner_sweep_rejection=None

    def partner_intent_ok(self,obs):
        return bool(np.asarray(obs["gripper_close_command"]).reshape(2)[1-self.robot])

    def holder_visual(self,obs):
        j=self.holder
        tips,mid,_=self.measure(obs,j)
        p=self.cloth_world(obs)
        near=p[(np.linalg.norm(p[:,:2]-mid[:2],axis=1)<.095)&
               (abs(p[:,2]-mid[2])<.09)&(p[:,2]>self.holder_floor+.018)]
        gap=float(np.linalg.norm(tips[0]-tips[1]))
        return dict(elevated_near_pixels=len(near),gap_m=gap,
                    midpoint_world_m=mid.tolist(),
                    closed=bool(np.asarray(obs["gripper_close_command"]).reshape(2)[j]))

    def holder_ok(self,e):
        # Same local elevated-fabric proxy as G2, evaluated independently.
        # Gap and intent alone cannot establish retention.
        return e["closed"] and e["elevated_near_pixels"]>=8

    def supported_near(self,points,xy):
        # Same blue-fabric support test for planned and measured hover locations.
        near=points[np.linalg.norm(points[:,:2]-xy,axis=1)<.045]
        return near[(near[:,2]>=self.holder_floor-.005)&(near[:,2]<=self.holder_floor+.065)]

    def choose_target(self,obs,p):
        i=self.robot; j=self.holder
        _,mid,_=self.measure(obs,i)
        _,held,_=self.measure(obs,j)
        pose=obs["base_pose_world"][i]
        if len(p)<100: raise ValueError("Insufficient visible blue fabric")
        candidates=[]
        for cam in (0,1):
            try: h=estimate_hem(obs,cam,self.matrix,self.hfov)
            except (ValueError,np.linalg.LinAlgError): continue
            if not h["confident"]: continue
            c=np.asarray(h["center_world_m"])
            t=np.asarray(h["tangent_world_xy"])
            inward=np.asarray(h["inward_normal_world_xy"])
            for sign in (-1,1):
                target=c+np.r_[sign*t*(h["length_m"]/2-self.inset)+inward*self.inward,0.]
                near=self.supported_near(p,target[:2])
                if len(near)<8: continue
                target[2]=np.median(near[:,2])
                sep=float(np.linalg.norm(target[:2]-held[:2]))
                e=world_to_base(target,pose)-world_to_base(mid,pose)
                arm=float(obs["controller_target"][i,1]+e[0])
                if sep<.18 or abs(e[1])>.075 or not .10<=arm<=.52: continue
                # Prefer the opposite supported end, then small lateral correction.
                score=sep-.5*abs(e[1])
                candidates.append((score,target,h,sep,arm,len(near)))
        if not candidates: raise ValueError("No confident reachable supported opposite hem target")
        score,target,h,sep,arm,count=max(candidates,key=lambda x:x[0])
        return target,dict(hem=h,opposite_target_separation_m=sep,
            candidate_count=len(candidates),target_support_points=count,
            predicted_hover_arm_m=arm)

    def finish_hover(self,obs,mid):
        """Keep the measured hover unless local fabric support is lost."""
        i=self.robot
        p=self.cloth_world(obs)
        near=self.supported_near(p,mid[:2])
        check=dict(hover_xy_m=mid[:2].tolist(),local_support_points=len(near),
                   planned_xy_m=self.targets[i][:2].tolist(),
                   planned_camera=self.result["hem"]["robot"],
                   holder=self.holder_evidence)
        self.result.setdefault("hover_checks",[]).append(check)
        # A different camera or endpoint can win on remeasurement. Keep this
        # proposal separate from the active target, even if no fit is possible.
        try:
            new,info=self.choose_target(obs,p)
        except ValueError as exc:
            new=None
            check["recheck_error"]=str(exc)
        else:
            delta=new[:2]-self.targets[i][:2]
            check.update(proposed_world_m=new.tolist(),camera=info["hem"]["robot"],
                         delta_xy_m=delta.tolist(),shift_m=float(np.linalg.norm(delta)),
                         proposed_support_points=info["target_support_points"])

        if len(near)<8:
            if new is None or self.realignments:
                check["decision"]="unsupported"
                self.fail("Insufficient supported fabric at second gripper hover")
                return
            # One recovery through the usual guarded raise/align/extend path.
            # Do not reset the original base envelope or the holder reference.
            check["decision"]="realign"
            self.realignments+=1
            self.targets[i]=new
            self.surface[i]=float(new[2])
            self.result.update(info,targets_world_m=[x.tolist() for x in self.targets])
            self.reference(obs)
            self.change("g3_raise")
            return

        check["local_surface_m"]=float(np.median(near[:,2]))
        self.surface[i]=check["local_surface_m"]
        self.start=np.asarray(obs["base_pose_world"],float).copy()
        self.aligning=False
        # G2 checks finger clearance, corridor samples, edge reach and table
        # support before it issues any retraction or descent command.
        self.initialize_acquisition(obs)
        check["decision"]="reject_corridor" if self.phase=="failure" else "acquire"

    def initialize(self,obs):
        closed=np.asarray(obs["gripper_close_command"]).reshape(2).astype(bool)
        if closed.sum()!=1:
            self.fail("G3 expects exactly one closed gripper"); return
        self.holder=int(np.flatnonzero(closed)[0]); self.robot=1-self.holder
        self.start=np.asarray(obs["base_pose_world"],float).copy()
        self.original_start=self.start.copy()
        self.park=self.start.copy()
        self.transforms=self.model.prepare(obs,runtime=True)
        self.holder_reference=np.asarray(obs["controller_target"][self.holder,:6],float).copy()
        p=self.cloth_world(obs)
        if len(p)<100:
            self.fail("Insufficient cloth depth for G3"); return
        # Supported cloth height estimate from lower half of visible blue cloud.
        self.holder_floor=float(np.quantile(p[:,2],.25))
        self.holder_evidence=self.holder_visual(obs)
        if not self.holder_ok(self.holder_evidence):
            self.fail("First grasp not visually confirmed at G3 entry"); return
        try: target,info=self.choose_target(obs,p)
        except ValueError as exc:
            self.fail(str(exc)); return
        self.result.update(info)
        self.targets=[self.measure(obs,k)[1].copy() for k in (0,1)]
        self.targets[self.robot]=target
        self.surface=[self.holder_floor,self.holder_floor]
        self.surface[self.robot]=float(target[2])
        self.result.update(targets_world_m=[x.tolist() for x in self.targets],
            surface_m=self.surface,order=[self.holder,self.robot],
            first_grasp_robot=self.holder,first_grasp_baseline=self.holder_evidence,
            supported_cloth_reference_m=self.holder_floor)
        self.grid=Grid(self.start[:,:2].mean(axis=0),half=3.,local_height_aware=True)
        self.grid.robot_geometry=self.model
        self.reference(obs)
        self.change("g3_raise")

    def warn_grasp(self,reason,**details):
        warnings=self.result.setdefault("grasp_warnings",[])
        if not any(w["reason"]==reason for w in warnings):
            warnings.append(dict(reason=reason,step=self.total,**details))

    def uncertain_retention(self,obs,e,reason):
        # Only G3 can use the upcoming coordinated lift as a second test.
        if not np.all(obs["gripper_close_command"]):
            self.fail("Expected both grippers closed before lift")
            return
        self.warn_grasp(reason,robot=self.robot,evidence=e)
        self.result["acquisition_outcome"]="uncertain"
        if self.phase!="success":
            self.change("success")

    def holder_stationary(self,obs):
        j=self.holder
        pose=obs["base_pose_world"][j]
        travel=float(np.linalg.norm(pose[:2]-self.original_start[j,:2]))
        if travel>.035:
            # Allow up to 15 mm extra XY drift only after both grips close,
            # with four times the usual minimum evidence at each end.
            self.result["holder_travel_m"]=travel
            if travel>.050 or not np.all(obs["gripper_close_command"]):
                return False
            active=self.visual(obs)
            holder=self.holder_visual(obs)
            if min(active["elevated_near_pixels"],holder["elevated_near_pixels"])<32:
                return False
            self.warn_grasp("Holder drift with strong bilateral evidence",
                            travel_m=travel,active=active,holder=holder)
        return (self.partner_intent_ok(obs) and
                np.max(abs(np.asarray(obs["controller_target"][j,:6])-self.holder_reference))<=.02 and
                abs(pose[2]-self.original_start[j,2])<=.018 and rotation_wxyz(pose[3:])[2,2]>=.995)

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="failure": return "failure"
        if self.aligning: return "running"
        status=super().status(obs)
        if status=="success":
            self.holder_evidence=self.holder_visual(obs)
            if not self.holder_stationary(obs):
                self.fail("Holder pose, intent or target outside bilateral limits")
                return "failure"
            if not self.holder_ok(self.holder_evidence):
                self.warn_grasp("Weak holder evidence at handoff",robot=self.holder,
                                evidence=self.holder_evidence)
        return status

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        j=self.holder; i=self.robot
        if not self.holder_stationary(obs):
            self.fail("First holder intent, target or base changed"); return a
        self.holder_evidence=self.holder_visual(obs)
        self.holder_bad=0 if self.holder_ok(self.holder_evidence) else self.holder_bad+1
        if self.holder_bad>=20:
            if self.aligning or not np.all(obs["gripper_close_command"]):
                self.fail("First grasp visual proxy absent for 20 frames"); return a
            self.warn_grasp("Weak holder evidence after closure",robot=j,evidence=self.holder_evidence)
        if not self.aligning:
            a=super().__call__(obs)
            # Zero commands hold the first holder's existing targets, including grip.
            if self.phase!="failure" and not self.partner_clear(obs,a):
                self.fail("Predicted moving component overlaps first holder"); return np.zeros_like(a)
            return a
        self.total+=1; self.n+=1; self.alignment_steps+=1
        self.transforms=self.model.prepare(obs,runtime=True)
        pose=obs["base_pose_world"][i]
        if bool(np.asarray(obs["gripper_close_command"]).reshape(2)[i]):
            self.fail("Unexpected second closure during alignment"); return a
        if (np.linalg.norm(pose[:2]-self.original_start[i,:2])>.09 or
            abs(pose[2]-self.original_start[i,2])>.025 or
            rotation_wxyz(pose[3:])[2,2]<.995 or
            np.linalg.norm(pose[:2]-obs["base_pose_world"][j,:2])<.52):
            self.fail("G3 alignment base guard"); return a
        if self.n>350:
            self.fail("G3 alignment timeout"); return a
        tips,mid,vertical=self.measure(obs,i)
        if vertical<.90:
            self.fail("Expected already rolled second gripper"); return a
        ctl=np.asarray(obs["controller_target"][i],float)
        pending=self.pending(obs)
        low=self.geometry(obs,i)
        e=world_to_base(self.targets[i],pose)-world_to_base(mid,pose)
        if self.phase=="g3_raise":
            err=self.surface[i]+self.hover-low
            a[i,3]=bounded_position(err,pending[0],1.54,.045,4.)
            if self.stable.update(abs(err)<.012 and abs(pending[0])<.012):
                self.reference(obs); self.change("g3_align"); a[i,3]=0
        elif self.phase=="g3_align":
            self.align_lateral(obs,a,mid,"g3_extend")
            if self.phase=="failure": return np.zeros_like(a)
        elif self.phase=="g3_extend":
            if not .10<=ctl[1]+e[0]-pending[1]<=.52:
                self.fail("G3 target outside arm workspace"); return a
            a[i,4]=bounded_position(e[0],pending[1],1.21,.075,4.)
            if self.stable.update(abs(e[0])<.012 and abs(pending[1])<.012):
                self.reference(obs); self.change("g3_hover"); a[i,4]=0
        elif self.phase=="g3_hover":
            err=self.surface[i]+self.hover-low
            a[i,3]=bounded_position(err,pending[0],1.54,.045,4.)
            if self.stable.update(self.ready(obs,i) and abs(pending[0])<.012):
                # Wait through brief occlusions under the existing 20-frame
                # holder-loss guard. Never start acquisition on absent evidence.
                if self.holder_bad:
                    return np.zeros_like(a)
                self.finish_hover(obs,mid)
                return np.zeros_like(a)
        if not self.partner_clear(obs,a):
            self.fail("Predicted moving component overlaps first holder"); return np.zeros_like(a)
        if not self.sweep_clear(obs,a):
            self.refresh(obs)
            if not self.sweep_clear(obs,a):
                self.fail("Observed obstruction during G3 alignment"); return np.zeros_like(a)
        return a

    def partner_clear(self,obs,a):
        """Conservative short-horizon moving-link world AABB overlap check.
        Separate from depth grid, which intentionally masks both robots.
        Not a full articulated swept-volume or collision certification.
        """
        i=self.robot; j=self.holder
        if not np.any(a[i,:8]) and not (a[i,8]>.5 and not bool(np.asarray(obs["gripper_close_command"]).reshape(2)[i])):
            return True
        q=np.asarray(obs["joint_position"][i],float)
        dq=np.zeros(13)
        dq[3]=a[i,3]*1.54*.10
        dq[4:8]=a[i,4]*1.21*.10/4
        dq[8:11]=a[i,5:8]*5.5*.10
        # Closure is not a velocity command; inspect a conservative fully
        # closed endpoint as well as current shape when closing is requested.
        close=a[i,8]>.5
        if close:
            dq[11:13]=.103-q[11:13]
        poses=np.asarray(obs["base_pose_world"],float)
        shift=np.r_[a[i,:2]*.616*.10,0.]
        def bounds(t,link,lo,hi,pose,offset):
            c=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
            m=t[link]
            w=(c@m[:3,:3].T+m[:3,3]+offset)@rotation_wxyz(pose[3:]).T+pose[:3]
            return w.min(axis=0),w.max(axis=0)
        boxes=self.physical.boxes
        holding=[(name,*bounds(self.transforms[j],link,lo,hi,poses[j],np.zeros(3))) for link,name,lo,hi in boxes]
        current=self.physical.transforms(q)
        endpoint=self.physical.transforms(q+dq)
        for f in (0.,.5,1.):
            future=self.physical.transforms(q+f*dq)
            for link,name,lo,hi in boxes:
                if not np.any(shift) and np.allclose(current[link],endpoint[link],atol=1e-7): continue
                low,high=bounds(future,link,lo,hi,poses[i],f*shift)
                for other,other_low,other_high in holding:
                    if np.all(high+.005>=other_low) and np.all(other_high+.005>=low):
                        self.partner_sweep_rejection=dict(step=self.total,phase=self.phase,
                            active_component=name,holder_component=other,fraction=f)
                        return False
        return True

    def diagnostics(self,obs):
        # G2's diagnostics expect initialized acquisition fields only when targets exist.
        d=super().diagnostics(obs)
        d.update(alignment_steps=self.alignment_steps,first_holder=self.holder,
                 first_holder_visual=self.holder_evidence,
                 first_holder_missing_frames=self.holder_bad,
                 partner_sweep_rejection=self.partner_sweep_rejection,
                 bilateral_retention_proxy=self.phase=="success")
        return d

def make_controller(params):
    return SecondGrasp(params)
