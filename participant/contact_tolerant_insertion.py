"""Simulation development only: bounded outward clearance, then attempt threading.
No physics changes, no privileged inputs. Not a real-world robot controller.
"""
import numpy as np
from clearance_insertion import ClearanceInsertion
from bilateral_insertion import BilateralInsertion
from entry_geometry import hand_shapes
from dressing_collision import DISTAL
from geometry import rotation_wxyz
from insertion_alignment import measure_alignment
from hand_entry import vertical_states, persistent_vertical, longitudinal_sample, passage_summary

class ContactTolerantInsertion(ClearanceInsertion):
    best_effort_dressing=True
    def reset(self):
        super().reset()
        self.vertical_retry=0
        self.vertical_rows=[]
        self.entry_axes=None
        self.entry_baseline=None
        self.entry_history=[]

    def initialize(self,obs):
        self.hand_advisories=[]
        self.hand_advisory_keys=set()
        self.hand_envelopes=[]
        super().initialize(obs)
        self.result["preparation_strategy"]="best-effort physical clearance; simulated hand contact advisory"

    def hand_advisory_evidence(self,i,name,j):
        # Report the exact predicates used by the existing advisory policy.
        rgb=self.memory_rows[j].get("rgb")
        checks=dict(phase=self.phase in ("clearance_plan","clearance_move","advance"),
                    distal=name in DISTAL, envelopes=bool(self.hand_envelopes),
                    rgb_present=rgb is not None)
        out=dict(phase=self.phase,checks=checks)
        if rgb is not None:
            r,g,b=map(float,rgb[:3])
            checks.update(red=r>85,red_green=r-g>4,red_blue=r-b>5,
                          green_blue=abs(g-b)<35)
        if self.hand_envelopes:
            side=int(np.flatnonzero(self.side_order==i)[0])
            envelope=self.hand_envelopes[side]
            d=(self.points[j]-np.asarray(envelope["center_world_m"]))@self.R.T
            limits=np.array([envelope["lateral_radius_m"]+.025,.09,.075])
            checks.update(zip(("lateral","longitudinal","vertical"),
                              (abs(d)<=limits).tolist()))
            out.update(side_index=side,hand_envelope=envelope,
                       delta_local_m=d.tolist(),limits_m=limits.tolist(),
                       excess_m=np.maximum(abs(d)-limits,0.).tolist())
        out["rejected_by"]=[k for k,v in checks.items() if not v]
        out["allowed"]=not out["rejected_by"]
        return out

    def advisory_hand_hit(self,i,name,j,dt,prospective):
        # Same predicates and thresholds as before; diagnostics only.
        if not self.hand_advisory_evidence(i,name,j)["allowed"]: return False
        rgb=self.memory_rows[j].get("rgb")
        point=self.points[j]
        key=(self.total,i,name,tuple(self.sources[j]),prospective)
        if key not in self.hand_advisory_keys:
            self.hand_advisory_keys.add(key)
            if len(self.hand_advisories)<500:
                self.hand_advisories.append(dict(step=self.total,robot=i,component=name,
                    prospective=bool(prospective),horizon_s=dt,point_world_m=point.tolist(),
                    source=self.sources[j].tolist(),rgb=list(rgb)))
        return True

    def fit_envelopes(self,obs):
        shapes=hand_shapes(obs,self.matrix,self.hfov,self.rim_model,self.hands)
        by_side={h["side"]:h for h in shapes}
        self.hand_envelopes=[]
        for h in sorted(self.hands["hands"],key=lambda h:h["side"]):
            s=by_side.get(h["side"])
            if s is None:
                self.hand_envelopes.append(dict(center_world_m=h["center_world_m"],lateral_radius_m=.05,source="cached_center_prior"))
            else:
                radius=float(np.linalg.norm((self.R[0]@np.asarray(s["basis"]))*np.asarray(s["radii_m"])))
                self.hand_envelopes.append(dict(center_world_m=s["center_world_m"],lateral_radius_m=max(.05,radius),source="visible_fit"))

    def deficits(self,obs):
        poses=np.asarray(obs["base_pose_world"],float)
        q=np.asarray(obs["joint_position"],float)
        values=[]
        for j,i in enumerate(self.side_order):
            shape=self.hand_envelopes[j]
            hx=float((np.asarray(shape["center_world_m"])-self.origin)@self.R[0])
            radius=shape["lateral_radius_m"]
            t=self.physical.transforms(q[i])
            rot=rotation_wxyz(poses[i,3:])
            clearances=[]
            for link,name,lo,hi in self.physical.boxes:
                if name not in DISTAL: continue
                v=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
                w=(v@t[link][:3,:3].T+t[link][:3,3])@rot.T+poses[i,:3]
                x=(w-self.origin)@self.R[0]
                c=hx-radius-float(x.max()) if j==0 else float(x.min())-hx-radius
                clearances.append((c,name))
            c,name=min(clearances)
            values.append(dict(robot=int(i),component=name,clearance_m=c,deficit_m=max(0.,.012-c)))
        return values

    def prospective(self,obs,offset,distance):
        # Same articulated sweep, but the lateral separating plane is a
        # preference rather than a gate. Local hand hits are advisory.
        poses=np.asarray(obs["base_pose_world"],float)
        a=np.zeros((2,9),np.float32)
        for i in (0,1):
            a[i,:2]=(rotation_wxyz(poses[i,3:]).T@np.r_[self.R[1,:2]*self.insert_speed,0.])[:2]/.616
        old=self.last_collision
        self.last_collision=None
        ok=self.sweep(obs,a,horizons=np.linspace(0.,distance/self.insert_speed,int(np.ceil(distance/.01))+1),base_offset=offset,prospective=True)
        hit=self.last_collision
        self.last_collision=old
        return bool(ok),hit

    def plan(self,obs):
        self.fit_envelopes(obs)
        p=np.asarray(obs["base_pose_world"],float)
        m,_,_=self.measure(obs)
        distance=float(np.clip((self.origin[:2]-m[:,:2].mean(0))@self.R[1,:2]+.08,.05,.40))+.01
        deficits=self.deficits(obs)
        record=dict(step=self.total,hand_envelopes=self.hand_envelopes,clearances=deficits,candidates=[])
        self.clearance_plans.append(record)
        desired=np.array([min(.025,d["deficit_m"]+.004) if d["deficit_m"]>.001 else 0. for d in deficits])*np.array([-1.,1.])
        # No cumulative spread cap. Move in small increments, reobserve,
        # and stop trying if the physical path is blocked or progress stalls.
        if self.clearance_attempts<12 and np.any(desired):
            for scale in (1.,.5):
                delta=desired*scale
                offset=np.zeros((2,2)); offset[self.side_order]=delta[:,None]*self.R[0,:2]
                if max(abs(delta))<.004: continue
                safe,block=self.correction_clear(obs,offset)
                record["candidates"].append(dict(delta_m=delta.tolist(),clear=bool(safe),blocker=block))
                if safe:
                    self.clearance_attempts+=1
                    self.base_goal=p[:,:2]+offset
                    record["selected_m"]=delta.tolist()
                    self.change("clearance_move")
                    return
        if any(d["deficit_m"]>.001 for d in deficits):
            self.warn("Residual predicted hand clearance deficit; attempt simulated insertion",clearances=deficits)
        ok,hit=self.prospective(obs,np.zeros((2,2)),distance)
        record["forward_hard_obstacle"]=hit
        if not ok:
            self.warn("Full prospective path blocked; advance only while live sweep is clear",collision=hit)
        self.result["prospective_clearance_passed"]=bool(ok)
        self.vertical_rows=[]
        self.hold_here(obs)
        self.change("pre_entry_check")

    def entry_sample(self,obs):
        try:
            _,points,_,_=measure_alignment(obs,self.cal,self.rim_model,self.hands)
        except (ValueError,StopIteration):
            points=np.empty((0,3))
        return longitudinal_sample(points,self.entry_centers,self.entry_axes,self.entry_radii,self.entry_fitted)

    def begin_entry(self,obs):
        # Freeze the public pre-insertion hand axes. Do not fit to occluded hands later.
        shapes={h["side"]:h for h in hand_shapes(obs,self.matrix,self.hfov,self.rim_model,self.hands)}
        centers=[]; axes=[]; radii=[]; fitted=[]
        for h in sorted(self.hands["hands"],key=lambda h:h["side"]):
            shape=shapes.get(h["side"])
            axis=np.array([0.,1.,0.]) if shape is None else -np.asarray(shape["axis_world"])@self.R.T
            valid=shape is not None and axis[1]>.25
            center=shape["center_world_m"] if valid else h["center_world_m"]
            centers.append((np.asarray(center)-self.origin)@self.R.T)
            axes.append(axis if valid else np.array([0.,1.,0.]))
            radii.append(float(shape["radii_m"][0]) if valid else .04)
            fitted.append(bool(valid))
        self.entry_centers=np.asarray(centers); self.entry_axes=np.asarray(axes)
        self.entry_radii=radii; self.entry_fitted=fitted
        self.entry_baseline=self.entry_sample(obs)
        self.result["entry_reference"]=dict(centers_local_m=self.entry_centers.tolist(),axes_local=self.entry_axes.tolist(),radii_m=radii,fitted=fitted,baseline=self.entry_baseline)
        BilateralInsertion.start_advance(self,obs)

    def check_vertical(self,obs):
        a=np.zeros((2,9),np.float32)
        self.total+=1; self.n+=1
        if not self.guard(obs): return a
        if self.n%5!=1: return a
        self.refresh(obs)
        if self.mask.runtime_hold: self.fail("Runtime FK mismatch"); return a
        m=self.observe_rim(obs)
        states=vertical_states(m,self.hl)
        self.vertical_rows.append(states)
        self.result.setdefault("vertical_entry_checks",[]).append(dict(step=self.total,states=states,metrics=m,retry=self.vertical_retry))
        if len(self.vertical_rows)<3: return a
        bad=persistent_vertical(self.vertical_rows)
        if any(bad):
            if self.vertical_retry>=1:
                self.fail("Persistent observed hem non-straddling after corrective preparation"); return a
            self.vertical_retry+=1
            self.warn("Observed hem non-straddling; repeat corrective preparation",sides=bad)
            # Rebase the former experimental height travel cap at the attained posture.
            self.q0[:,3]=np.asarray(obs["joint_position"])[:,3]
            narrow=m is not None and any(v is not None and v["height_m"]<.045 for v in m["sides"])
            if narrow:
                self.roll_candidates=[]; self.roll_cursor=0
                self.begin_roll(obs)
                if self.phase=="simple_roll": self.roll_candidates=self.roll_candidates[:4]
            else:
                self.begin_height(obs)
            return a
        self.result["vertical_entry_state"]="straddles" if all(all(x=="straddles" for x in row) for row in self.vertical_rows[-3:]) else "uncertain"
        self.begin_entry(obs)
        return a

    def status(self,obs):
        status=super().status(obs)
        return "unverified" if status=="success" else status

    def fail(self,reason):
        # An optional clearance correction may be blocked after the live
        # map changes. Stop that motion, remeasure height, then try insertion.
        if getattr(self,"phase",None)=="clearance_move" and reason in ("Clearance correction did not settle","Observed obstruction during clearance correction"):
            self.clearance_attempts=12
            self.warn("Optional clearance movement abandoned",detail=reason)
            self.change("correction_abandoned")
            return
        super().fail(reason)

    def __call__(self,obs):
        if self.phase=="pre_entry_check": return self.check_vertical(obs)
        if self.phase=="correction_abandoned":
            self.total+=1; self.n+=1
            a=np.zeros((2,9),np.float32)
            if not self.guard(obs): return a
            speed=max(np.linalg.norm(np.asarray(obs["base_twist_world"])[:,:2],axis=1))
            if speed<.015:
                self.begin_height(obs)
            elif self.n>=60:
                self.warn("Base settle budget exhausted after correction; remeasure attained posture")
                self.begin_height(obs)
            return a
        before=self.phase
        a=super().__call__(obs)
        if self.entry_axes is not None and before in ("advance","hold") and (self.total%5==0 or self.phase=="success"):
            self.entry_history.append(dict(step=self.total,phase=before,hands=self.entry_sample(obs)))
            self.result["hand_entry"]=passage_summary(self.entry_baseline,self.entry_history)
        if self.phase=="success" and self.entry_axes is not None:
            assessment=self.result.get("hand_entry",[])
            if any(h["state"]=="probable_nonpassage" for h in assessment):
                self.warn("Persistent distal hem evidence after insertion; no blind reverse or release",assessment=assessment)
                self.fail("Probable longitudinal hem nonpassage; threading not established")
                return np.zeros_like(a)
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out["hand_contact_advisories"]=self.hand_advisories
        out["hand_contact_advisory_count"]=len(self.hand_advisory_keys)
        out["entry_history"]=self.entry_history
        out["threading_verified"]=False
        if self.phase=="success":
            out["task_outcome"]="unverified_motion_complete"
        return out

def make_controller(params):
    return ContactTolerantInsertion(params)
