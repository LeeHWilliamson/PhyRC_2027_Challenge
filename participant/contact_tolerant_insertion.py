"""Simulation development only: bounded outward clearance, then attempt threading.
No physics changes, no privileged inputs. Not a real-world robot controller.
"""
import numpy as np
from clearance_insertion import ClearanceInsertion
from bilateral_insertion import BilateralInsertion
from entry_geometry import hand_shapes
from dressing_collision import DISTAL
from geometry import rotation_wxyz

class ContactTolerantInsertion(ClearanceInsertion):
    best_effort_dressing=True
    def initialize(self,obs):
        self.hand_advisories=[]
        self.hand_advisory_keys=set()
        self.hand_envelopes=[]
        super().initialize(obs)
        self.result["preparation_strategy"]="best-effort physical clearance; simulated hand contact advisory"

    def advisory_hand_hit(self,i,name,j,dt,prospective):
        # Only distal links, only in the simulated insertion corridor, only
        # localized skin-like returns. Other collisions remain hard blockers.
        if self.phase not in ("clearance_plan","clearance_move","advance"): return False
        if name not in DISTAL or not self.hand_envelopes: return False
        rgb=self.memory_rows[j].get("rgb")
        if rgb is None: return False
        r,g,b=map(float,rgb[:3])
        if not (r>85 and r-g>4 and r-b>5 and abs(g-b)<35): return False
        side=int(np.flatnonzero(self.side_order==i)[0])
        center=np.asarray(self.hand_envelopes[side]["center_world_m"])
        point=self.points[j]
        d=(point-center)@self.R.T
        if abs(d[0])>self.hand_envelopes[side]["lateral_radius_m"]+.025 or abs(d[1])>.09 or abs(d[2])>.075:
            return False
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
        BilateralInsertion.start_advance(self,obs)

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
        return super().__call__(obs)

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out["hand_contact_advisories"]=self.hand_advisories
        out["hand_contact_advisory_count"]=len(self.hand_advisory_keys)
        out["threading_verified"]=False
        if self.phase=="success":
            out["task_outcome"]="unverified_motion_complete"
        return out

def make_controller(params):
    return ContactTolerantInsertion(params)
