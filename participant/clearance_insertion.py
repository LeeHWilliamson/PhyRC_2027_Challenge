"""Prospective clearance-driven insertion using public RGB-D and robot FK."""
import numpy as np
from simple_insertion import SimpleInsertion
from bilateral_insertion import BilateralInsertion
from geometry import rotation_wxyz
from entry_geometry import hand_shapes
from dressing_collision import DISTAL

class ClearanceInsertion(SimpleInsertion):
    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        self.clearance_plans=[]
        self.clearance_attempts=0
        self.result["preparation_strategy"]="prospective articulated clearance"
        self.result["width_is_soft"]=True

    def start_advance(self,obs):
        # Called only after the inherited four fresh settled height checks.
        m=self.observe_rim(obs)
        self.result["pre_advance_lateral"]=self.lateral_metrics(m)
        if m is None or any(s is None or not s["straddles"] for s in m["sides"]):
            if not getattr(self,"best_effort_dressing",False): self.fail("Fresh vertical straddling evidence unavailable"); return
            self.warn("Fresh vertical straddling evidence unavailable; attempt clearance planning")
        if not self.coverage(m):
            self.warn("Soft lateral target incomplete; evaluate actual sweep",metrics=self.lateral_metrics(m))
        self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return
        self.hold_here(obs)
        self.change("clearance_plan")

    def hand_envelope_check(self,obs,offset,distance):
        # Conservative lateral separation of complete distal link boxes
        # from public-observation hand envelopes throughout straight travel.
        # A lateral separating plane is sufficient, not necessary.
        poses=np.asarray(obs["base_pose_world"],float)
        q=np.asarray(obs["joint_position"],float)
        for j,i in enumerate(self.side_order):
            i=int(i)
            shape=self.hand_envelopes[j]
            hand_center=np.asarray(shape["center_world_m"],float)
            radius=float(shape["lateral_radius_m"])
            hx=float((hand_center-self.origin)@self.R[0])
            t=self.physical.transforms(q[i])
            rot=rotation_wxyz(poses[i,3:])
            for link,name,lo,hi in self.physical.boxes:
                if name not in DISTAL: continue
                vertices=np.array([[x,y,z] for x in (lo[0],hi[0])
                    for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
                world=(vertices@t[link][:3,:3].T+t[link][:3,3])@rot.T+poses[i,:3]
                world[:,:2]+=offset[i]
                x=(world-self.origin)@self.R[0]
                # Horizontal forward is orthogonal to lateral axis.
                clearance=(hx-radius-float(x.max())) if j==0 else (float(x.min())-hx-radius)
                if clearance<.012:
                    return False,dict(robot=i,component=name,kind="hand_envelope_lateral",
                        clearance_m=clearance,required_m=.012,hand_radius_m=radius)
        return True,None

    def prospective(self,obs,offset,distance):
        clear,block=self.hand_envelope_check(obs,offset,distance)
        if not clear: return False,block
        poses=np.asarray(obs["base_pose_world"],float)
        a=np.zeros((2,9),np.float32)
        for i in (0,1):
            a[i,:2]=(rotation_wxyz(poses[i,3:]).T@np.r_[self.R[1,:2]*self.insert_speed,0.])[:2]/.616
        # Sample the complete nominal straight path, including start and end.
        times=np.linspace(0.,distance/self.insert_speed,int(np.ceil(distance/.01))+1)
        old=self.last_collision
        self.last_collision=None
        ok=self.sweep(obs,a,horizons=times,base_offset=offset,prospective=True)
        hit=self.last_collision
        self.last_collision=old
        return bool(ok),hit

    def correction_clear(self,obs,offset):
        # Check the lateral movement itself before accepting a candidate.
        poses=np.asarray(obs["base_pose_world"],float)
        a=np.zeros((2,9),np.float32)
        length=float(np.max(np.linalg.norm(offset,axis=1)))
        if length<1e-8: return True,None
        duration=length/.08
        for i in (0,1):
            a[i,:2]=(rotation_wxyz(poses[i,3:]).T@np.r_[offset[i]/duration,0.])[:2]/.616
        old=self.last_collision
        self.last_collision=None
        ok=self.sweep(obs,a,horizons=np.linspace(0.,duration,int(np.ceil(length/.01))+1),prospective=True)
        hit=self.last_collision
        self.last_collision=old
        return bool(ok),hit

    def plan(self,obs):
        p=np.asarray(obs["base_pose_world"],float)
        m,_,_=self.measure(obs)
        gap=float((self.origin[:2]-m[:,:2].mean(0))@self.R[1,:2])
        distance=float(np.clip(gap+.08,.05,.40))
        # Include 1 cm braking/settling allowance in the virtual path.
        distance+=.01
        # Fit current public hand observations when available. Occlusion
        # falls back to a documented provisional radius around the cached
        # public hand center, not an assertion of measured free space.
        shapes=hand_shapes(obs,self.matrix,self.hfov,self.rim_model,self.hands)
        by_side={h["side"]:h for h in shapes}
        self.hand_envelopes=[]
        for h in sorted(self.hands["hands"],key=lambda h:h["side"]):
            shape=by_side.get(h["side"])
            if shape is None:
                envelope=dict(center_world_m=h["center_world_m"],lateral_radius_m=.05,
                              source="provisional_radius_prior")
            else:
                basis=np.asarray(shape["basis"],float)
                radii=np.asarray(shape["radii_m"],float)
                radius=float(np.linalg.norm((self.R[0]@basis)*radii))
                envelope=dict(center_world_m=shape["center_world_m"],
                              lateral_radius_m=max(.05,radius),source="visible_fit_with_radius_floor")
            self.hand_envelopes.append(envelope)
        record=dict(step=self.total,distance_m=distance,candidates=[],hand_envelopes=self.hand_envelopes)
        self.clearance_plans.append(record)
        zero=np.zeros((2,2))
        ok,hit=self.prospective(obs,zero,distance)
        record["initial_blocker"]=hit
        if ok:
            record["selected_m"]=[0.,0.]
            self.result["prospective_clearance_passed"]=True
            BilateralInsertion.start_advance(self,obs)
            return
        if self.clearance_attempts>=3:
            self.last_collision=hit
            self.fail("Prospective clearance correction budget exhausted"); return
        # Search incremental outward movements first; also permit shared
        # translation to redistribute spread without demanding a wider shirt.
        candidates=[]
        for l in range(-6,7):
            for r in range(-6,7):
                if l==0 and r==0 or r-l<0: continue
                # no inward movement on both sides, no net narrowing
                candidates.append(np.array([l,r],float)*.01)
        candidates.sort(key=lambda v:(float(np.sum(abs(v))),float(np.ptp(v)),float(max(abs(v)))))
        current=(p[:,:2]-self.base_start[:,:2])@self.R[0,:2]
        for delta in candidates:
            offset=np.zeros((2,2))
            offset[self.side_order]=delta[:,None]*self.R[0,:2]
            if np.any(abs(current+offset@self.R[0,:2])>.15): continue
            # Preserve at least hand-center coverage by the projected hem,
            # allowing 1 cm perception tolerance; actual cloth remeasured.
            rim=self.latest
            if rim is not None:
                lo,hi=np.asarray(rim["bounds_m"])+delta
                if lo>self.hl[0,0]+.01 or hi<self.hl[1,0]-.01: continue
            safe,block=self.hand_envelope_check(obs,offset,distance)
            if safe: safe,block=self.correction_clear(obs,offset)
            if safe: safe,block=self.prospective(obs,offset,distance)
            record["candidates"].append(dict(delta_m=delta.tolist(),clear=safe,blocker=block))
            if safe:
                record["selected_m"]=delta.tolist()
                self.clearance_attempts+=1
                self.base_goal=p[:,:2]+offset
                self.change("clearance_move")
                return
        self.last_collision=hit
        self.fail("No clear bounded lateral correction for insertion path")

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        if self.phase not in ("clearance_plan","clearance_move"):
            return super().__call__(obs)
        self.total+=1; self.n+=1
        if not self.guard(obs): return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        if self.phase=="clearance_plan":
            m=self.observe_rim(obs)
            if m is None or any(s is None or min(self.hl[j,2]-s["lower_m"],s["upper_m"]-self.hl[j,2])<.005 or abs(self.hl[j,2]-s["center_m"])>.012 for j,s in enumerate(m["sides"])):
                if not getattr(self,"best_effort_dressing",False): self.fail("Vertical alignment lost before prospective planning"); return a
                self.warn("Vertical alignment uncertain before prospective planning")
            self.plan(obs)
            return a
        p=np.asarray(obs["base_pose_world"],float)
        speed=max(np.linalg.norm(np.asarray(obs["base_twist_world"])[:,:2],axis=1))
        err=max(np.linalg.norm(self.base_goal-p[:,:2],axis=1))
        if self.stable.update(err<.004 and speed<.015):
            self.begin_height(obs)
            return a
        if self.n>=160:
            self.fail("Clearance correction did not settle"); return a
        a=self.base_commands(obs,self.base_goal,.04)
        if not self.sweep(obs,a):
            self.refresh(obs)
            if not self.sweep(obs,a):
                self.fail("Observed obstruction during clearance correction")
                return np.zeros_like(a)
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out["clearance_plans"]=getattr(self,"clearance_plans",[])
        return out

def make_controller(params):
    return ClearanceInsertion(params)
