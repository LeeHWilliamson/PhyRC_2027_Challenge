"""Sufficient-geometry bilateral preparation, then tested mandatory height/advance.

Development controller, public observations only. No privileged geometry.
The final motion status is not a threading certificate.
"""
import numpy as np
from controller import bounded_position
from bilateral_insertion import BilateralInsertion
from manual_height_insertion import ManualHeightInsertion

class SimpleInsertion(ManualHeightInsertion):
    def initialize(self,obs):
        BilateralInsertion.initialize(self,obs)
        if self.phase=="failure": return
        self.height_good=0
        self.height_samples=[]
        self.height_limit=240
        self.result["vertical_required"]=True
        self.result["preparation_strategy"]="sufficient geometry"
        self.result["minimum_local_height_m"]=.045
        self.roll_reference=None
        self.roll_candidates=[]
        self.roll_best=None
        self.roll_cursor=0
        self.roll_side=0
        self.coverage_good=0
        self.realignments=0
        self.after_realign=False
        self.result["lateral_center_tolerance_m"]=.02
        self.result["grasp_outboard_target_m"]=.08
        self.result["width_target_m"]=float(np.ptp(self.hl[:,0])+.04)

    def lateral_metrics(self,m):
        if m is None: return None
        lo,hi=m["bounds_m"]
        grasp=np.asarray(m["grasp_local_m"])[self.side_order,0]
        outboard=np.array([self.hl[0,0]-grasp[0],grasp[1]-self.hl[1,0]])
        edge=np.array([self.hl[0,0]-lo,hi-self.hl[1,0]])
        return dict(center_m=m["center_m"],width_m=m["width_m"],
                    grasp_outboard_m=outboard.tolist(),hem_outboard_m=edge.tolist())

    def coverage(self,m):
        v=self.lateral_metrics(m)
        return bool(v is not None and abs(v["center_m"])<=.02 and
                    v["width_m"]>=self.result["width_target_m"] and
                    min(v["hem_outboard_m"])>=0. and
                    min(v["grasp_outboard_m"])>=.08 and
                    all(s is not None for s in m["sides"]))

    def start_advance(self,obs):
        # Mandatory fresh recheck after wrist and height changes. One bounded
        # correction pass, then fail rather than push with inadequate clearance.
        m=self.observe_rim(obs)
        self.result["pre_advance_lateral"]=self.lateral_metrics(m)
        if not self.coverage(m):
            self.result["vertical_alignment_verified"]=False
            if self.realignments>=1:
                self.fail("Required lateral clearance not attained before insertion")
                return
            self.realignments+=1
            self.after_realign=True
            self.coverage_good=0
            self.hold_here(obs)
            self.warn("Rechecking lateral alignment after height",metrics=self.latest)
            self.change("lateral")
            return
        super().start_advance(obs)

    def usable(self,m):
        return m is not None and all(s is not None and s["height_m"]>=.045 for s in m["sides"])

    def roll_score(self,m):
        if m is None or any(s is None for s in m["sides"]): return -1.
        # Best achievable minimum vertical margin after centering in height.
        return min(s["height_m"] for s in m["sides"])/2.

    def begin_height(self,obs):
        self.hold_here(obs)
        # The inherited height controller guards drift against this reference.
        # Only replace the wrist reference; retain the original lift budget.
        self.q0[:,10]=np.asarray(obs["joint_position"])[:,10]
        self.height_good=0
        self.start_height(obs)

    def begin_roll(self,obs):
        self.hold_here(obs)
        m=self.observe_rim(obs)
        if self.usable(m):
            self.result["wrist_search_skipped"]=True
            self.begin_height(obs)
            return
        self.roll_candidates=[]
        self.roll_cursor=0
        self.roll_reference=np.asarray(obs["joint_position"],float)[:,10].copy()
        self.roll_target=self.roll_reference.copy()
        self.roll_best=(self.roll_score(m),self.roll_reference.copy())
        heights=[s["height_m"] if s is not None else 0. for s in m["sides"]] if m else [0.,0.]
        order=np.argsort(heights)
        lo,hi=self.roll_limits+np.array([.035,-.035])
        for j in order:
            i=int(self.side_order[j])
            for d in (15,-15,30,-30,60,-60):
                target=self.roll_reference.copy()
                target[i]=np.clip(target[i]+np.deg2rad(d),lo,hi)
                if abs(target[i]-self.roll_reference[i])<.02: continue
                if not any(np.allclose(target,t) for t in self.roll_candidates):
                    self.roll_candidates.append(target)
        if not self.roll_candidates:
            self.warn("No wrist candidates; try height alignment")
            self.begin_height(obs); return
        if getattr(self,"best_effort_dressing",False):
            self.roll_candidates=self.roll_candidates[:2]
            self.result.setdefault("wrist_search_attempts",[]).append(dict(step=self.total,baseline_score=self.roll_best[0],baseline_deg=np.degrees(self.roll_reference).tolist(),candidate_count=len(self.roll_candidates)))
        self.roll_target=self.roll_candidates[0].copy()
        self.roll_progress_best=float("inf")
        self.roll_progress_step=0
        self.change("simple_roll")

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        if self.phase not in ("lateral","simple_settle","simple_roll","simple_restore"):
            return super().__call__(obs)
        self.total+=1; self.n+=1
        if not self.guard(obs): return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        p=np.asarray(obs["base_pose_world"],float)
        q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float)
        if self.phase=="lateral":
            if self.n==1 or self.n%5==0:
                m=self.observe_rim(obs)
                self.coverage_good=self.coverage_good+1 if self.coverage(m) else 0
                if m is not None:
                    v=self.lateral_metrics(m)
                    # Shared translation centers the opening; independent
                    # outward corrections ensure neither rigid grasp is too
                    # close to its own hand. Never shrink a sufficient span
                    # except as part of a shared centering translation.
                    center=-v["center_m"]
                    deficit=max(0.,self.result["width_target_m"]-v["width_m"])
                    delta=np.array([center-deficit/2.,center+deficit/2.])
                    g=np.asarray(v["grasp_outboard_m"])
                    e=np.asarray(v["hem_outboard_m"])
                    delta[0]=min(delta[0],g[0]-.085,e[0]-.005)
                    delta[1]=max(delta[1],.085-g[1],.005-e[1])
                    self.result["lateral_measurement"]=v
                    if self.coverage(m): delta[:]=0.
                    for j,i in enumerate(self.side_order):
                        offset=(p[i,:2]-self.base_start[i,:2])@self.R[0,:2]
                        self.base_goal[i]=self.base_start[i,:2]+np.clip(offset+np.clip(delta[j],-.025,.025),-.15,.15)*self.R[0,:2]
                else:
                    self.base_goal=p[:,:2].copy()
            if self.coverage_good>=3 or self.n>=240:
                if self.coverage_good<3: self.warn("Lateral coverage incomplete; continue",metrics=self.latest)
                self.milestones.append(dict(step=self.total,phase="lateral",metrics=self.latest,clearance=self.lateral_metrics(self.latest)))
                self.hold_here(obs); self.change("simple_settle"); return a
            a=self.base_commands(obs,self.base_goal,.08)
        elif self.phase=="simple_settle":
            a=self.base_commands(obs,self.base_goal,.04)
            speed=max(np.linalg.norm(np.asarray(obs["base_twist_world"])[:,:2],axis=1))
            roll_settled=(max(abs(ctl[:,4]-q[:,10]))<np.deg2rad(3) and
                          max(abs(np.asarray(obs["joint_velocity"])[:,10]))<.05)
            if self.n>=15 and speed<.015 and roll_settled:
                if self.after_realign:
                    self.begin_height(obs)
                else:
                    self.begin_roll(obs)
                return np.zeros_like(a)
            if self.n>=60:
                if not getattr(self,"best_effort_dressing",False): self.fail("Base failed to settle"); return np.zeros_like(a)
                self.warn("Base settle budget exhausted; use attained posture")
                if self.after_realign: self.begin_height(obs)
                else: self.begin_roll(obs)
                return np.zeros_like(a)
        else:
            a=self.base_commands(obs,self.base_goal,.04)
            for i in (0,1):
                a[i,7]=bounded_position(self.roll_target[i]-q[i,10],ctl[i,4]-q[i,10],5.5,.12,4.)
            ready=(max(abs(self.roll_target-q[:,10]))<np.deg2rad(3) and
                   max(abs(ctl[:,4]-q[:,10]))<np.deg2rad(3) and
                   max(abs(np.asarray(obs["joint_velocity"])[:,10]))<.05)
            fast=getattr(self,"best_effort_dressing",False)
            error=float(max(abs(self.roll_target-q[:,10])))
            if error<getattr(self,"roll_progress_best",float("inf"))-np.deg2rad(.5):
                self.roll_progress_best=error
                self.roll_progress_step=self.n
            stalled=fast and not ready and self.n>=15 and self.n-self.roll_progress_step>=15
            if self.stable.update(ready) or self.n>=(40 if fast else 120) or stalled:
                if not ready: self.warn("Wrist candidate failed to settle",stalled=bool(stalled),target_error_deg=float(np.degrees(error)))
                m=self.observe_rim(obs)
                score=self.roll_score(m)
                self.roll_samples.append(dict(step=self.total,roll_deg=np.degrees(q[:,10]).tolist(),score=score,metrics=m,settled=bool(ready)))
                if (ready or fast) and self.usable(m):
                    self.result["wrist_search_early_exit"]=True
                    self.begin_height(obs); return np.zeros_like(a)
                if self.phase=="simple_restore":
                    if not ready:
                        if not getattr(self,"best_effort_dressing",False): self.fail("Wrist restore failed to settle"); return np.zeros_like(a)
                        self.warn("Wrist restore incomplete; use attained orientation")
                    self.warn("Local opening height target incomplete; try mandatory height alignment",metrics=m)
                    self.begin_height(obs); return np.zeros_like(a)
                if (ready or fast) and score>self.roll_best[0]:
                    self.roll_best=(score,q[:,10].copy())
                self.roll_cursor+=1
                self.roll_progress_best=float("inf")
                self.roll_progress_step=0
                if self.roll_cursor<len(self.roll_candidates):
                    self.roll_target=self.roll_candidates[self.roll_cursor].copy()
                    self.change("simple_roll")
                else:
                    self.roll_target=self.roll_best[1].copy()
                    if fast:
                        self.result["wrist_best_observed"]=dict(score=self.roll_best[0],roll_deg=np.degrees(self.roll_target).tolist())
                        if max(abs(self.roll_target-q[:,10]))<np.deg2rad(3) and ready:
                            self.begin_height(obs); return np.zeros_like(a)
                    self.change("simple_restore")
                return np.zeros_like(a)
        if not self.sweep(obs,a):
            self.refresh(obs)
            if not self.sweep(obs,a):
                collision=self.last_collision
                if getattr(self,"best_effort_dressing",False) and self.phase in ("simple_roll","simple_restore") and self.sweep(obs,np.zeros_like(a)):
                    self.warn("Optional wrist adjustment blocked; continue",collision=collision)
                    self.begin_height(obs); return np.zeros_like(a)
                if self.phase=="lateral" and self.sweep(obs,np.zeros_like(a)):
                    self.warn("Lateral adjustment blocked; continue",collision=collision)
                    self.hold_here(obs); self.change("simple_settle")
                    return np.zeros_like(a)
                self.last_collision=collision
                self.fail("Observed obstruction during sufficient-geometry preparation")
                return np.zeros_like(a)
        return a

def make_controller(params):
    return SimpleInsertion(params)
