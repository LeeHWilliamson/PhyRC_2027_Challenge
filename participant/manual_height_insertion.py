"""F4 development experiment: preserve manual spread and wrist angles.
Require fresh settled vertical hem straddling before straight insertion.
The observed hem envelope is not a verified aperture or threading test.
"""
import numpy as np
from controller import bounded_position
from manual_insertion_probe import ManualInsertionProbe
from bilateral_insertion import BilateralInsertion

class ManualHeightInsertion(ManualInsertionProbe):
    def initialize(self,obs):
        BilateralInsertion.initialize(self,obs)
        if self.phase=="failure": return
        self.observe_rim(obs)
        self.result["manual_preparation_metrics"]=self.latest
        self.result["preparation_skipped"]=["lateral","roll"]
        self.result["vertical_required"]=True
        self.hold_here(obs)
        self.start_height(obs)
        self.height_good=0
        self.height_samples=[]
        self.height_limit=240

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        if self.phase!="height":
            return super().__call__(obs)
        self.total+=1; self.n+=1
        if not self.guard(obs): return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float)
        p=np.asarray(obs["base_pose_world"],float)
        if np.max(np.linalg.norm(p[:,:2]-self.base_goal,axis=1))>.025:
            if not getattr(self,"best_effort_dressing",False): self.fail("Manual base placement drift"); return a
            self.result["height_base_drift_advisory"]=True
        if np.max(abs(q[:,10]-self.q0[:,10]))>np.deg2rad(5):
            if not getattr(self,"best_effort_dressing",False): self.fail("Manual wrist orientation drift"); return a
            self.result["height_wrist_drift_advisory"]=True
        a=self.base_commands(obs,self.base_goal,.04)
        if self.n==1 or self.n%5==0:
            metrics=self.observe_rim(obs)
            valid=metrics is not None and all(s is not None for s in metrics["sides"])
            centered=False
            if valid:
                errors=np.array([self.hl[j,2]-s["center_m"] for j,s in enumerate(metrics["sides"])])
                margins=[min(self.hl[j,2]-s["lower_m"],s["upper_m"]-self.hl[j,2])
                         for j,s in enumerate(metrics["sides"])]
                centered=bool(min(margins)>=.005 and max(abs(errors))<=.012)
                if not centered:
                    for j,i in enumerate(self.side_order):
                        self.lift_target[i]=np.clip(q[i,3]+np.clip(errors[j],-.025,.025),
                                                    self.q0[i,3]-.12,self.q0[i,3]+.12)
                else:
                    self.lift_target=ctl[:,0].copy()
            else:
                self.lift_target=ctl[:,0].copy()
            settled=(max(abs(ctl[:,0]-q[:,3]))<.006 and
                     max(abs(np.asarray(obs["joint_velocity"])[:,3]))<.015 and
                     max(np.linalg.norm(np.asarray(obs["base_twist_world"])[:,:2],axis=1))<.015)
            self.height_good=self.height_good+1 if centered and settled else 0
            self.height_samples.append(dict(step=self.total,metrics=metrics,centered=centered,
                                            settled=bool(settled),consecutive=self.height_good,
                                            lift_m=q[:,3].tolist(),target_m=self.lift_target.tolist()))
            if self.height_good>=4:
                self.milestones.append(dict(step=self.total,phase="height_verified",metrics=metrics))
                self.result["vertical_alignment_verified"]=True
                self.start_advance(obs)
                return np.zeros_like(a)
        if self.n>=self.height_limit:
            if not getattr(self,"best_effort_dressing",False): self.fail("Required settled vertical alignment not attained"); return np.zeros_like(a)
            self.result["vertical_alignment_verified"]=False
            self.warn("Height budget exhausted; use attained posture")
            self.start_advance(obs); return np.zeros_like(a)
        for i in (0,1):
            a[i,3]=bounded_position(self.lift_target[i]-q[i,3],ctl[i,0]-q[i,3],1.54,.04,4.)
        if not self.sweep(obs,a):
            self.refresh(obs)
            if not self.sweep(obs,a):
                if getattr(self,"best_effort_dressing",False) and self.sweep(obs,np.zeros_like(a)):
                    self.warn("Height adjustment blocked; use attained posture")
                    self.result["vertical_alignment_verified"]=False
                    self.start_advance(obs); return np.zeros_like(a)
                self.fail("Observed obstruction during mandatory height adjustment")
                return np.zeros_like(a)
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out["height_samples"]=getattr(self,"height_samples",[])
        return out

def make_controller(params):
    return ManualHeightInsertion(params)
