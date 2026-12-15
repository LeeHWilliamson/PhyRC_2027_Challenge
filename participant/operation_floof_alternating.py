"""Simulation-only alternating traversal, using public observations.
No shoulder success claim; no changes to native contacts or compliance.
"""
import numpy as np
from operation_floof_direct_strafe import OperationFloofDirectStrafe
from dressing_collision import DISTAL

class OperationFloofAlternating(OperationFloofDirectStrafe):
    best_effort_dressing=True
    def __init__(self,params):
        self.first=int(params.get("alternate_first",0))
        self.window=float(params.get("alternate_window_s",1.))
        self.min_progress=float(params.get("alternate_min_progress_m",.025))
        if self.first not in (0,1) or not 1.<=self.window<=2 or not .005<=self.min_progress<=.05:
            raise ValueError("Invalid alternating traversal parameters")
        super().__init__(params)

    def reset(self):
        super().reset()
        self.active=self.first
        self.turn_start=None
        self.turn_grasp=None
        self.last_turn_progress=[None,None]
        self.turn_log=[]

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        self.result.update(strategy="alternating strafe",first_robot=self.first,
            alternate_window_s=self.window,alternate_min_progress_m=self.min_progress,
            contact_policy="Distal contacts inside either estimated arm corridor advisory regardless of RGB")

    def advisory_hand_hit(self,i,name,j,dt,prospective):
        if name not in DISTAL or self.phase not in ("traverse","release_pull","settle"): return False
        d=(self.points[j]-self.origin)@self.R.T
        # Broad bilateral arm corridor, deliberately independent of skin color.
        # Exclude points near head/torso beyond the arm traversal corridor.
        if min(abs(d[0]-self.hl[:,0]))>.14 or not -.12<=d[1]<=.39 or not -.27<=d[2]<=.13:
            return False
        self.contact_advisory_count+=1
        if len(self.contact_advisories)<500:
            self.contact_advisories.append(dict(step=self.total,phase=self.phase,robot=i,
                component=name,horizon_s=dt,rgb=self.memory_rows[j].get("rgb"),
                source=self.sources[j].tolist(),point_world_m=self.points[j].tolist()))
        return True

    def _motion(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        now=float(obs["simulation_time_s"])
        if not self.guard_traversal(obs,now): return a
        if self.total-self.last_map>=3: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        p=np.asarray(obs["base_pose_world"],float)
        lateral=(p[:,:2]-self.start_xy)@self.R[0,:2]
        m,_,_=self.measure(obs)
        progress=m@self.R[1]
        if self.phase=="settle":
            if now-self.settle_time>=1.: self.change("complete")
            return a
        if self.phase=="traverse":
            if self.turn_start is None:
                self.turn_start=now; self.turn_grasp=progress.copy()
            elapsed=now-self.turn_start
            delta=progress-self.turn_grasp
            # Give each side a bounded turn. Switch sooner only after
            # enough time to observe real progress; never count a veto.
            if elapsed>=self.window-1e-7:
                i=self.active
                self.last_turn_progress[i]=float(delta[i])
                self.turn_log.append(dict(step=self.total,robot=i,duration_s=elapsed,
                    grasp_progress_m=delta.tolist(),base_progress_m=((p[:,:2]-self.start_xy)@self.R[1,:2]).tolist()))
                # Require two seconds of alternating attempts without
                # useful advancement on either side before selective release.
                if (len(self.turn_log)>=2 and all(v is not None and v<self.min_progress for v in self.last_turn_progress)
                        and sum(t["duration_s"] for t in self.turn_log[-2:])>=2.-1e-6):
                    self.release_robot=int(np.argmin(self.last_turn_progress))
                    self.release_time=now
                    self.result["release_trigger"]=dict(step=self.total,robot=self.release_robot,
                        last_turn_progress_m=self.last_turn_progress.copy())
                    self.change("release_pull")
                else:
                    self.active=1-i
                    self.turn_start=now; self.turn_grasp=progress.copy()
            if now-self.start_time>=20. and self.phase=="traverse":
                self.release_robot=int(np.argmin([v if v is not None else float("inf") for v in self.last_turn_progress]))
                self.release_time=now
                self.result["release_trigger"]=dict(step=self.total,robot=self.release_robot,
                    last_turn_progress_m=self.last_turn_progress.copy(),reason="traversal_budget_best_effort")
                self.change("release_pull")
            if self.phase=="traverse":
                a[self.active,:3]=super().traversal_base_action(obs,self.active,lateral)
        if self.phase=="release_pull":
            i=self.release_robot
            if now-self.release_time>=2.:
                if bool(np.asarray(obs["gripper_close_command"]).reshape(2)[i]):
                    self.fail("Selective release command not accepted"); return a
                self.settle_time=now; self.change("settle"); return a
            a[i,8]=-1.
            a[1-i,:3]=super().traversal_base_action(obs,1-i,lateral)
        if not self.sweep(obs,a):
            self.refresh(obs)
            if not self.sweep(obs,a):
                self.result.setdefault("rigid_vetoes",[]).append(dict(step=self.total,phase=self.phase,collision=self.last_collision))
                # Veto motion, not the experiment. Try the other side on its
                # next scheduled turn; keep release intent if already chosen.
                a[:,:8]=0.
                return a
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out.update(alternating_turns=self.turn_log,active_robot=self.active,
                   last_turn_progress_m=self.last_turn_progress)
        return out

def make_controller(params):
    # Two full one-second turns are needed for the release test.
    params=dict(params)
    params.setdefault("alternate_window_s",1.)
    return OperationFloofAlternating(params)
