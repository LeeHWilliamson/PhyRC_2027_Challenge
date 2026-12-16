"""Development-only aperture experiment. No insertion, release or regrasp."""
import numpy as np
from bilateral_insertion import BilateralInsertion, local_metrics
from insertion_alignment import measure_alignment, section
from controller import bounded_position
from geometry import rotation_wxyz


def rank(row, side=None):
    """Rank visible rim envelopes, not certified free aperture."""
    m = row.get("garment_metrics")
    if not m or any(s is None for s in m["sides"]):
        return None
    h = [s["height_m"] for s in m["sides"]]
    return min(h) if side is None else h[side] + .25*h[1-side]


class ApertureProbe(BilateralInsertion):
    def reset(self):
        super().reset()
        self.samples = []
        self.stage = "slack"
        self.index = 0
        self.best = None
        self.target_side = None
        self.pending = None
        self.outcome = None

    def initialize(self, obs):
        super().initialize(obs)
        if self.phase == "failure":
            return
        self.start = np.asarray(obs["base_pose_world"], float)[:, :2].copy()
        self.start_rolls = np.asarray(obs["joint_position"], float)[:, 10].copy()
        self.start_grips = self.measure(obs)[0].copy()
        self.jobs = [(f"slack_{cm:02d}", self.slack_goal(cm/100), self.start_rolls.copy())
                     for cm in range(6)]
        self.result.update(limitation="Visible gold-rim envelope, not certified free aperture or threading",
                           aperture_target_m=[.06,.08],
                           ranking="Garment-relative quarter-width sections; hand coverage diagnostic only",
                           stagger_method="Retract opposite gripper; never command approach toward hands",
                           no_release=True)
        self.next_job()

    def slack_goal(self, d):
        goal = self.start.copy()
        goal[self.side_order] += np.array([d,-d])[:,None]*self.R[0,:2]
        return goal

    def status(self, obs):
        if self.phase == "init":
            self.initialize(obs)
        return self.phase if self.phase in ("failure","unverified") else "running"

    def next_job(self):
        self.label, self.goal, self.roll_goal = self.jobs[self.index]
        self.outcome = "target reached"
        self.change("move_"+self.label)

    def read_sample(self, obs):
        m = None
        depth = None
        garment = None
        garment_sections = None
        coverage = None
        error = None
        try:
            _, p, h, g = measure_alignment(obs,self.cal,self.rim_model,self.hands)
            m = local_metrics(p,h)
            depth = [section(p,x[0],band=.045) for x in h]
            coverage = [float(h[0,0]-m["bounds_m"][0]),float(m["bounds_m"][1]-h[1,0])]
            # Sample at 25% and 75% of the observed hem width, independent of hand alignment.
            lo, hi = m["bounds_m"]
            x = lo + np.array([.25,.75])*(hi-lo)
            refs = np.column_stack((x,np.zeros(2),np.full(2,np.median(p[:,2]))))
            garment = local_metrics(p,refs)
            garment_sections = [section(p,v,band=.045) for v in x]
            garment["section_x_m"] = x.tolist()
        except (ValueError,StopIteration) as exc:
            error = str(exc)
        poses = np.asarray(obs["base_pose_world"],float)[:,:2].copy()
        rolls = np.asarray(obs["joint_position"],float)[:,10].copy()
        grips = self.measure(obs)[0]
        return dict(label=self.label,stage=self.stage,step=self.total-1,
                    outcome=self.outcome,metrics=m,sections=depth,
                    garment_metrics=garment,garment_sections=garment_sections,
                    lateral_coverage_m=coverage,error=error,
                    bases_world_xy=poses.tolist(),roll_rad=rolls.tolist(),
                    actual_base_delta_local_m=((poses-self.start)@self.R[:2,:2].T).tolist(),
                    actual_grip_delta_local_m=((grips-self.start_grips)@self.R.T).tolist(),
                    grip_span_m=float(np.linalg.norm(grips[1,:2]-grips[0,:2])),
                    blocker=self.pending)

    def finish_sample(self, obs):
        row = self.read_sample(obs)
        self.samples.append(row)
        side = None if self.stage=="slack" else self.target_side
        score = rank(row,side)
        row["score_m"] = score
        if self.stage == "restore":
            self.result["restored_configuration"] = row
            self.change("unverified")
            return
        if score is not None and (self.best is None or score>self.best["score_m"]):
            self.best = row
        # Unknown optical measurements are not motion failures. Keep sampling
        # the bounded sweep; only rank configurations with usable measurements.
        stop = row["outcome"]!="target reached"
        self.pending = None
        self.index += 1
        if not stop and self.index<len(self.jobs):
            self.next_job()
            return
        if self.best is None:
            self.fail("No measurable garment-relative aperture configuration in sweep")
            return
        best = self.best
        self.result["best_"+self.stage] = best
        base = np.asarray(best["bases_world_xy"])
        rolls = np.asarray(best["roll_rad"])
        if self.stage=="slack":
            self.target_side = int(np.argmin([s["height_m"] for s in best["garment_metrics"]["sides"]]))
            self.result["target_side_index"] = self.target_side
            self.stage = "stagger"
            partner = int(self.side_order[1-self.target_side])
            self.jobs = [("stagger_00",base.copy(),rolls.copy())]
            # Relative lead without pushing either robot closer to a hand.
            for cm in (3,6,9):
                goal = base.copy()
                goal[partner] -= cm/100*self.R[1,:2]
                self.jobs.append((f"stagger_{cm:02d}",goal,rolls.copy()))
        elif self.stage=="stagger":
            self.stage = "wrist"
            i = int(self.side_order[self.target_side])
            self.jobs = [("wrist_00",base.copy(),rolls.copy())]
            lo,hi = self.roll_limits + np.array([.035,-.035])
            for deg,label in ((15,"plus15"),(-15,"minus15"),(30,"plus30"),(-30,"minus30")):
                r=rolls.copy()
                r[i]=np.clip(r[i]+np.deg2rad(deg),lo,hi)
                if abs(r[i]-rolls[i])>np.deg2rad(3):
                    self.jobs.append(("wrist_"+label,base.copy(),r))
        else:
            self.stage = "restore"
            self.jobs = [("restore_best",base.copy(),rolls.copy())]
        self.index=0
        self.best=None
        self.next_job()

    def __call__(self, obs):
        zero=np.zeros((2,9),np.float32)
        if self.status(obs)!="running":
            return zero
        self.total+=1
        self.n+=1
        if not self.guard(obs):
            return zero
        if self.total-self.last_map>=5:
            self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch")
            return zero
        p=np.asarray(obs["base_pose_world"],float)
        v=np.asarray(obs["base_twist_world"],float)
        q=np.asarray(obs["joint_position"],float)[:,10]
        ctl=np.asarray(obs["controller_target"],float)[:,4]
        coast=zero.copy()
        for i in (0,1):
            coast[i,:2]=(rotation_wxyz(p[i,3:]).T@v[i,:3])[:2]/.616
            coast[i,2]=v[i,5]/2.86
        if not self.sweep(obs,coast):
            self.fail("Measured-motion sweep veto")
            return zero
        if self.phase.startswith("sample_"):
            self.finish_sample(obs)
            return zero
        if self.phase.startswith("settle_"):
            quiet=(np.max(np.linalg.norm(v[:,:2],axis=1))<.012 and
                   np.max(abs(v[:,5]))<.03 and
                   np.max(abs(ctl-q))<np.deg2rad(3))
            if self.n>=15 and quiet:
                self.change("sample_"+self.label)
            elif self.n>=60:
                self.fail("Configuration failed to settle")
            return zero
        if self.phase.startswith("move_"):
            arrived=(np.max(np.linalg.norm(self.goal-p[:,:2],axis=1))<.003 and
                     np.max(abs(self.roll_goal-q))<np.deg2rad(2))
            if arrived or self.n>=180:
                if not arrived:
                    self.outcome="motion time budget"
                self.change("settle_"+self.label)
                return zero
            a=self.base_commands(obs,self.goal,.025)
            for i in (0,1):
                a[i,7]=bounded_position(self.roll_goal[i]-q[i],ctl[i]-q[i],5.5,.08,4.)
            if not self.sweep(obs,a):
                self.pending=self.last_collision
                self.outcome="command sweep veto"
                self.change("settle_"+self.label)
                return zero
            return a
        self.fail("Unexpected probe phase")
        return zero

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out.update(aperture_samples=self.samples,threading_verified=False)
        return out


def make_controller(params):
    return ApertureProbe(params)
