"""Development-only prepositioned bilateral garment acquisition.

Reuse the public-observation suspended grasp controller, but never release
the original holder. A small arm-only retraction probes bilateral retention.
Visual proximity is a proxy, not proof of attachment or opening area.
"""
import numpy as np
from suspended_grasp import SuspendedGrasp
from controller import Stable
from perception import blue_mask
from geometry import rotation_wxyz


class BilateralGrasp(SuspendedGrasp):
    def __init__(self, params):
        p = dict(params)
        p["prepositioned"] = True
        p.setdefault("close_delay_m", .09)
        p.setdefault("penetration_m", .035)
        self.extra = float(p.get("bilateral_extra_retract_m", .02))
        if not 0 <= self.extra <= .04:
            raise ValueError("Extra retraction must be within 0-40 mm")
        super().__init__(p)

    def change(self, phase):
        # Parent's verified-grasp transition is intercepted before release.
        super().change("bilateral_prepare" if phase == "release" else phase)

    def pair_evidence(self, obs):
        p = self.points(obs, blue_mask)
        mids = np.array([self.mid(obs, i) for i in (0,1)])
        counts = [int(np.count_nonzero(np.linalg.norm(p-m,axis=1)<.11)) for m in mids]
        span = float(np.linalg.norm(mids[0]-mids[1]))
        return mids, counts, span

    def valid_pair(self, obs, counts):
        return all(self.closed(obs,i) and counts[i]>=18 for i in (0,1))

    def status(self, obs):
        if self.phase == "init":
            self.initialize(obs)
            if self.phase != "failure":
                self.base_initial = np.asarray(obs["base_pose_world"]).copy()
                self.result["bilateral"] = True
        if self.phase == "success":
            _, counts, span = self.pair_evidence(obs)
            if not self.valid_pair(obs,counts) or abs(span-self.span_goal)>.025:
                self.fail("Bilateral retention or span lost during settling")
        return self.phase if self.phase in ("success","failure") else "running"

    def __call__(self, obs):
        a = np.zeros((2,9), np.float32)
        if self.status(obs) != "running":
            return a
        i, h = self.robot, self.holder
        # Keep both bases and original holder stationary throughout.
        poses = np.asarray(obs["base_pose_world"])
        if (np.max(np.linalg.norm(poses[:,:2]-self.base_initial[:,:2],axis=1))>.025
                or np.max(np.abs(poses[:,2]-self.base_initial[:,2]))>.025
                or any(rotation_wxyz(p[3:])[2,2]<.995 for p in poses)
                or not self.closed(obs,h)
                or np.linalg.norm(self.mid(obs,h)-self.holder_mid)>.05
                or np.max(np.abs(obs["controller_target"][h,:5]-self.holder_ctl))>.02):
            self.fail("Stationary base/primary grasp guard")
            return a
        if not self.phase.startswith("bilateral_"):
            # Record separation before the inherited 35 mm tension probe.
            if self.phase=="tension" and self.n==0:
                self.result["span_before_initial_probe_m"] = self.pair_evidence(obs)[2]
            a = super().__call__(obs)
            a[:,:3] = 0.
            a[h,8] = 1.
            if self.phase in ("release","post_release_lift","retain"):
                self.fail("Unexpected handoff phase")
                return np.zeros_like(a)
            return a

        a[:,8] = 1.
        self.n += 1
        mids, counts, span = self.pair_evidence(obs)
        if self.phase=="bilateral_prepare":
            if not self.valid_pair(obs,counts):
                self.fail("Insufficient bilateral evidence at start of stretch")
                return a
            delta = mids[i,:2]-mids[h,:2]
            norm = np.linalg.norm(delta)
            alignment = float(delta@self.out/max(norm,1e-8))
            self.result.update(span_before_extra_m=span, outward_alignment=alignment,
                               requested_extra_retract_m=self.extra)
            if norm<.12 or alignment<.5:
                self.fail("Retraction would not reliably increase grasp separation")
                return a
            self.reference(obs)
            self.stretch_goal = mids[i]+np.r_[self.extra*self.out,0.]
            self.span_goal = float(np.linalg.norm(self.stretch_goal-mids[h]))
            self.loss = Stable(12)
            self.change("bilateral_stretch")
        elif self.phase=="bilateral_stretch":
            if self.loss.update(not self.valid_pair(obs,counts)):
                self.fail("Visual evidence lost during bilateral stretch")
            elif span>self.span_goal+.035:
                self.fail("Span exceeded intended stretch")
            elif self.stable.update(self.position(obs,a,self.stretch_goal,.025) and abs(span-self.span_goal)<.018 and self.valid_pair(obs,counts)):
                self.change("bilateral_hold")
                self.stable=Stable(60)
                a[:,:8]=0.
            elif self.n>240:
                self.fail("Bilateral stretch did not converge")
        elif self.phase=="bilateral_hold":
            if self.stable.update(self.valid_pair(obs,counts) and abs(span-self.span_goal)<.018):
                self.result["held_span_m"]=span
                self.change("success")
            elif self.n>160:
                self.fail("Could not sustain three seconds of bilateral retention")
        return a

    def diagnostics(self, obs):
        out=super().diagnostics(obs)
        if self.robot is not None:
            mids,counts,span=self.pair_evidence(obs)
            out.update(gripper_midpoints_world_m=mids.tolist(),
                       near_blue_points_by_robot=counts,
                       gripper_span_m=span)
        return out


def make_controller(params):
    return BilateralGrasp(params)
