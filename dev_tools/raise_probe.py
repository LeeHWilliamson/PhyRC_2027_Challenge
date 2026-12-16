"""Development-only bilateral lift test after insertion; no threading verdict."""
import numpy as np
from bilateral_insertion import BilateralInsertion
from controller import bounded_position
from geometry import rotation_wxyz
from perception import blue_mask


class RaiseProbe(BilateralInsertion):
    def reset(self):
        super().reset()
        self.samples = []
        self.baseline = None

    def initialize(self, obs):
        super().initialize(obs)
        if self.phase == "failure":
            return
        self.params = self.cal
        self.slack_start = np.asarray(obs["base_pose_world"], float)[:, :2].copy()
        self.slack_delta = np.zeros((2, 2))
        self.slack_delta[self.side_order] = np.array([.02, -.02])[:, None]*self.R[0, :2]
        self.result.update(slack_requested_m=.02, lift_requested_m=.05,
                           limitation="Visible patch statistics, not tracked material points or threading proof")
        self.change("baseline")

    def status(self, obs):
        if self.phase == "init":
            self.initialize(obs)
        return self.phase if self.phase in ("failure", "unverified") else "running"

    def sample(self, obs):
        # Fixed cached hand centers; do not refit to potentially occluded hands.
        grips = self.measure(obs)[0]
        prepared = self.mask.prepare(obs, runtime=True)
        clouds = []
        for i in (0, 1):
            k = i+3
            z = obs["depth"][k,...,0]
            v,u = np.nonzero(blue_mask(obs["rgb"][k]) &
                obs["depth_valid"][k,...,0].astype(bool) & np.isfinite(z) & (z>.08) & (z<8.))
            h,w = z.shape
            f = w/(2*np.tan(np.deg2rad(self.hfov)/2))
            d = z[v,u]
            q = np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
            p = obs["base_pose_world"][i]
            q = (q@self.matrix[:3,:3].T+self.matrix[:3,3])@rotation_wxyz(p[3:]).T+p[:3]
            clouds.append(q[~self.grid.robot_mask(q,obs,prepared)])
        hands = []
        for j,h in enumerate(self.hl):
            regions = {}
            for label,cloud in zip(("3","4","merged"),clouds+[np.concatenate(clouds)]):
                q = (cloud-self.origin)@self.R.T-h
                q = q[(abs(q[:,0])<=.08)&(abs(q[:,1])<=.14)&(abs(q[:,2])<=.18)]
                if len(q):
                    _,ix=np.unique(np.floor(q/.005).astype(int),axis=0,return_index=True)
                    q=q[ix]
                regions[label]=dict(count=len(q), z_quantiles_m=np.percentile(q[:,2],[10,50,90]).tolist() if len(q)>=6 else None)
            hands.append(dict(side_index=j,robot=int(self.side_order[j]),regions=regions))
        row=dict(step=self.total,phase=self.phase,grips_world_m=grips.tolist(),hands=hands)
        if self.baseline is not None:
            row["grip_rise_m"]=(grips[:,2]-np.asarray(self.baseline["grips_world_m"])[:,2]).tolist()
            for j,hand in enumerate(hands):
                for key,region in hand["regions"].items():
                    old=self.baseline["hands"][j]["regions"][key]["z_quantiles_m"]
                    new=region["z_quantiles_m"]
                    region["delta_z_quantiles_m"]=(np.asarray(new)-old).tolist() if old is not None and new is not None else None
        self.samples.append(row)
        return row

    def __call__(self, obs):
        zero=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return zero
        self.total+=1; self.n+=1
        if not self.guard(obs): return zero
        self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return zero
        p=np.asarray(obs["base_pose_world"],float)
        v=np.asarray(obs["base_twist_world"],float)
        q=np.asarray(obs["joint_position"],float)[:,3]
        ctl=np.asarray(obs["controller_target"],float)[:,0]
        grips=self.measure(obs)[0]
        coast=zero.copy()
        for i in (0,1):
            coast[i,:2]=(rotation_wxyz(p[i,3:]).T@v[i,:3])[:2]/.616
            coast[i,2]=v[i,5]/2.86
        if not self.sweep(obs,coast):
            if self.phase in ("slack","baseline","settle"):
                self.result["slack_blocker"]=self.last_collision
                self.result["slack_outcome"]="measured sweep veto; attempt raise after neutral settle"
                if self.phase!="settle": self.change("settle")
                if self.n>=40:
                    self.fail("Measured motion still blocked after settling")
                return zero
            self.fail("Measured motion veto"); return zero
        if self.n==1 or self.total%5==0:
            self.sample(obs)
        if self.phase=="baseline":
            if self.n>=10:
                self.change("slack")
            return zero
        if self.phase=="slack":
            error=self.slack_start+self.slack_delta-p[:,:2]
            if np.max(np.linalg.norm(error,axis=1))<.003 or self.n>=60:
                self.result["slack_outcome"]="target reached" if self.n<60 else "time budget"
                self.change("settle"); return zero
            a=self.base_commands(obs,self.slack_start+self.slack_delta,.025)
            if not self.sweep(obs,a):
                self.result.update(slack_outcome="command veto; proceed to raise",slack_blocker=self.last_collision)
                self.change("settle"); return zero
            return a
        if self.phase=="settle":
            if self.n>=10 and np.max(np.linalg.norm(v[:,:2],axis=1))<.015 and np.max(abs(v[:,5]))<.03:
                self.result["actual_slack_inward_m"]=(((p[:,:2]-self.slack_start)@self.R[0,:2])[self.side_order]*[1,-1]).tolist()
                self.baseline=self.sample(obs)
                self.lift_start=grips[:,2].copy()
                self.change("raise")
            elif self.n>=40:
                self.fail("Base did not settle")
            return zero
        if self.phase=="raise":
            rise=grips[:,2]-self.lift_start
            gap=.05-rise
            self.result["actual_lift_m"]=rise.tolist()
            if np.all(gap<=.003) or self.n>=120:
                self.result["lift_outcome"]="target reached" if np.all(gap<=.003) else "time budget"
                self.change("hold"); return zero
            a=zero.copy()
            for i in (0,1):
                a[i,3]=max(0.,bounded_position(gap[i],ctl[i]-q[i],1.54,.025/1.54))
            if not self.sweep(obs,a):
                self.result.update(lift_outcome="command veto",lift_blocker=self.last_collision)
                self.change("hold"); return zero
            return a
        if self.phase=="hold":
            self.result["actual_lift_m"]=(grips[:,2]-self.lift_start).tolist()
            if self.n>=40:
                self.sample(obs)
                self.change("unverified")
            return zero
        self.fail("Unexpected phase"); return zero

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out.update(raise_samples=self.samples,raise_baseline=self.baseline,threading_verified=False)
        return out


def make_controller(params):
    return RaiseProbe(params)
