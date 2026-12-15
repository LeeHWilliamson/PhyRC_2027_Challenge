"""Development probe: keep the support elevated while its partner regrasps.
Public RGB-D only. No pulling until a separate experiment.
"""
import numpy as np
from hem_regrasp_lift import HemRegraspLift
from geometry import rotation_wxyz
from perception import gold_mask
from controller import bounded_position

class CentralHemRegrasp(HemRegraspLift):
    def __init__(self,params):
        self.support=int(params.get("lift_robot",0))
        if self.support not in (0,1):
            raise ValueError("Invalid support robot")
        super().__init__(params)

    def reset(self):
        super().reset()
        self.release_ticks=0
        self.retract_start=None
        self.retract_goal=None
        self.release_failed=False

    def status(self,obs):
        if self.phase=="init":
            self.phase="release_partner"
        if self.phase=="release_partner":
            return "running"
        return super().status(obs)

    def select(self,obs):
        prepared=self.mask.prepare(obs,runtime=True)
        if self.mask.runtime_hold: return None
        poses=np.asarray(obs["base_pose_world"],float)
        points=[]; sources=[]
        for i in (0,1):
            k=i+3
            rgb=obs["rgb"][k]
            z=np.asarray(obs["depth"][k,...,0],float)
            valid=np.asarray(obs["depth_valid"][k,...,0],bool)&np.isfinite(z)&(z>.08)&(z<8.)
            v,u=np.nonzero(valid&gold_mask(rgb))
            h,w=z.shape; f=w/(2*np.tan(np.deg2rad(self.hfov)/2))
            d=z[v,u]
            p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
            p=(p@self.matrix[:3,:3].T+self.matrix[:3,3])@rotation_wxyz(poses[i,3:]).T+poses[i,:3]
            keep=~self.grid.robot_mask(p,obs,prepared)
            points.append(p[keep]); sources.append(np.column_stack((np.full(len(u),k),u,v))[keep])
        p=np.concatenate(points); src=np.concatenate(sources)
        l=(p-self.origin)@self.R.T
        # Gold trim in the vicinity of the two hands, not the raised support.
        keep=(abs(l[:,0])<.40)&(l[:,1]>-.35)&(l[:,1]<.35)&(l[:,2]>-.40)&(l[:,2]<.18)
        p,l,src=p[keep],l[keep],src[keep]
        if not len(p): return None
        _,ix=np.unique(np.floor(p/.008).astype(int),axis=0,return_index=True)
        p,l,src=p[ix],l[ix],src[ix]
        m,_,_=self.measure(obs)
        # Prefer center between hands and lower lip, with a soft reach preference.
        center=float(np.mean(self.hl[:,0]))
        ids=np.flatnonzero(abs(l[:,0]-center)<.10)
        if not len(ids): ids=np.arange(len(p))
        zref=float(np.percentile(l[ids,2],30))
        score=2.*abs(l[ids,0]-center)+.8*abs(l[ids,2]-zref)+.25*np.linalg.norm(p[ids]-m[self.helper],axis=1)
        j=int(ids[np.argmin(score)])
        self.target_log.append(dict(step=self.total,source="central_gold_hem",
            gold_voxels=len(p),central_voxels=len(ids),selected_world_m=p[j].tolist(),
            selected_human_local_m=l[j].tolist(),camera=int(src[j,0]),
            selected_uv=[int(src[j,1]),int(src[j,2])],center_error_m=float(abs(l[j,0]-center))))
        return p[j]

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        partner=1-self.support
        if self.phase=="release_partner":
            self.release_ticks+=1
            closed=np.asarray(obs["gripper_close_command"],bool).reshape(2)
            if not closed[self.support] or self.release_ticks>=60:
                self.release_failed=True
                self.fail("Support grip lost or partner release not accepted")
                return a
            a[partner,8]=-1.
            if self.release_ticks>=12 and not closed[partner]:
                self.initialize(obs)
                if self.phase!="failure":
                    self.retract_start=float(np.asarray(obs["joint_position"])[partner,4:8].sum())
                    self.retract_goal=max(0.,self.retract_start-.08)
                    self.change("hem_disengage")
            return a
        if self.phase=="hem_disengage":
            self.total+=1; self.n+=1
            if not bool(np.asarray(obs["gripper_close_command"]).reshape(2)[self.support]):
                self.fail("Support grip lost"); return a
            if self.total-self.last_map>=5: self.refresh(obs)
            if self.mask.runtime_hold:
                self.fail("Runtime FK mismatch"); return a
            ext=float(np.asarray(obs["joint_position"])[partner,4:8].sum())
            ctl=float(np.asarray(obs["controller_target"])[partner,1])
            if ext-self.retract_goal<=.005 or self.n>=60:
                self.result["disengage_retraction_m"]=self.retract_start-ext
                self.change("locate"); return a
            a[partner,4]=bounded_position(self.retract_goal-ext,ctl-ext,1.21,.10,4.)
            return self.checked(obs,a)
        # Existing grasp approach with rigid checks; no lift after closure.
        a=super().__call__(obs)
        if self.phase=="lift":
            self.lift_start=None
            self.result["completion"]="Hem closure completed; no lift or pull requested"
            self.change("hold")
        return a

    def diagnostics(self,obs):
        if self.release_failed:
            return dict(phase=self.phase,release_ticks=self.release_ticks,
                        limitation="Release failed before hem initialization")
        out=super().diagnostics(obs)
        out.update(release_ticks=self.release_ticks,requested_lift_m=0.,
            helper_close_intent=bool(np.asarray(obs["gripper_close_command"]).reshape(2)[1-self.support]),
            limitation="Central gold hem candidate; retention requires visual confirmation")
        return out

def make_controller(params):
    return CentralHemRegrasp(params)
