"""Development-only rear-neckline approach from in front of the human.
Public RGB-D and same-episode human reference; no private load inputs.
"""
import numpy as np
from hem_regrasp_lift import HemRegraspLift
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle
from controller import bounded_position
from perception import gold_mask, blue_mask

class RearCollarLift(HemRegraspLift):
    def reset(self):
        super().reset()
        self.staging_log=[]
        self.stage_goal=None
        self.face_yaw=None
        self.retract_goal=None

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        i=self.helper
        p=np.asarray(obs["base_pose_world"],float)
        self.face_yaw=float(np.arctan2(self.R[1,1],self.R[1,0]))
        # Face the human from the open space in front of the hands,
        # not from behind the human or through the occupied arm corridor.
        self.stage_goal=self.origin[:2]-.80*self.R[1,:2]
        self.retract_goal=.03
        self.result.update(front_staging_world_xy=self.stage_goal.tolist(),
            facing_yaw_rad=self.face_yaw,target_kind="provisional rear neckline, not lower hem")
        self.change("disengage")

    def select(self,obs):
        # The helper now views the back of the shirt while facing the human.
        # Prefer a central, high, humanward gold return in that camera.
        i=self.helper; k=i+3
        prepared=self.mask.prepare(obs,runtime=True)
        if self.mask.runtime_hold: return None
        rgb=obs["rgb"][k]; z=obs["depth"][k,...,0]
        valid=np.asarray(obs["depth_valid"][k,...,0],bool)&np.isfinite(z)&(z>.08)&(z<8.)
        gold=gold_mask(rgb)
        v,u=np.nonzero(valid&(gold|blue_mask(rgb)))
        h,w=z.shape; f=w/(2*np.tan(np.deg2rad(self.hfov)/2)); d=z[v,u]
        p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
        pose=np.asarray(obs["base_pose_world"][i],float)
        p=(p@self.matrix[:3,:3].T+self.matrix[:3,3])@rotation_wxyz(pose[3:]).T+pose[:3]
        local=(p-self.origin)@self.R.T
        keep=(~self.grid.robot_mask(p,obs,prepared))&(abs(local[:,0])<.35)&(local[:,1]>-.45)&(local[:,1]<.48)&(local[:,2]>-.45)&(local[:,2]<.35)
        p=p[keep]; g=gold[v,u][keep]
        if not len(p): return None
        _,ix=np.unique(np.floor(p/.008).astype(int),axis=0,return_index=True)
        p=p[ix]; g=g[ix]
        q=p[g] if np.count_nonzero(g)>=5 else p
        l=(q-self.origin)@self.R.T
        # Soft ranking rather than exact collar segmentation: upper central,
        # humanward fabric, favor actual observed gold if available.
        center=0.
        zref=float(np.percentile(l[:,2],85))
        yref=float(np.percentile(l[:,1],75))
        score=2.5*abs(l[:,0]-center)+1.2*abs(l[:,2]-zref)+.7*abs(l[:,1]-yref)
        j=int(np.argmin(score))
        self.target_log.append(dict(step=self.total,camera=k,source="gold" if np.count_nonzero(g)>=5 else "blue_fallback",
            gold_voxels=int(g.sum()),fabric_voxels=len(p),selected_world_m=q[j].tolist(),
            selected_human_local_m=l[j].tolist(),center_error_m=float(abs(l[j,0]))))
        return q[j]

    def checked(self,obs,a):
        if not np.any(a[:,:8]): return a
        if self.sweep(obs,a): return a
        self.refresh(obs)
        if self.sweep(obs,a): return a
        i=self.helper
        for scale in (.5,.25):
            for axes in ((0,1,2,3,4,5,6,7),(0,1),(2,),(3,),(4,),(5,6,7),(5,),(6,),(7,)):
                b=np.zeros_like(a); b[:,8]=a[:,8]
                b[i,list(axes)]=a[i,list(axes)]*scale
                if np.any(b[i,:8]) and self.sweep(obs,b): return b
        self.blocked_actions+=1
        return np.zeros_like(a)

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        if self.phase not in ("disengage","back_out","front_align","face_human","wrist_neutral"):
            return super().__call__(obs)
        self.total+=1; self.n+=1
        i=self.helper
        if not bool(np.asarray(obs["gripper_close_command"]).reshape(2)[self.holder]):
            self.fail("Retained gripper opened"); return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        p=np.asarray(obs["base_pose_world"],float); q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float); pose=p[i]
        ext=float(q[i,4:8].sum())
        yawerr=wrap_angle(self.face_yaw-yaw_from_pose(pose))
        loc=(pose[:3]-self.origin)@self.R.T
        if self.n%10==0:
            self.staging_log.append(dict(step=self.total,phase=self.phase,base_human_local_m=loc.tolist(),
                extension_m=ext,yaw_error_rad=float(yawerr),base_goal_error_m=float(np.linalg.norm(self.stage_goal-pose[:2]))))
        if self.phase=="disengage":
            a[i,4]=bounded_position(self.retract_goal-ext,ctl[i,1]-ext,1.21,.16,4.)
            if ext<=.045 or self.n>=100:
                self.result["disengage_extension_m"]=ext
                self.change("back_out"); return np.zeros_like(a)
        elif self.phase=="back_out":
            # Retreat longitudinally before lateral centering or turning.
            delta=(-.80-loc[1])*self.R[1,:2]
            v=rotation_wxyz(pose[3:]).T@np.r_[delta,0.]
            a[i,:2]=np.clip(1.8*v[:2],-.22,.22)
            if abs(loc[1]+.80)<.035 or self.n>=140:
                self.change("front_align"); return np.zeros_like(a)
        elif self.phase=="front_align":
            delta=self.stage_goal-pose[:2]
            v=rotation_wxyz(pose[3:]).T@np.r_[delta,0.]
            a[i,:2]=np.clip(1.8*v[:2],-.20,.20)
            if np.linalg.norm(delta)<.035 or self.n>=140:
                self.change("face_human"); return np.zeros_like(a)
        elif self.phase=="face_human":
            a[i,2]=np.clip(1.3*yawerr,-.22,.22)
            if abs(yawerr)<.05 or self.n>=140:
                self.change("wrist_neutral"); return np.zeros_like(a)
        elif self.phase=="wrist_neutral":
            # Neutral yaw/pitch/roll gives the standard forward grasp posture.
            a[i,5:8]=np.clip(-.8*ctl[i,2:5],-.15,.15)
            if np.max(abs(ctl[i,2:5]))<.05 or self.n>=120:
                self.result.update(staging_error_m=float(np.linalg.norm(self.stage_goal-pose[:2])),
                    facing_error_rad=float(yawerr),staged_wrist_rad=ctl[i,2:5].tolist())
                self.change("locate"); return np.zeros_like(a)
        return self.checked(obs,a)

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out["staging_history"]=self.staging_log
        return out

def make_controller(params):
    return RearCollarLift(params)
