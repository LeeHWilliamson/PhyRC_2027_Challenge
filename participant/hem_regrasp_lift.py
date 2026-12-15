"""Development stage: one released robot regrasping visible lower hem.
Only public observations; no strain telemetry used for actions or targets.
"""
import numpy as np
from bilateral_insertion import BilateralInsertion
from insertion_alignment import frame
from occupancy_nav import Grid
from geometry import rotation_wxyz
from perception import gold_mask, blue_mask
from dressing_collision import DISTAL, cloth_mask
from controller import bounded_position

class HemRegraspLift(BilateralInsertion):
    def __init__(self,params):
        self.lift_distance=float(params.get("hem_lift_m",.18))
        self.approach_budget=int(params.get("hem_approach_ticks",240))
        super().__init__(params)

    def reset(self):
        super().reset()
        self.helper=None
        self.goal=None
        self.target_log=[]
        self.motion_log=[]
        self.advisories=0
        self.blocked_actions=0
        self.best_error=None
        self.best_step=0
        self.lift_start=None

    def initialize(self,obs):
        closed=np.asarray(obs["gripper_close_command"],bool).reshape(2)
        if closed.sum()!=1:
            self.fail("Expected one retained and one released gripper"); return
        self.holder=int(np.flatnonzero(closed)[0])
        self.helper=1-self.holder
        self.robot=self.helper
        m,_,_=self.measure(obs)
        self.m0=m.copy()
        self.center=m[:,:2].mean(0)
        self.pose0=np.asarray(obs["base_pose_world"],float).copy()
        self.q0=np.asarray(obs["joint_position"],float).copy()
        self.ctl0=np.asarray(obs["controller_target"],float).copy()
        hands=np.asarray([h["center_world_m"] for h in sorted(self.hands["hands"],key=lambda h:h["side"])],float)
        self.origin,self.R=frame(hands,np.asarray(self.hands["head_proxy_world_m"],float))
        self.hl=(hands-self.origin)@self.R.T
        self.grid=Grid(self.center,res=.05,half=3.,local_height_aware=True)
        self.grid.robot_geometry=self.mask
        self.grid.fabric_mask_fn=cloth_mask
        self.refresh(obs)
        self.result.update(helper=self.helper,holder=self.holder,requested_lift_m=self.lift_distance,
            limitation="Best-effort grasp and lift; fabric retention and dressing not verified")
        self.change("locate")

    def select(self,obs):
        prepared=self.mask.prepare(obs,runtime=True)
        if self.mask.runtime_hold: return None
        poses=np.asarray(obs["base_pose_world"],float)
        m,_,_=self.measure(obs)
        points=[]; colors=[]
        for i in (0,1):
            k=i+3
            rgb=obs["rgb"][k]; z=obs["depth"][k,...,0]
            valid=np.asarray(obs["depth_valid"][k,...,0],bool)&np.isfinite(z)&(z>.08)&(z<8.)
            gold=gold_mask(rgb)
            v,u=np.nonzero(valid&(gold|blue_mask(rgb)))
            h,w=z.shape; f=w/(2*np.tan(np.deg2rad(self.hfov)/2)); d=z[v,u]
            p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
            p=(p@self.matrix[:3,:3].T+self.matrix[:3,3])@rotation_wxyz(poses[i,3:]).T+poses[i,:3]
            keep=~self.grid.robot_mask(p,obs,prepared)
            points.append(p[keep]); colors.append(gold[v,u][keep])
        p=np.concatenate(points); g=np.concatenate(colors)
        local=(p-self.origin)@self.R.T
        # Search garment-sized neighborhood of the retained grasp and hands.
        keep=(np.linalg.norm(p-m[self.holder],axis=1)<.85)&(abs(local[:,0])<.65)&(local[:,1]>-.65)&(local[:,1]<.45)&(local[:,2]>-.75)&(local[:,2]<.25)
        p=p[keep]; g=g[keep]
        if not len(p): return None
        _,ix=np.unique(np.floor(p/.008).astype(int),axis=0,return_index=True)
        p=p[ix]; g=g[ix]
        gold=p[g]
        q=gold if len(gold)>=5 else p
        source="gold" if len(gold)>=5 else "blue_fallback"
        l=(q-self.origin)@self.R.T
        bounds=np.percentile(l[:,0],[5,95])
        center=float(bounds.mean())
        # Prefer central lower rim returns, not the upper lip or empty centroid.
        central=l[np.abs(l[:,0]-center)<=max(.04,.20*float(np.ptp(bounds)))]
        if not len(central): central=l
        z=float(np.percentile(central[:,2],25))
        low=central[central[:,2]<=np.median(central[:,2])]
        y=float(np.median(low[:,1]))
        ideal=np.array([center,y,z])
        score=np.linalg.norm((l-ideal)*np.array([2.,1.,1.]),axis=1)
        j=int(np.argmin(score))
        target=q[j]
        self.target_log.append(dict(step=self.total,source=source,gold_voxels=len(gold),fabric_voxels=len(p),
            lateral_bounds_m=bounds.tolist(),ideal_world_m=(self.origin+ideal@self.R).tolist(),
            selected_world_m=target.tolist(),center_error_m=float(abs(l[j,0]-center))))
        return target

    def advisory_hand_hit(self,i,name,j,dt,prospective):
        if name not in DISTAL: return False
        d=(self.points[j]-self.origin)@self.R.T
        if min(abs(d[0]-self.hl[:,0]))>.14 or not -.12<=d[1]<=.39 or not -.27<=d[2]<=.13:
            return False
        self.advisories+=1
        return True

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="failure": return "failure"
        if self.phase=="complete": return "unverified"
        return "running"

    def motion(self,obs,goal):
        a=np.zeros((2,9),np.float32)
        i=self.helper
        p=np.asarray(obs["base_pose_world"],float)
        q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float)
        m,_,_=self.measure(obs)
        e=goal-m[i]
        # Use actual FK derivative of telescoping extension, not assumed wrist direction.
        trial=q.copy(); trial[i,4:8]+=.0025
        direction=(self.tip_fk(trial,p)[i]-self.tip_fk(q,p)[i])/.01
        xy=direction[:2]; norm=float(xy@xy)
        ext=float(q[i,4:8].sum())
        delta=float(e[:2]@xy/max(norm,1e-8))
        # Prefer using available arm travel; residual is handled by local base translation.
        delta=float(np.clip(delta,-ext,max(0.,.46-ext)))
        residual=e[:2]-delta*xy
        a[i,4]=bounded_position(delta,ctl[i,1]-ext,1.21,.12,3.)
        a[i,3]=bounded_position(e[2],ctl[i,0]-q[i,3],1.54,.12,3.)
        local=rotation_wxyz(p[i,3:]).T@np.r_[residual,0.]
        a[i,:2]=np.clip(2.*local[:2],-.16,.16)
        return a,e

    def checked(self,obs,a):
        if not np.any(a[:,:8]): return a
        if self.sweep(obs,a): return a
        self.refresh(obs)
        if self.sweep(obs,a): return a
        # Try smaller/decoupled motions instead of ending on an alignment veto.
        i=self.helper
        for scale in (.5,.25):
            for axes in ((0,1,3,4),(3,4),(0,1),(3,),(4,),(0,),(1,)):
                b=np.zeros_like(a); b[:,8]=a[:,8]
                b[i,list(axes)]=a[i,list(axes)]*scale
                if np.any(b[i,:8]) and self.sweep(obs,b): return b
        self.blocked_actions+=1
        return np.zeros_like(a)

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        if not bool(np.asarray(obs["gripper_close_command"]).reshape(2)[self.holder]):
            self.fail("Retained gripper opened"); return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        i=self.helper
        m,_,counts=self.measure(obs)
        if self.phase=="locate":
            target=self.select(obs)
            if target is not None:
                self.goal=target.copy(); self.change("approach")
            elif self.n>=60:
                self.result["completion"]="No visible fabric target; no blind grasp attempted"
                self.change("complete")
            return a
        if self.phase=="approach":
            error=float(np.linalg.norm(self.goal-m[i]))
            # Refresh target while far away; freeze near fabric to avoid chasing its deformation.
            if self.n%10==0 and error>.08:
                target=self.select(obs)
                if target is not None: self.goal=target.copy()
            a,e=self.motion(obs,self.goal)
            error=float(np.linalg.norm(e))
            if self.best_error is None or error<self.best_error-.005:
                self.best_error=error; self.best_step=self.n
            if self.n%5==0:
                self.motion_log.append(dict(step=self.total,phase=self.phase,error_world_m=e.tolist(),
                    error_m=error,goal_world_m=self.goal.tolist(),mid_world_m=m[i].tolist(),near_blue=counts))
            # Accuracy is a convenience for early closure, never a failure gate.
            if error<.025 or self.n>=self.approach_budget or (self.n>=60 and self.n-self.best_step>=40):
                self.result.update(closure_error_m=error,closure_goal_world_m=self.goal.tolist(),
                    closure_mid_world_m=m[i].tolist(),closure_trigger="near" if error<.025 else "best_effort")
                self.change("close"); a[:]=0.; a[i,8]=1.; return a
        elif self.phase=="close":
            a[i,8]=1.
            if self.n>=25:
                self.lift_start=m[i].copy()
                self.lift_goal=float(np.asarray(obs["joint_position"])[i,3]+self.lift_distance)
                self.result["prelift_near_blue"]=counts
                self.change("lift")
            return a
        elif self.phase=="lift":
            q=float(np.asarray(obs["joint_position"])[i,3])
            ctl=float(np.asarray(obs["controller_target"])[i,0])
            a[i,3]=bounded_position(self.lift_goal-q,ctl-q,1.54,.12,3.)
            a[i,8]=1.
            if self.n%5==0:
                self.motion_log.append(dict(step=self.total,phase=self.phase,
                    achieved_lift_m=float(m[i,2]-self.lift_start[2]),near_blue=counts))
            if self.n>=80 or self.lift_goal-q<.008:
                self.change("hold"); return np.zeros_like(a)
        elif self.phase=="hold":
            if self.n>=20: self.change("complete")
            return a
        return self.checked(obs,a)

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out.update(target_history=self.target_log,motion_history=self.motion_log,
            blocked_action_count=self.blocked_actions,distal_contact_advisory_count=self.advisories)
        if self.lift_start is not None:
            m,_,counts=self.measure(obs)
            out.update(achieved_lift_m=float(m[self.helper,2]-self.lift_start[2]),
                final_near_blue=counts,helper_close_intent=bool(np.asarray(obs["gripper_close_command"]).reshape(2)[self.helper]))
        return out

def make_controller(params):
    return HemRegraspLift(params)
