"""Bilateral preparation from a saved dual-grasp state.
Public observations only; preserve grasp positions during base yaw and arm
retraction, then expand and actively hold. No release or wrist commands.
"""
import numpy as np
from level_expand import LevelExpand
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle, base_to_world
from controller import Stable, bounded_position

class PrepareGarment(LevelExpand):
    def __init__(self, params):
        self.arm_goal=float(params.get("arm_target_m",0.0))
        self.active=bool(params.get("active_hold",True))
        self.align=bool(params.get("align_grippers",False))
        self.stall_steps=int(20*float(params.get("stall_s",5.)))
        if not 20<=self.stall_steps<=400: raise ValueError("Invalid stall timeout")
        if not 0<=self.arm_goal<=.30:
            raise ValueError("Arm target outside experimental range")
        super().__init__(params)

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        self.arm_targets=np.minimum(self.ctl0[:,1],self.arm_goal)
        self.prep_width=max(self.horizontal0,min(self.span0,self.width))
        self.prep_goals=self.goals(self.prep_width)
        self.yaw0=np.array([yaw_from_pose(p) for p in self.pose0])
        self.yaw_goal=self.yaw0.copy()
        for i in (0,1):
            # Base +X is the telescoping arm extension axis, not necessarily wrist heading.
            v=rotation_wxyz(self.pose0[i,3:])[:2,0]
            desired=self.axis*(1 if i==0 else -1)
            offset=wrap_angle(np.arctan2(desired[1],desired[0])-np.arctan2(v[1],v[0]))
            if self.align: self.yaw_goal[i]=wrap_angle(self.yaw0[i]+offset)
        self.result.update(initial_arm_targets_m=self.ctl0[:,1].tolist(),
                           requested_arm_targets_m=self.arm_targets.tolist(),
                           initial_alignment_error_deg=np.degrees(self.errors(obs)).tolist(),
                           active_hold=self.active,align_grippers=self.align,alignment_reference="base_arm_extension_axis")
        self.result.update(initial_grasp_orientation=self.grasp_orientation(obs))
        self.change("level")

    def change(self,phase):
        super().change(phase)
        self.watch_best=None
        self.watch_last=0

    def watchdog(self,obs,m,goal,arms=None,yaws=None,enabled=True):
        # Track remaining error, not mere movement (oscillation is not progress).
        # Disable during planned ramps; evaluate convergence only once target is fixed.
        if not enabled:
            self.watch_best=None
            self.watch_last=self.n
            return False
        e=float(np.max(np.linalg.norm(m-goal,axis=1)))
        if arms is not None:
            e+=float(np.max(abs(obs["controller_target"][:,1]-arms)))
        if yaws is not None:
            e+=.20*max(abs(wrap_angle(yaws[i]-yaw_from_pose(obs["base_pose_world"][i]))) for i in (0,1))
        self.result["last_progress_error_m_equivalent"]=e
        if self.watch_best is None or e<self.watch_best-.003:
            self.watch_best=e
            self.watch_last=self.n
        if self.n-self.watch_last>=self.stall_steps:
            self.fail("No meaningful convergence for %.1f simulated seconds"%(self.stall_steps/20))
            return True
        return False

    def goals(self,width):
        return np.column_stack((self.center+np.array([-1.,1.])[:,None]*self.axis*width/2,
                                np.full(2,self.z)))

    def errors(self,obs):
        err=[]
        for i in (0,1):
            pose=obs["base_pose_world"][i]
            v=rotation_wxyz(pose[3:])[:2,0]
            desired=self.axis*(1 if i==0 else -1)
            err.append(wrap_angle(np.arctan2(desired[1],desired[0])-np.arctan2(v[1],v[0])))
        return np.array(err)

    def grasp_orientation(self,obs):
        # Public grasp-frame quaternion is wxyz in base coordinates.
        # Report all axes; do not assume an undocumented local forward axis.
        frames=[]
        for i in (0,1):
            rb=rotation_wxyz(obs["base_pose_world"][i,3:])
            rg=rotation_wxyz(obs["grasp_pose_base"][i,3:])
            rw=rb@rg
            desired=np.r_[self.axis*(1 if i==0 else -1),0.]
            axes={}
            for j,name in enumerate(("x","y","z")):
                v=rw[:,j]
                h=np.linalg.norm(v[:2])
                yaw=None if h<.05 else float(np.degrees(wrap_angle(np.arctan2(desired[1],desired[0])-np.arctan2(v[1],v[0]))))
                axes[name]={"world_vector":v.tolist(),"horizontal_yaw_error_deg":yaw,
                            "angle_to_inward_axis_deg":float(np.degrees(np.arccos(np.clip(v@desired,-1.,1.))))}
            frames.append({"quaternion_base_wxyz":obs["grasp_pose_base"][i,3:].tolist(),
                           "rotation_world":rw.tolist(),"axes":axes})
        return frames

    def geometry_ok(self,obs,m,counts,goals,tol=.025):
        return (all(self.closed(obs,i) for i in (0,1)) and min(counts)>=18
                and np.max(np.linalg.norm(m-goals,axis=1))<tol
                and np.max(np.linalg.norm(obs["base_twist_world"][:,:3],axis=1))<.035)

    def valid(self,obs,m,counts):
        return (super().valid(obs,m,counts)
                and np.max(abs(obs["controller_target"][:,1]-self.arm_targets))<.018
                and (not self.align or np.max(abs(self.errors(obs)))<np.deg2rad(5)))

    def servo(self,obs,a,m,goals,yaws,arms=None):
        poses=obs["base_pose_world"]
        ctl=obs["controller_target"]
        local=np.mean(obs["fingertip_position_base"],axis=1)
        for i in (0,1):
            r=rotation_wxyz(poses[i,3:])
            e=r.T@(goals[i]-m[i])
            a[i,:2]=np.clip(3.5*e[:2],-.12,.12)
            pending=ctl[i,0]-self.ctl0[i,0]-(local[i,2]-self.local0[i,2])
            a[i,3]=bounded_position(e[2],pending,1.54,.09,4.)
            yaw_error=wrap_angle(yaws[i]-yaw_from_pose(poses[i]))
            # Pause configuration changes when grasp-point tracking falls behind.
            if np.linalg.norm(e[:2])<.035:
                a[i,2]=np.clip(1.2*yaw_error,-.065,.065)
                if arms is not None:
                    a[i,4]=np.clip(2*(arms[i]-ctl[i,1])/1.21,-.025,.025)

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        a[:,8]=1.
        m,c=self.pair(obs)
        poses=obs["base_pose_world"]
        ctl=obs["controller_target"]
        span=float(np.linalg.norm(m[1]-m[0]))
        self.n+=1
        if (not all(self.closed(obs,i) for i in (0,1))
                or self.loss.update(min(c)<18)
                or span>max(self.span0,self.width)+.07
                or np.max(np.linalg.norm(poses[:,:2]-self.pose0[:,:2],axis=1))>.85
                or np.linalg.norm(poses[1,:2]-poses[0,:2])<.48
                or np.max(abs(poses[:,2]-self.pose0[:,2]))>.025
                or any(rotation_wxyz(p[3:])[2,2]<.995 for p in poses)
                or np.max(abs(ctl[:,2:5]-self.ctl0[:,2:5]))>.02):
            self.fail("Grasp evidence, span, base or wrist guard"); return np.zeros_like(a)
        if self.phase=="level":
            t=min(1.,self.n/(20*self.ramp))
            z=self.m0[:,2]+t*(self.z-self.m0[:,2])
            s=(1-t)*self.span0+t*self.prep_width
            w=np.sqrt(max(self.horizontal0**2,s*s-(z[1]-z[0])**2))
            goals=self.goals(w); goals[:,2]=z
            self.servo(obs,a,m,goals,self.yaw0)
            if self.stable.update(t>=1 and self.geometry_ok(obs,m,c,self.prep_goals)):
                self.change("align" if self.align else "retract")
            elif self.watchdog(obs,m,self.prep_goals,enabled=t>=1):
                return a
        elif self.phase=="align":
            self.servo(obs,a,m,self.prep_goals,self.yaw_goal)
            aligned=not self.align or np.max(abs(self.errors(obs)))<np.deg2rad(4)
            if self.stable.update(aligned and self.geometry_ok(obs,m,c,self.prep_goals)):
                self.change("retract")
            elif self.watchdog(obs,m,self.prep_goals,yaws=self.yaw_goal):
                return a
        elif self.phase=="retract":
            self.servo(obs,a,m,self.prep_goals,self.yaw_goal,self.arm_targets)
            if self.stable.update(np.max(abs(ctl[:,1]-self.arm_targets))<.012 and self.geometry_ok(obs,m,c,self.prep_goals)):
                self.result["arm_targets_after_retract_m"]=ctl[:,1].tolist()
                self.result["span_after_retract_m"]=span
                self.change("expand")
            elif self.watchdog(obs,m,self.prep_goals,arms=self.arm_targets):
                return a
        elif self.phase=="expand":
            t=min(1.,self.n/(20*self.ramp))
            w=self.prep_width+t*(self.width-self.prep_width)
            self.servo(obs,a,m,self.goals(w),self.yaw_goal,self.arm_targets)
            if self.stable.update(t>=1 and self.valid(obs,m,c)):
                self.result["span_at_hold_entry_m"]=span
                self.change("hold")
                self.stable=Stable(60)
            elif self.watchdog(obs,m,self.goals(self.width),arms=self.arm_targets,enabled=t>=1):
                return a
        elif self.phase=="hold":
            if self.active:
                self.servo(obs,a,m,self.goals(self.width),self.yaw_goal,self.arm_targets)
            if self.stable.update(self.valid(obs,m,c)):
                self.result["span_at_hold_end_m"]=span
                self.change("success")
            elif self.n>160:
                self.fail("Could not hold final geometry for three seconds")
        if self.phase not in ("success","failure") and self.n>600:
            self.fail("Preparation phase timeout")
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        if hasattr(self,"arm_targets"):
            out.update(arm_targets_m=obs["controller_target"][:,1].tolist(),
                       alignment_error_deg=np.degrees(self.errors(obs)).tolist(),
                       arm_alignment_error_deg=np.degrees(self.errors(obs)).tolist(),
                       grasp_orientation=self.grasp_orientation(obs))
        return out

def make_controller(params):
    return PrepareGarment(params)
