"""Coordinated level/expand experiment from a bilateral checkpoint.
Public observations only. No navigation, wrist rotation, or gripper release.
"""
import numpy as np
from suspended_grasp import SuspendedGrasp
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle
from controller import Stable, bounded_position
from perception import blue_mask

class LevelExpand(SuspendedGrasp):
    def __init__(self, params):
        self.width=float(params.get("horizontal_span_m", .40))
        self.ramp=float(params.get("ramp_s", 12.))
        if not .30<=self.width<=.60 or not 5<=self.ramp<=30:
            raise ValueError("Invalid span or ramp")
        super().__init__(params)

    def reset(self):
        self.phase="init"
        self.robot=None
        self.result={}
        self.n=0
        self.stable=Stable(10)
        self.loss=Stable(20)

    def pair(self,obs):
        m=np.array([self.mid(obs,i) for i in (0,1)])
        p=self.points(obs,blue_mask)
        counts=[int(np.count_nonzero(np.linalg.norm(p-x,axis=1)<.11)) for x in m]
        return m,counts

    def initialize(self,obs):
        if not all(self.closed(obs,i) for i in (0,1)):
            self.fail("Expected both grippers closed"); return
        m,counts=self.pair(obs)
        delta=m[1]-m[0]
        horizontal=np.linalg.norm(delta[:2])
        if horizontal<.10 or not all(c>=18 for c in counts):
            self.fail("Insufficient initial bilateral evidence or horizontal span"); return
        self.m0=m.copy()
        self.axis=delta[:2]/horizontal
        self.center=m[:,:2].mean(axis=0)
        self.z=float(m[:,2].max())
        self.span0=float(np.linalg.norm(delta))
        self.horizontal0=float(horizontal)
        self.width=max(self.width,self.horizontal0)
        self.pose0=np.asarray(obs["base_pose_world"],float).copy()
        self.ctl0=np.asarray(obs["controller_target"],float).copy()
        self.local0=np.mean(obs["fingertip_position_base"],axis=1).copy()
        self.result.update(initial_midpoints_world_m=m.tolist(),initial_horizontal_span_m=horizontal,
                           initial_3d_span_m=self.span0,target_horizontal_span_m=self.width,
                           target_height_m=self.z,initial_counts=counts)
        self.change("level_expand")

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success":
            m,counts=self.pair(obs)
            if not self.valid(obs,m,counts):
                self.fail("Final geometry or visual evidence lost during settling")
        return self.phase if self.phase in ("success","failure") else "running"

    def valid(self,obs,m,counts):
        return (all(self.closed(obs,i) for i in (0,1)) and min(counts)>=18
                and abs(m[1,2]-m[0,2])<.025
                and np.max(abs(m[:,2]-self.z))<.025
                and abs(np.linalg.norm(m[1,:2]-m[0,:2])-self.width)<.025
                and np.linalg.norm(m[:,:2].mean(axis=0)-self.center)<.035
                and np.max(np.linalg.norm(obs["base_twist_world"][:,:3],axis=1))<.025)

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        a[:,8]=1.
        m,counts=self.pair(obs)
        poses=np.asarray(obs["base_pose_world"])
        ctl=np.asarray(obs["controller_target"])
        local=np.mean(obs["fingertip_position_base"],axis=1)
        delta=m[1]-m[0]
        span=float(np.linalg.norm(delta))
        self.n+=1
        if (not all(self.closed(obs,i) for i in (0,1))
            or self.loss.update(min(counts)<18)
            or span>max(self.span0,self.width)+.06
            or np.max(np.linalg.norm(poses[:,:2]-self.pose0[:,:2],axis=1))>.40
            or np.max(abs(poses[:,2]-self.pose0[:,2]))>.025
            or any(rotation_wxyz(p[3:])[2,2]<.995 for p in poses)
            or np.linalg.norm(poses[1,:2]-poses[0,:2])<.48
            or np.max(abs(ctl[:,1:5]-self.ctl0[:,1:5]))>.02):
            self.fail("Grasp evidence, span, base or wrist guard"); return np.zeros_like(a)
        if self.phase=="level_expand":
            t=min(1.,self.n/(20*self.ramp))
            heights=self.m0[:,2]+t*(self.z-self.m0[:,2])
            # Preserve initial 3D span as far as the final requested width allows.
            desired_span=(1-t)*self.span0+t*self.width
            width=np.sqrt(max(self.horizontal0**2,desired_span**2-(heights[1]-heights[0])**2))
            goals=np.column_stack((self.center+np.array([-1.,1.])[:,None]*self.axis*width/2,heights))
            for i in (0,1):
                r=rotation_wxyz(poses[i,3:])
                e=r.T@(goals[i]-m[i])
                a[i,:2]=np.clip(2.*e[:2],-.075,.075)
                pending=ctl[i,0]-self.ctl0[i,0]-(local[i,2]-self.local0[i,2])
                a[i,3]=bounded_position(e[2],pending,1.54,.09,4.)
                a[i,2]=np.clip(1.2*wrap_angle(yaw_from_pose(self.pose0[i])-yaw_from_pose(poses[i])),-.05,.05)
            if self.stable.update(t>=1 and self.valid(obs,m,counts)):
                self.change("hold")
                self.stable=Stable(60)
                a[:,:8]=0.
            elif self.n>int(20*self.ramp)+500:
                self.fail("Level/expand did not converge")
        elif self.phase=="hold":
            if self.stable.update(self.valid(obs,m,counts)):
                self.change("success")
            elif self.n>160:
                self.fail("Could not hold final geometry for three seconds")
        return a

    def diagnostics(self,obs):
        out={**self.result,"phase":self.phase}
        if hasattr(self,"m0"):
            m,c=self.pair(obs)
            d=m[1]-m[0]
            out.update(gripper_midpoints_world_m=m.tolist(),near_blue_points_by_robot=c,
                       horizontal_span_m=float(np.linalg.norm(d[:2])),vertical_difference_m=float(abs(d[2])),
                       gripper_span_m=float(np.linalg.norm(d)),center_world_m=m.mean(axis=0).tolist(),
                       base_travel_m=np.linalg.norm(obs["base_pose_world"][:,:2]-self.pose0[:,:2],axis=1).tolist())
        return out

def make_controller(params):
    return LevelExpand(params)
