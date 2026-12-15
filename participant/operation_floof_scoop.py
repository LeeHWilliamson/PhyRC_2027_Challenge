"""Simulation-only coordinated scoop, using public robot FK and V4 feedback."""
import numpy as np
from operation_floof_separation import OperationFloofSeparation
from geometry import rotation_wxyz

class OperationFloofScoop(OperationFloofSeparation):
    def __init__(self,params):
        super().__init__(params)
        self.arc_seconds=float(params.get("scoop_seconds",1.5))
        self.arc_yaw=float(params.get("scoop_yaw_deg",60.))
        self.arc_pitch=float(params.get("scoop_pitch_deg",25.))
        if not (0.5<=self.arc_seconds<=5 and 0<self.arc_yaw<=90 and 0<self.arc_pitch<=45):
            raise ValueError("Invalid scoop parameters")

    def reset(self):
        super().reset()
        self.scoop_trace=[]

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        q=np.asarray(obs["joint_position"],float)
        p=np.asarray(obs["base_pose_world"],float)
        ctl=np.asarray(obs["controller_target"],float)
        self.arc_start=ctl[:,2:4].copy()
        self.pitch_sign=[]
        link=self.physical.anchors["grasp_center_link"]
        for i in (0,1):
            # Compare pitch derivatives at the midpoint of the yaw arc.
            row=q[i].copy()
            row[8]+=self.yaw_sign[i]*np.radians(self.arc_yaw*.5)
            scores=[]
            for sign in (-1.,1.):
                trial=row.copy()
                trial[9]+=sign*.05
                g=self.physical.transforms(trial)[link][:3,3]
                scores.append(float((rotation_wxyz(p[i,3:])@g)[2]))
            self.pitch_sign.append((-1.,1.)[int(np.argmin(scores))])
        self.arc_delta=np.radians(np.column_stack((np.asarray(self.yaw_sign)*self.arc_yaw,
                                                   np.asarray(self.pitch_sign)*self.arc_pitch)))
        self.start_xy=p[:,:2].copy()
        self.start_time=float(obs["simulation_time_s"])
        self.result.update(scoop_seconds=self.arc_seconds,scoop_delta_deg=np.degrees(self.arc_delta).tolist(),
                           scoop_reference="initial controller wrist targets",
                           scoop_pitch_sign=self.pitch_sign)
        # Skip the separate stationary yaw phase.
        self.change("traverse")

    def traversal_wrist(self,obs,i):
        if self.phase!="traverse": return np.zeros(2,np.float32)
        elapsed=max(0.,float(obs["simulation_time_s"])-self.start_time)
        # Smooth target arc; advance concurrently from the first tick.
        t=min(1.,(elapsed+.05)/self.arc_seconds)
        fraction=t*t*(3.-2.*t)
        target=self.arc_start[i]+fraction*self.arc_delta[i]
        ctl=np.asarray(obs["controller_target"],float)[i,2:4]
        q=np.asarray(obs["joint_position"],float)[i,8:10]
        a=np.clip((target-ctl)/(5.5*.05),-.25,.25)
        self.scoop_trace.append(dict(step=self.total,robot=i,time_s=elapsed,
            fraction=fraction,desired_deg=np.degrees(target).tolist(),
            measured_deg=np.degrees(q).tolist(),controller_deg=np.degrees(ctl).tolist(),
            action=a.tolist()))
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out["scoop_trace"]=self.scoop_trace
        out["separation_feedback"]["reference"]="base positions at scoop start"
        return out

def make_controller(params):
    return OperationFloofScoop(params)
