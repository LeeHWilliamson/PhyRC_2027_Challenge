"""Simulation-only Floof V3. Public observations and unchanged physics."""
import numpy as np
from operation_floof import OperationFloof
from geometry import rotation_wxyz
from dressing_collision import DISTAL

class OperationFloofYaw(OperationFloof):
    def __init__(self,params):
        params=dict(params)
        params.setdefault("floof_speed_m_s",.40)
        params.setdefault("floof_stall_distance_m",.03)
        super().__init__(params)

    def reset(self):
        super().reset()
        self.yaw_samples=[]
        self.velocity_trace=[]
        self.velocity_previous=None
        self.contact_advisories=[]
        self.contact_advisory_count=0
        self.yaw_done=np.zeros(2,bool)
        self.yaw_stall=np.zeros(2,int)

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        q=np.asarray(obs["joint_position"],float)
        poses=np.asarray(obs["base_pose_world"],float)
        # Select the yaw sign that moves the grasp toward the human's
        # longitudinal direction, using static robot FK, not robot IDs.
        self.yaw_sign=[]
        for i in (0,1):
            row=q[i].copy()
            link=self.physical.anchors["grasp_center_link"]
            scores=[]
            for sign in (-1.,1.):
                trial=row.copy(); trial[8]+=sign*.05
                g=self.physical.transforms(trial)[link][:3,3]
                scores.append(float((rotation_wxyz(poses[i,3:])@g)@self.R[1]))
            self.yaw_sign.append((-1.,1.)[int(np.argmax(scores))])
        self.yaw_initial=q[:,8].copy()
        self.yaw_previous=q[:,8].copy()
        self.yaw_previous_target=np.asarray(obs["controller_target"],float)[:,2].copy()
        self.result["inward_yaw_sign"]=self.yaw_sign
        self.change("inward_yaw")

    def advisory_hand_hit(self,i,name,j,dt,prospective):
        # Localized inferred hand/arm surface contact is advisory only
        # during this simulator manipulation. Never exempt partner boxes.
        if self.phase not in ("inward_yaw","yaw_settle","traverse","release_pull"): return False
        if name not in DISTAL: return False
        rgb=self.memory_rows[j].get("rgb")
        if rgb is None: return False
        r,g,b=map(float,rgb[:3])
        if not (r>85 and r-g>4 and r-b>5 and abs(g-b)<35): return False
        d=(self.points[j]-self.origin)@self.R.T
        side=int(np.flatnonzero(self.side_order==i)[0])
        if abs(d[0]-self.hl[side,0])>.10 or not -.10<=d[1]<=.45 or not -.24<=d[2]<=.10:
            return False
        self.contact_advisory_count+=1
        if len(self.contact_advisories)<500:
            self.contact_advisories.append(dict(step=self.total,phase=self.phase,robot=i,
                component=name,horizon_s=dt,rgb=list(rgb),source=self.sources[j].tolist(),
                point_world_m=self.points[j].tolist()))
        return True

    def _motion(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        if self.phase not in ("inward_yaw","yaw_settle"):
            return super().__call__(obs)
        self.total+=1; self.n+=1
        now=float(obs["simulation_time_s"])
        if not self.guard_traversal(obs,now): return a
        if self.total-self.last_map>=3: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float)
        if self.phase=="inward_yaw":
            for i in (0,1):
                if self.yaw_done[i]: continue
                # The normal simulator controller clamps to authored joint
                # limits. Detect a stationary clamped target and measured yaw.
                still=abs(ctl[i,2]-self.yaw_previous_target[i])<.001 and abs(q[i,8]-self.yaw_previous[i])<.001
                self.yaw_stall[i]=self.yaw_stall[i]+1 if still and self.n>5 else 0
                if self.yaw_stall[i]>=10:
                    self.yaw_done[i]=True
                else:
                    a[i,5]=.12*self.yaw_sign[i]
            self.yaw_previous=q[:,8].copy()
            self.yaw_previous_target=ctl[:,2].copy()
            if self.n%5==0:
                self.yaw_samples.append(dict(step=self.total,yaw_deg=np.degrees(q[:,8]).tolist(),
                    target_deg=np.degrees(ctl[:,2]).tolist(),done=self.yaw_done.tolist()))
            if np.all(self.yaw_done) or self.n>=160:
                if not np.all(self.yaw_done): self.warn("Inward yaw time budget reached; use attained orientation")
                self.result["yaw_final_deg"]=np.degrees(q[:,8]).tolist()
                self.result["yaw_delta_deg"]=np.degrees(q[:,8]-self.yaw_initial).tolist()
                self.change("yaw_settle")
                return np.zeros_like(a)
        else:
            if self.n>=20:
                self.start_xy=np.asarray(obs["base_pose_world"],float)[:,:2].copy()
                self.start_time=now
                self.samples.clear()
                self.change("traverse")
                return a
        if not self.sweep(obs,a):
            self.refresh(obs)
            if not self.sweep(obs,a):
                self.fail("Non-advisory rigid obstruction during inward yaw")
                return np.zeros_like(a)
        return a

    def __call__(self,obs):
        # Instrument actual returned actions, including zero actions on veto.
        # Public action +Y is left; backend decoder negates right strafe.
        phase_before=self.phase
        a=self._motion(obs)
        p=np.asarray(obs["base_pose_world"],float)
        now=float(obs["simulation_time_s"])
        if not hasattr(self,"R"): return a
        f=np.array([rotation_wxyz(row[3:])[:2,0] for row in p])
        f/=np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-12)
        left=np.column_stack((-f[:,1],f[:,0]))
        world=.616*(a[:,0,None]*f+a[:,1,None]*left)
        twist=np.asarray(obs["base_twist_world"],float)[:,:2]
        m,_,_=self.measure(obs)
        entry=dict(step=self.total,time_s=now,phase_before=phase_before,phase_after=self.phase,
            action=a.tolist(),base_pose_world=p.tolist(),grasp_midpoints_world_m=m.tolist(),
            local_forward_world_xy=f.tolist(),local_left_world_xy=left.tolist(),
            command_world_xy_m_s=world.tolist(),command_human_frame_m_s=(world@self.R[:2,:2].T).tolist(),
            measured_world_xy_m_s=twist.tolist(),measured_human_frame_m_s=(twist@self.R[:2,:2].T).tolist(),
            controller_target=np.asarray(obs["controller_target"],float).tolist())
        if self.velocity_previous is not None:
            old=self.velocity_previous
            dt=now-old["time_s"]
            if dt>0:
                delta=p[:,:2]-np.asarray(old["base_pose_world"])[:,:2]
                entry.update(interval_s=dt,interval_previous_action=old["action"],
                    interval_previous_command_world_xy_m_s=old["command_world_xy_m_s"],
                    interval_displacement_world_m=delta.tolist(),
                    interval_displacement_human_frame_m=(delta@self.R[:2,:2].T).tolist(),
                    interval_velocity_world_m_s=(delta/dt).tolist(),
                    interval_grasp_displacement_world_m=(m-np.asarray(old["grasp_midpoints_world_m"])).tolist())
        self.velocity_trace.append(entry)
        self.velocity_previous=entry
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out.update(velocity_trace=self.velocity_trace,yaw_samples=self.yaw_samples,distal_contact_advisories=self.contact_advisories,
                   distal_contact_advisory_count=self.contact_advisory_count)
        return out

def make_controller(params):
    return OperationFloofYaw(params)
