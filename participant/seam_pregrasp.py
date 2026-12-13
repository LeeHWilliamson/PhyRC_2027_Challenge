"""Local suspended seam pregrasp, public observations only; never closes helper."""
import numpy as np
from suspended_grasp import SuspendedGrasp
from geometry import rotation_wxyz, world_to_base, yaw_from_pose, wrap_angle
from controller import bounded_position
from perception import blue_mask
from occupancy_nav import Grid

class SeamPregrasp(SuspendedGrasp):
    def __init__(self,params):
        self.standoff=float(params.get("standoff_m",.09))
        self.max_shift=float(params.get("max_lateral_shift_m",.16))
        if not .07<=self.standoff<=.12 or not .05<=self.max_shift<=.20:
            raise ValueError("Invalid local alignment limits")
        super().__init__({**params,"prepositioned":False})

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        self.holder_pose=obs["base_pose_world"][self.holder].copy()
        self.yaw0=yaw_from_pose(self.start)
        self.grid=Grid(self.start[:2],half=2.,local_height_aware=True)
        self.target=None
        self.goal=None
        self.clearance_rechecks=0
        self.clearance_recoveries=0
        self.last_clearance_recheck=None
        self.roll_goal=float(obs["controller_target"][self.robot,4]+np.pi/2)
        self.change("roll")

    def vertical(self,obs):
        tips=np.asarray(obs["fingertip_position_base"][self.robot])
        d=rotation_wxyz(obs["base_pose_world"][self.robot,3:])@(tips[0]-tips[1])
        return float(abs(d[2])/max(np.linalg.norm(d),1e-9))

    def hold(self,obs,a):
        h=self.holder; pose=obs["base_pose_world"][h]
        e=world_to_base(self.holder_pose[:3],pose)
        a[h,:2]=np.clip(2*e[:2],-.025,.025)
        a[h,2]=np.clip(1.2*wrap_angle(yaw_from_pose(self.holder_pose)-yaw_from_pose(pose)),-.015,.015)
        a[h,8]=1.

    def guard(self,obs):
        pose=obs["base_pose_world"][self.robot]
        hp=obs["base_pose_world"][self.holder]
        sep=float(np.linalg.norm(pose[:2]-hp[:2]))
        self.closest=min(self.closest,sep)
        if not self.closed(obs,self.holder) or self.closed(obs,self.robot): return "Unexpected gripper state"
        if np.linalg.norm(hp[:2]-self.holder_pose[:2])>.035 or np.linalg.norm(self.mid(obs,self.holder)-self.holder_mid)>.05: return "Holder drift"
        if np.max(abs(obs["controller_target"][self.holder,:5]-self.holder_ctl))>.02: return "Holder joint target changed"
        if np.linalg.norm(pose[:2]-self.start[:2])>self.max_shift or abs(pose[2]-self.start[2])>.025 or rotation_wxyz(pose[3:])[2,2]<.995: return "Helper travel or tilt guard"
        if sep<.405: return "Robot separation guard"
        if abs(wrap_angle(yaw_from_pose(pose)-self.yaw0))>.08: return "Helper yaw drift"
        return None

    def refresh_local(self,obs):
        self.grid.observe(obs,self.matrix,70.)
        self.grid.inflate(.19,obs["base_pose_world"][self.holder,:2],.45)

    def checked_clearance(self,obs,shift,lift=0.,extension=0.,base_path=None):
        def evaluate():
            if base_path is not None and not self.grid.clear(*base_path,escape=True):
                cells=list(dict.fromkeys(self.grid.line(*base_path)))
                return dict(component="base_grid",cells=[
                    dict(cell=list(map(int,c)),raw_hit=bool(self.grid.hits[c]),
                         holder_exclusion=bool(self.grid.holder_exclusion[c]))
                    for c in cells if self.grid.inside(c) and self.grid.blocked[c]])
            if not self.grid.swept_arm_clear(obs,self.robot,shift,lift,extension):
                return self.grid.last_sweep_collision
            return None
        before=evaluate()
        if before is None: return True
        self.clearance_rechecks+=1
        self.refresh_local(obs)
        after=evaluate()
        self.last_clearance_recheck=dict(phase=self.phase,phase_step=self.n,
            simulation_time_s=float(obs["simulation_time_s"]),
            cached_rejection=before,fresh_rejection=after)
        if after is None:
            self.clearance_recoveries+=1
            return True
        # Preserve exact supported cloud and pose for offline diagnosis,
        # rather than reconstructing from a later observation.
        self.result["collision_at_failure"]=dict(
            **self.last_clearance_recheck,
            supported_cloud_world_m=self.grid.obstacle_points.tolist(),
            base_pose_world=obs["base_pose_world"].tolist(),
            grasp_pose_base=obs["grasp_pose_base"].tolist(),
            fingertip_position_base=obs["fingertip_position_base"].tolist())
        return False

    def corridor(self,obs):
        pose=obs["base_pose_world"][self.robot]
        f=rotation_wxyz(pose[3:])[:,0]
        d=self.points(obs,blue_mask)-self.mid(obs,self.robot)
        along=d@f
        cross=np.linalg.norm(d-along[:,None]*f,axis=1)
        mask=(along>.04)&(along<.15)&(cross<.035)
        return int(np.count_nonzero(mask))

    def ready(self,obs):
        pose=obs["base_pose_world"][self.robot]
        e=world_to_base(self.goal,pose)-np.mean(obs["fingertip_position_base"][self.robot],axis=0)
        return (np.linalg.norm(e[[0,2]])<.015 and abs(e[1])<.018
                and self.vertical(obs)>.95 and self.corridor(obs)>=8
                and np.linalg.norm(obs["base_twist_world"][self.robot,:3])<.02
                and self.guard(obs) is None)

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success" and not self.ready(obs): self.fail("Pregrasp geometry lost")
        return self.phase if self.phase in ("success","failure") else "running"

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.hold(obs,a)
        i=self.robot; pose=obs["base_pose_world"][i]
        local=np.mean(obs["fingertip_position_base"][i],axis=0)
        ctl=obs["controller_target"][i]
        self.n+=1
        reason=self.guard(obs)
        if reason: self.fail(reason); return a
        if self.n>300: self.fail("Precision alignment phase timeout"); return a
        a[i,2]=np.clip(1.2*wrap_angle(self.yaw0-yaw_from_pose(pose)),-.025,.025)
        if self.phase=="roll":
            a[i,7]=np.clip(1.2*(self.roll_goal-ctl[4]),-.10,.10)
            if self.stable.update(abs(self.roll_goal-ctl[4])<.02 and self.vertical(obs)>.95):
                try: self.target,_=self.edge(obs)
                except ValueError as e: self.fail(str(e)); return a
                forward=rotation_wxyz(pose[3:])[:,0]
                error=world_to_base(self.target,pose)-local
                self.goal=self.target-self.standoff*forward
                self.result.update(target_world_m=self.target.tolist(),initial_target_error_base_m=error.tolist())
                if abs(error[1])>self.max_shift-.015 or abs(error[2])>.15 or error[0]<.12 or ctl[1]+error[0]+self.penetration>.46:
                    self.fail("Refined seam outside local grasp envelope"); return a
                self.reference(obs)
                self.change("lateral")
        elif self.phase=="lateral":
            e=world_to_base(self.goal,pose)-local
            if self.n%10==1:
                self.refresh_local(obs)
            if abs(e[1])>.012:
                # Local short strafe only; check observed obstacle clearance
                # for the complete proposed lateral correction.
                dest=pose[:2]+rotation_wxyz(pose[3:])[:2,1]*e[1]
                c=self.grid.cell(pose[:2]); d=self.grid.cell(dest)
                if not self.checked_clearance(obs,np.r_[dest-pose[:2],0.],base_path=(c,d)):
                    self.result["lateral_destination_world_xy"]=dest.tolist()
                    self.fail("Lateral correction blocked after fresh observation"); return a
                a[i,1]=np.clip(2.5*e[1],-.045,.045)
            if self.stable.update(abs(e[1])<.015 and np.linalg.norm(obs["base_twist_world"][i,:3])<.02):
                self.reference(obs); self.change("extend")
        elif self.phase=="extend":
            e=world_to_base(self.goal,pose)-local
            pending=ctl[:2]-self.ref_ctl[:2]-np.array([local[2]-self.ref_local[2],local[0]-self.ref_local[0]])
            if abs(e[1])>.025 or np.max(abs(pending))>.045:
                self.fail("Pregrasp tracking or lateral error"); return a
            if self.n%10==1:
                self.refresh_local(obs)
            # Check the swept lift/extension envelope before issuing commands.
            if not self.checked_clearance(obs,np.zeros(3),float(e[2]),float(e[0])):
                self.fail("Pregrasp extension blocked after fresh observation"); return a
            a[i,3]=bounded_position(e[2],pending[0],1.54,.045,4.)
            a[i,4]=bounded_position(e[0],pending[1],1.21,.045,4.)
            if self.stable.update(np.linalg.norm(e[[0,2]])<.012 and np.linalg.norm(pending)<.015):
                self.change("verify")
        elif self.phase=="verify":
            if self.stable.update(self.ready(obs)):
                self.change("success"); a[i,:8]=0.
            elif self.n>60: self.fail("No stable visible grasp corridor")
        return a

    def diagnostics(self,obs):
        d=super().diagnostics(obs)
        if hasattr(self,"holder_pose"):
            d.update(vertical_fingertip_fraction=self.vertical(obs),
                wrist_roll_target_rad=float(obs["controller_target"][self.robot,4]),
                helper_travel_m=float(np.linalg.norm(obs["base_pose_world"][self.robot,:2]-self.start[:2])),
                holder_drift_m=float(np.linalg.norm(obs["base_pose_world"][self.holder,:2]-self.holder_pose[:2])),
                local_base_hit_cells=int(self.grid.hits.sum()),
                local_elevated_points=int(len(self.grid.elevated_points)),
                local_unsupported_samples=self.grid.unsupported_samples,
                local_wrist_filtered=self.grid.wrist_filtered,
                clearance_rechecks=self.clearance_rechecks,
                clearance_recoveries=self.clearance_recoveries,
                last_clearance_recheck=self.last_clearance_recheck)
        if getattr(self,"goal",None) is not None:
            pose=obs["base_pose_world"][self.robot]
            local=np.mean(obs["fingertip_position_base"][self.robot],axis=0)
            d.update(pregrasp_goal_world_m=self.goal.tolist(),
                pregrasp_error_base_m=(world_to_base(self.goal,pose)-local).tolist(),
                target_error_base_m=(world_to_base(self.target,pose)-local).tolist(),
                corridor_points=self.corridor(obs))
        return d

def make_controller(params):
    return SeamPregrasp(params)
