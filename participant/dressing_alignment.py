"""Precontact alignment, using same-episode hand observations.

Development checkpoint harness supplies a hand estimate derived solely from
public G7 observations. Integrated policy must carry that estimate in memory.
No simulator state, seed, or evaluator targets. No insertion in this stage.
"""
import numpy as np
from controller import Stable
from geometry import yaw_from_pose, wrap_angle
from occupancy_nav import Grid
from formation_turn import FormationTurn, footprint, rotated_boxes
from approach_mapping import ClearingObstacleMemory, shaded_fabric_mask
from garment_opening import inspect_opening
from robot_mask_model import RobotMaskModel
from geometry import rot

def alignment_target(rim, hands, head, center, clearance=.22):
    h=np.asarray(hands,float); center=np.asarray(center,float)
    axis=h[1,:2]-h[0,:2]; axis/=np.linalg.norm(axis)
    normal=np.array([-axis[1],axis[0]])
    mid=h.mean(axis=0)
    if normal@(mid[:2]-np.asarray(head)[:2])<0: normal=-normal
    rim_axis=np.asarray(rim["axis_xy"],float)
    if axis@rim_axis<0: axis=-axis
    theta=wrap_angle(np.arctan2(axis[1],axis[0])-np.arctan2(rim_axis[1],rim_axis[0]))
    desired=mid.copy(); desired[:2]+=clearance*normal
    offset=np.asarray(rim["center_world_m"])-center
    target=desired.copy(); target[:2]-=rot(theta)@offset[:2]; target[2]-=offset[2]
    return theta,target,desired,normal

class DressingAlignment(FormationTurn):
    def __init__(self,params):
        super().__init__(params)
        self.hand_report=params["hand_reference"]
        self.rim_model=RobotMaskModel.load(params["robot_mask_model_path"],.025)
        self.speed=.035
        self.omega=np.deg2rad(2.)
        self.clearance=.22

    def reset(self):
        super().reset()
        self.memory=ClearingObstacleMemory()
        self.dz=0.; self.target_dz=0.
        self.hand_mid=None

    def refresh(self,obs):
        super().refresh(obs)
        self.memory.contradict(obs,self.matrix,self.hfov,self.total,self.grid.obstacle_points)
        self.points,self.sources,self.source_steps,self.persistent,self.memory_rows=self.memory.arrays()
        self.result["depth_cleared_obstacles"]=self.memory.cleared

    def initialize(self,obs):
        m,local,counts=self.measure(obs)
        if min(counts)<8: self.result["initial_low_cloth_evidence"]=list(map(int,counts))
        if not np.all(obs["gripper_close_command"]):
            self.fail("Missing bilateral grasp"); return
        report=self.hand_report
        if report.get("status")!="provisional" or len(report.get("hands",[]))!=2:
            self.fail("Missing same-episode provisional hand reference"); return
        hands=np.asarray([h["center_world_m"] for h in report["hands"]],float)
        if not np.isfinite(hands).all() or not .12<np.linalg.norm(hands[1,:2]-hands[0,:2])<.65:
            self.fail("Invalid hand reference"); return
        self.m0=m.copy(); self.center=m[:,:2].mean(axis=0)
        self.span=float(np.linalg.norm(m[1,:2]-m[0,:2]))
        self.pose0=np.asarray(obs["base_pose_world"],float).copy()
        self.yaw0=np.array([yaw_from_pose(x) for x in self.pose0])
        self.ctl0=np.asarray(obs["controller_target"],float).copy()
        self.local0=local.copy()
        self.gap0=np.asarray(obs["fingertip_origin_distance"],float).reshape(2)
        rim,_=inspect_opening(obs,self.matrix,self.hfov,self.rim_model)
        self.result["initial_rim"]=rim
        if rim["status"]!="provisional":
            self.result["completion_advisory"]="No unique visible rim; leave pose for insertion preparation"
            self.change("success"); return
        self.hand_mid=hands.mean(axis=0)
        theta,target,desired,self.normal=alignment_target(rim["selected"],hands,
            report["head_proxy_world_m"],m.mean(axis=0),self.clearance)
        self.target_theta=float(theta); self.target_dz=float(target[2]-m[:,2].mean())
        self.target_offset=target[:2]-self.center
        self.desired_rim=desired
        self.result.update(hand_midpoint_world_m=self.hand_mid.tolist(),desired_rim_world_m=desired.tolist(),
            planned_rotation_deg=float(np.degrees(theta)),planned_lift_m=self.target_dz,
            target_grasp_center_world_m=target.tolist())
        if abs(theta)>np.deg2rad(30) or abs(self.target_dz)>.10 or np.linalg.norm(self.target_offset)>.65:
            self.result["experimental_bound_exceeded"]=True
        self.grid=Grid(self.center,res=.05,half=3.,local_height_aware=True)
        self.grid.robot_geometry=self.mask; self.grid.fabric_mask_fn=shaded_fabric_mask
        self.refresh(obs)
        if self.mask.runtime_hold: self.fail("Initial FK mismatch"); return
        # Search only executable fixed-extension configurations.
        from alignment_planner import search
        rows,feasible=search(obs,self.physical,self.points,theta,target,self.target_dz,
                             extension_values=(0.,))
        self.result["fixed_plan_candidates"]=[{k:v for k,v in row.items() if k!="path"} for row in rows]
        if not feasible:
            self.result["completion_advisory"]="No feasible fixed-extension sequence; retain pose"
            self.change("success"); return
        best=min(feasible,key=lambda r:(round(r["score"],6),abs(r["fraction"]-.5)))
        self.fraction=float(best["fraction"])
        self.result["selected_plan"]={k:v for k,v in best.items() if k!="path"}
        self.turn_center=target[:2]; self.waypoints=[self.fraction*self.target_offset,self.target_offset.copy()]
        self.leg_start=np.zeros(2)
        self.change("g8_pretranslate" if self.fraction>0 else "g8_rotate")

    def goals(self):
        g=super().goals(); g[:,2]+=self.dz; return g

    def guard(self,obs,m,local,counts,settled=False):
        # Parent height guard assumes fixed initial height; reference the
        # commanded lift without changing original pending-target baseline.
        original=self.m0
        if original is not None:
            self.m0=original.copy(); self.m0[:,2]+=self.dz
        # Parent calls goals(), which already adds dz. Avoid double addition.
        dz=self.dz; self.dz=0.
        try: ok=self.dressing_guard(obs,m,local,counts,settled)
        finally: self.m0=original; self.dz=dz
        return ok

    def dressing_guard(self,obs,m,local,counts,settled=False):
        # Preserve genuine loss of close intent; geometric drift is advisory.
        if not np.all(obs["gripper_close_command"]):
            self.fail("Grip intent lost"); return False
        p=np.asarray(obs["base_pose_world"],float)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return False
        self.result["tracking_advisory"]=dict(near_blue=list(map(int,counts)),span_error_m=float(abs(np.linalg.norm(m[1,:2]-m[0,:2])-self.span)),height_error_m=float(max(abs(m[:,2]-self.m0[:,2]))),base_separation_m=float(np.linalg.norm(p[1,:2]-p[0,:2])),goal_error_m=float(np.max(np.linalg.norm(m-self.goals(),axis=1))))
        return True

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success":
            m,local,c=self.measure(obs)
            self.guard(obs,m,local,c,settled=True)
        return self.phase if self.phase in ("success","failure") else "running"

    def __call__(self,obs):
        from controller import bounded_position
        from geometry import rotation_wxyz
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        m,local,c=self.measure(obs)
        if not self.guard(obs,m,local,c): return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold: self.fail("Runtime FK mismatch"); return a
        poses=np.asarray(obs["base_pose_world"],float)
        ctl=np.asarray(obs["controller_target"],float)
        advance=self.blocked_since is None and np.max(np.linalg.norm(m-self.goals(),axis=1))<.018 and max(abs(wrap_angle(self.yaw0[i]+self.theta-yaw_from_pose(poses[i]))) for i in (0,1))<np.deg2rad(4)
        if self.phase=="g8_pretranslate":
            length=np.linalg.norm(self.target_offset)*self.fraction
            if advance: self.progress=min(length,self.progress+self.speed/20)
            self.offset=self.target_offset*self.progress/max(np.linalg.norm(self.target_offset),1e-9)
            if self.stable.update(self.progress>=length-1e-8 and self.valid(obs,m,[max(8,int(x)) for x in c])):
                self.change("g8_rotate")
        elif self.phase=="g8_rotate":
            if advance: self.theta=float(np.clip(self.target_theta,self.theta-self.omega/20,self.theta+self.omega/20))
            if self.stable.update(abs(self.theta-self.target_theta)<1e-8 and self.valid(obs,m,[max(8,int(x)) for x in c])): self.change("g8_lift")
        elif self.phase=="g8_lift":
            if advance: self.dz=float(np.clip(self.target_dz,self.dz-.0005,self.dz+.0005))
            if self.stable.update(abs(self.dz-self.target_dz)<1e-8 and self.valid(obs,m,[max(8,int(x)) for x in c])): self.change("g8_translate")
        elif self.phase=="g8_translate":
            length=np.linalg.norm(self.target_offset)
            if advance: self.progress=min(length,self.progress+self.speed/20)
            self.offset=self.target_offset*self.progress/max(length,1e-9)
            if self.stable.update(self.progress>=length-1e-8 and self.valid(obs,m,[max(8,int(x)) for x in c])):
                self.change("g8_hold"); self.stable=Stable(60)
        elif self.phase=="g8_hold":
            if self.stable.update(self.valid(obs,m,[max(8,int(x)) for x in c])):
                rim,_=inspect_opening(obs,self.matrix,self.hfov,self.rim_model)
                self.result["final_rim"]=rim
                if rim["status"]!="provisional":
                    self.result["completion_advisory"]="Final rim not measurable"; self.change("success"); return a
                error=np.asarray(rim["selected"]["center_world_m"])-self.desired_rim
                self.result["rim_center_error_m"]=error.tolist()
                if np.linalg.norm(error)>=.10: self.result["completion_advisory"]="Final rim displacement exceeds 10 cm"
                self.change("success")
                return a
        if self.n>1200:
            self.result["completion_advisory"]="Alignment phase stalled; attained pose retained"
            self.change("success"); return a
        goals=self.goals()
        for i in (0,1):
            r=rotation_wxyz(poses[i,3:])
            dyaw=wrap_angle(self.yaw0[i]+self.theta-yaw_from_pose(poses[i]))
            base_goal=goals[i,:2]-rot(dyaw)@(r@local[i])[:2]
            base_e=r.T@np.r_[base_goal-poses[i,:2],0.]
            tip_e=r.T@(goals[i]-m[i])
            a[i,:2]=np.clip(3.5*(.65*base_e[:2]+.35*tip_e[:2]),-.08,.08)
            a[i,2]=np.clip(1.2*dyaw,-.05,.05)
            pending=ctl[i,0]-self.ctl0[i,0]-(local[i,2]-self.local0[i,2])
            a[i,3]=bounded_position(tip_e[2],pending,1.54,.025,4.)
        if not self.record_collision(obs,a):
            if self.last_map!=self.total: self.refresh(obs)
            if not self.record_collision(obs,a):
                self.result["completion_advisory"]="Live alignment sweep blocked; retain attained pose"
                self.change("success"); return np.zeros_like(a)
        return a

def make_controller(params):
    return DressingAlignment(params)
