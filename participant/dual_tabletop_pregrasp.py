"""G1: sequential open-gripper tabletop hover, from bilateral navigation.
Public RGB-D, measured fingertip poses and published robot geometry only.
No closure, contact, garment lift or checkpoint-derived action targets.
"""
import numpy as np
from geometry import rotation_wxyz, world_to_base, yaw_from_pose, wrap_angle
from controller import bounded_position, Stable
from hem_perception import estimate_hem
from pickup_policy import cloud
from robot_mask_model import RobotMaskModel
from occupancy_nav import Grid

class DualTabletopPregrasp:
    def __init__(self,params):
        self.matrix=np.asarray(params["head_base_from_optical"],float)
        self.hfov=float(params.get("horizontal_fov_deg",70.))
        self.model=RobotMaskModel.load(params["robot_mask_model_path"],.025)
        # Separate unpadded mesh bounds for surface estimates/sweep checks.
        self.physical=RobotMaskModel.load(params["robot_mask_model_path"],0.)
        self.hover=float(params.get("pregrasp_lower_clearance_m",.09))
        self.inset=float(params.get("grasp_inset_m",.045))
        self.inward=float(params.get("grasp_above_hem_m",.045))
        if not .06<=self.hover<=.15: raise ValueError("Invalid hover clearance")
        self.reset()

    def reset(self):
        self.phase="init"; self.n=0; self.total=0; self.result={}
        self.stable=Stable(10); self.done=[]; self.robot=1
        self.model.reset_monitor(); self.events=[]
        self.grid=None; self.last_sweep=None; self.map_step=-1
        self.targets=None; self.surface=[]

    def change(self,phase):
        self.phase=phase; self.n=0; self.stable=Stable(10)
        self.lateral_stopped=False

    def fail(self,reason):
        self.result.update(reason=reason,failed_phase=self.phase)
        self.change("failure")

    def tips(self,obs,i):
        p=obs["base_pose_world"][i]
        return np.asarray(obs["fingertip_position_base"][i])@rotation_wxyz(p[3:]).T+p[:3]

    def geometry(self,obs,i,transforms=None):
        # Estimate lowest physical finger vertex from link-local mesh boxes.
        # The bounds are conservative AABBs, not exact contact surfaces.
        t=self.transforms[i] if transforms is None else transforms
        pose=obs["base_pose_world"][i]; r=rotation_wxyz(pose[3:])
        lowest=[]
        measured=self.tips(obs,i)
        predicted=np.array([t[self.model.anchors[name]][:3,3] for name in
            ("gripper_fingertip_left_link","gripper_fingertip_right_link")])@r.T+pose[:3]
        # A measured lower tip takes precedence over a high FK estimate.
        downward=min(0.,float(np.min(measured[:,2]-predicted[:,2])))
        for link,name,lo,hi in self.physical.boxes:
            if "gripper_finger" not in name: continue
            corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
            a=t[link]
            world=(corners@a[:3,:3].T+a[:3,3])@r.T+pose[:3]
            lowest.append(float(world[:,2].min()))
        if not lowest: raise ValueError("No published finger mesh bounds")
        return min(lowest)+downward

    def measure(self,obs,i):
        tips=self.tips(obs,i); d=tips[0]-tips[1]
        return tips,tips.mean(axis=0),float(abs(d[2])/max(np.linalg.norm(d),1e-9))

    def initialize(self,obs):
        self.start=np.asarray(obs["base_pose_world"],float).copy()
        self.park=self.start.copy()
        self.transforms=self.model.prepare(obs,runtime=True)
        if np.any(obs["gripper_close_command"]):
            self.fail("Expected two open grippers"); return
        candidates=[]
        for i in (0,1):
            try: h=estimate_hem(obs,i,self.matrix,self.hfov)
            except (ValueError,np.linalg.LinAlgError): continue
            if h["confident"]: candidates.append(h)
        if not candidates:
            self.fail("No confident hem visible from parked robots"); return
        h=max(candidates,key=lambda x:x["length_m"]*x["blue_inside_fraction"])
        c=np.asarray(h["center_world_m"]); tangent=np.asarray(h["tangent_world_xy"])
        inward=np.asarray(h["inward_normal_world_xy"])
        proposed=[c+np.r_[s*tangent*(h["length_m"]/2-self.inset)+inward*self.inward,0.] for s in (-1,1)]
        # Assign the nearest endpoint to each already parked robot.
        direct=sum(np.linalg.norm(self.start[i,:2]-proposed[i][:2]) for i in (0,1))
        reverse=sum(np.linalg.norm(self.start[i,:2]-proposed[1-i][:2]) for i in (0,1))
        if reverse<direct: proposed.reverse()
        targets=[]; surfaces=[]
        p=np.concatenate([cloud(obs,j,self.matrix) for j in (0,1)])
        for i,target in enumerate(proposed):
            near=p[np.linalg.norm(p[:,:2]-target[:2],axis=1)<.045]
            if len(near)<8:
                self.fail(f"Robot {i}: insufficient blue fabric near endpoint"); return
            target=target.copy(); target[2]=np.median(near[:,2])
            targets.append(target); surfaces.append(float(target[2]))
        self.targets=targets; self.surface=surfaces
        self.result.update(hem=h,targets_world_m=[x.tolist() for x in self.targets],
                           surface_m=self.surface,order=[1,0])
        self.grid=Grid(self.start[:,:2].mean(axis=0),half=3.,local_height_aware=True)
        self.grid.robot_geometry=self.model
        self.begin(obs)

    def begin(self,obs):
        i=self.robot
        self.roll_goal=float(obs["controller_target"][i,4]+np.pi/2)
        self.reference(obs)
        self.change("raise")

    def reference(self,obs):
        i=self.robot
        self.ref_ctl=np.asarray(obs["controller_target"][i],float).copy()
        self.ref_g=np.asarray(obs["grasp_pose_base"][i,:3],float).copy()

    def pending(self,obs):
        i=self.robot
        ctl=np.asarray(obs["controller_target"][i],float)
        d=np.asarray(obs["grasp_pose_base"][i,:3])-self.ref_g
        return ctl[:2]-self.ref_ctl[:2]-d[[2,0]]

    def hold_bases(self,obs,a):
        for i,p in enumerate(obs["base_pose_world"]):
            e=world_to_base(self.park[i,:3],p)
            a[i,:2]=np.clip(2*e[:2],-.025,.025)
            a[i,2]=np.clip(1.2*wrap_angle(yaw_from_pose(self.start[i])-yaw_from_pose(p)),-.02,.02)

    def refresh(self,obs):
        self.grid.observe(obs,self.matrix,self.hfov,self.transforms)
        self.map_step=self.total

    def sweep_clear(self,obs,a):
        # Short forward prediction for commanded joints, using physical
        # robot boxes plus 1 cm clearance against supported nonfabric points.
        i=self.robot
        if not np.any(a[i,:8]): return True
        if self.total-self.map_step>=5 or self.map_step<0: self.refresh(obs)
        p=self.grid.obstacle_points
        if not len(p): return True
        pose=obs["base_pose_world"][i]
        local=(p-pose[:3])@rotation_wxyz(pose[3:])
        q=np.asarray(obs["joint_position"][i],float)
        dq=np.zeros(13); dq[3]=a[i,3]*1.54*.10
        dq[4:8]=a[i,4]*1.21*.10/4
        dq[8:11]=a[i,5:8]*5.5*.10
        current=self.physical.transforms(q)
        # Base strafe also translates the full robot. Use a conservative
        # short displacement estimate; don't use hidden physical state.
        shift=np.r_[a[i,:2]*.616*.10,0.]
        if np.linalg.norm(shift)>.001:
            self.grid.inflate(.26,obs["base_pose_world"][1-i,:2],.52)
            end=pose[:2]+(rotation_wxyz(pose[3:])@shift)[:2]
            start_cell=self.grid.cell(pose[:2]); end_cell=self.grid.cell(end)
            if start_cell!=end_cell and not self.grid.clear(start_cell,end_cell,escape=True):
                self.last_sweep=dict(component="base_grid",phase=self.phase,step=self.total)
                return False
        for fraction in (.5,1.):
            future=self.physical.transforms(q+fraction*dq)
            for link,name,lo,hi in self.physical.boxes:
                if not np.any(shift) and np.allclose(current[link],future[link],atol=1e-7): continue
                t=future[link]; xyz=(local-fraction*shift-t[:3,3])@t[:3,:3]
                hit=np.all((xyz>=lo-.01)&(xyz<=hi+.01),axis=1)
                if np.any(hit):
                    self.last_sweep=dict(component=name,phase=self.phase,step=self.total,
                                         points_world_m=p[hit][:30].tolist(),robot=i,fraction=fraction,
                                         observation_step=self.map_step,points_base_m=local[hit][:30].tolist(),
                                         sources=self.grid.obstacle_sources[hit][:30].tolist())
                    return False
        return True

    def align_lateral(self,obs,a,mid,next_phase):
        """Stop inside 8 mm, restart outside 15 mm. Give strafe four seconds.
        Preserve the measured hover checks around the achievable approach line.
        """
        i=self.robot
        pose=obs["base_pose_world"][i]
        error=float((world_to_base(self.targets[i],pose)-world_to_base(mid,pose))[1])
        speed=float(np.linalg.norm(obs["base_twist_world"][i,:3]))
        a[i,1]=0.
        if not np.isfinite([error,speed]).all() or abs(error)>.075:
            self.fail("Target outside local lateral correction budget")
            return
        expired=self.n>=80
        if abs(error)<.008 or expired:
            self.lateral_stopped=True
        elif abs(error)>=.015:
            self.lateral_stopped=False
        if not self.lateral_stopped:
            a[i,1]=np.clip(2*error,-.035,.035)
        if not self.stable.update((abs(error)<.015 or expired) and speed<.02):
            return
        a[i,1]=0.
        self.park[i,:2]=pose[:2]
        if expired:
            original=self.targets[i].copy()
            # Preserve world height and arm reach. Correct only the lateral
            # component so hover/verify cannot veto the same residual again.
            axis=rotation_wxyz(pose[3:])[:2,1]
            if abs(error)>=.015:
                self.targets[i][:2]-=error*axis/(axis@axis)
            self.result.setdefault("alignment_warnings",[]).append(dict(
                phase=self.phase,robot=int(i),step=int(self.total),phase_step=int(self.n),
                reason="lateral correction budget reached",decision="attempt_grasp",
                lateral_error_m=error,base_speed_m_s=speed,
                original_target_world_m=original.tolist(),
                approach_target_world_m=self.targets[i].tolist(),
                midpoint_world_m=mid.tolist(),base_pose_world=pose.tolist()))
        self.reference(obs)
        self.change(next_phase)

    def ready(self,obs,i):
        tips,mid,vertical=self.measure(obs,i)
        error=mid[:2]-self.targets[i][:2]
        return (np.linalg.norm(error)<.02 and vertical>.90 and
                abs(self.geometry(obs,i)-self.surface[i]-self.hover)<.018 and
                np.linalg.norm(obs["base_twist_world"][i,:3])<.02)

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success":
            self.transforms=self.model.prepare(obs,check=False)
            if np.any(obs["gripper_close_command"]) or not all(self.ready(obs,i) for i in (0,1)):
                self.fail("Open hover geometry lost during settling")
        return self.phase if self.phase in ("success","failure") else "running"

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        self.transforms=self.model.prepare(obs,runtime=True)
        # FK discrepancies are diagnostic only. Measured tips drive control.
        if self.model.runtime_hold or any(any(v["finger_mismatch"]) for v in self.model.last_validation):
            if len(self.events)<100:
                self.events.append(dict(step=self.total,phase=self.phase,validation=self.model.last_validation,
                    expected_grasp_xyz_base=[t[self.model.anchors["grasp_center_link"]][:3,3].tolist() for t in self.transforms],
                    measured_grasp_pose_base=np.asarray(obs["grasp_pose_base"]).tolist(),
                    measured_fingertip_position_base=np.asarray(obs["fingertip_position_base"]).tolist()))
        if np.any(obs["gripper_close_command"]):
            self.fail("Unexpected closure during open pregrasp"); return a
        for j,p in enumerate(obs["base_pose_world"]):
            if (np.linalg.norm(p[:2]-self.start[j,:2])>.09 or abs(p[2]-self.start[j,2])>.025
                or rotation_wxyz(p[3:])[2,2]<.995):
                self.fail("Unexpected base travel/elevation/tilt"); return a
        if np.linalg.norm(obs["base_pose_world"][0,:2]-obs["base_pose_world"][1,:2])<.52:
            self.fail("Robot separation guard"); return a
        if self.n>350:
            self.fail("Pregrasp phase did not converge"); return a
        self.hold_bases(obs,a)
        i=self.robot; pose=obs["base_pose_world"][i]
        tips,mid,vertical=self.measure(obs,i)
        ctl=np.asarray(obs["controller_target"][i],float)
        pending=self.pending(obs)
        low=self.geometry(obs,i)
        surface=self.surface[i]
        if self.phase=="raise":
            # Roll at generous height, with retracted arm.
            goal=surface+.20
            a[i,3]=bounded_position(goal-mid[2],pending[0],1.54,.14,4.)
            if self.stable.update(abs(goal-mid[2])<.012 and abs(pending[0])<.012):
                self.change("roll"); a[i,3]=0.
        elif self.phase=="roll":
            a[i,7]=np.clip(4*(self.roll_goal-ctl[4])/5.5,-.10,.10)
            if self.stable.update(abs(self.roll_goal-ctl[4])<.015 and vertical>.90):
                self.reference(obs); self.change("align"); a[i,7]=0.
        elif self.phase=="align":
            self.align_lateral(obs,a,mid,"extend")
            if self.phase=="failure": return np.zeros_like(a)
        elif self.phase=="extend":
            e=world_to_base(self.targets[i],pose)-world_to_base(mid,pose)
            a[i,4]=bounded_position(e[0],pending[1],1.21,.075,4.)
            if self.stable.update(abs(e[0])<.012 and abs(pending[1])<.012):
                self.reference(obs); self.change("hover"); a[i,4]=0.
        elif self.phase=="hover":
            # Physical lower mesh bound, not fingertip origin, defines hover.
            err=surface+self.hover-low
            a[i,3]=bounded_position(err,pending[0],1.54,.045,4.)
            if self.stable.update(self.ready(obs,i) and abs(pending[0])<.012):
                self.done.append(i)
                if len(self.done)==2: self.change("verify")
                else: self.robot=0; self.begin(obs)
                a[:]=0.
        elif self.phase=="verify":
            if self.stable.update(all(self.ready(obs,j) for j in (0,1))):
                self.change("success"); a[:]=0.
        # Don't descend/extend through an observed environmental obstacle.
        # Initial vertical raise is permitted from the parked low travel pose;
        # still inspect the short articulated sweep.
        if not self.sweep_clear(obs,a):
            self.refresh(obs)
            if not self.sweep_clear(obs,a):
                self.fail("Observed obstacle in predicted moving component sweep")
                return np.zeros_like(a)
        return a

    def diagnostics(self,obs):
        d=dict(self.result,phase=self.phase,phase_step=self.n,steps=self.total,
               active_robot=self.robot,completed_robots=self.done,
               geometry_warning_frames=self.model.warning_frames,
               geometry_events=self.events,latest_geometry_validation=self.model.last_validation,
               last_sweep_rejection=self.last_sweep)
        if self.targets is not None:
            d["robots"]=[]
            for i in (0,1):
                tips,mid,vertical=self.measure(obs,i)
                d["robots"].append(dict(robot=i,fingertips_world_m=tips.tolist(),
                    midpoint_world_m=mid.tolist(),target_xy_error_m=float(np.linalg.norm(mid[:2]-self.targets[i][:2])),
                    vertical_fraction=vertical,lowest_finger_mesh_bound_m=self.geometry(obs,i),
                    estimated_surface_clearance_m=self.geometry(obs,i)-self.surface[i],
                    controller_target=np.asarray(obs["controller_target"][i]).tolist()))
        return d

def make_controller(params):
    return DualTabletopPregrasp(params)
