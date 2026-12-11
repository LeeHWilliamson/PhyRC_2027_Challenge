"""Local roll-and-scoop feasibility controller, public observations only."""
import numpy as np
from geometry import rotation_wxyz, world_to_base
from perception import blue_mask, gold_mask
from pickup_policy import Pickup
from controller import bounded_position, Stable


def garment_local(obs, robot, matrix):
    i=robot+3
    z=np.asarray(obs["depth"][i])[...,0]
    rgb=obs["rgb"][i]
    mask=(blue_mask(rgb)|gold_mask(rgb)) & obs["depth_valid"][i,...,0].astype(bool) & np.isfinite(z) & (z>0)
    v,u=np.nonzero(mask)
    h,w=z.shape
    f=w/(2*np.tan(np.deg2rad(35)))
    d=z[v,u]
    optical=np.stack(((u-w/2)*d/f,(v-h/2)*d/f,d),axis=1)
    return optical@matrix[:3,:3].T+matrix[:3,3]


class RollingPickup(Pickup):
    def __init__(self,params):
        super().__init__(params)
        self.roll=float(params.get("roll_delta_rad",np.pi/2))
        self.edge_gap=float(params.get("edge_gap_m",.025))
        self.scoop=float(params.get("scoop_distance_m",.09))
        self.lower_clearance=float(params.get("lower_tip_clearance_m",.006))
        self.close_delay=float(params.get("close_delay_m",.025))
        if not 1.2<=abs(self.roll)<=1.58 or not .01<=self.edge_gap<=.06 or not .04<=self.scoop<=.15 or not -.005<=self.lower_clearance<=.025 or not 0<=self.close_delay<self.scoop:
            raise ValueError("Invalid rolling grasp parameters")
        self.arm_max=.52  # observed public target saturation; conservative local bound
        self.reset()

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure":
            return
        pose,g,tips,mid,ctl=self.measure(obs)
        self.base_pose0=pose.copy()
        self.up0=rotation_wxyz(pose[3:])[:,2]
        self.fixed_ctl=ctl.copy()
        self.roll_goal=float(ctl[4]+self.roll)
        self.result["strategy"]="roll, retract to edge, compliant descent, extend and close"
        self.result["roll_goal_rad"]=self.roll_goal
        self.change("roll")

    def local_grasp(self,obs):
        return np.asarray(obs["grasp_pose_base"][self.robot,:3],dtype=float)

    def lower_tip(self,tips):
        return float(tips[:,2].min())

    def guard(self,pose,ctl):
        delta=pose[:3]-self.base_pose0[:3]
        tilt=float(np.degrees(np.arccos(np.clip(rotation_wxyz(pose[3:])[:,2]@self.up0,-1,1))))
        if abs(delta[2])>.012 or np.linalg.norm(delta[:2])>.035 or tilt>3.:
            self.fail("Base displacement or tilt exceeded contact budget")
            return False
        if np.max(np.abs(ctl[2:4]-self.fixed_ctl[2:4]))>.015:
            self.fail("Yaw or pitch changed unexpectedly")
            return False
        return True

    def status(self,obs):
        status=super().status(obs)
        if status=="success":
            pose,g,tips,mid,ctl=self.measure(obs)
            if not self.guard(pose,ctl):
                return "failure"
        return status

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running":
            return a
        i=self.robot
        pose,g,tips,mid,ctl=self.measure(obs)
        self.n+=1
        if not self.guard(pose,ctl):
            return a
        lower=self.lower_tip(tips)
        local=self.local_grasp(obs)
        if self.phase=="roll":
            if lower<self.surface+.02:
                self.fail("Insufficient lower-finger clearance while rolling")
                return a
            a[i,7]=self.angle_command(self.roll_goal,ctl[4])
            if self.stable.update(abs(ctl[4]-self.roll_goal)<.015):
                separation=np.linalg.norm(tips[0]-tips[1])
                vertical=abs(tips[0,2]-tips[1,2])
                self.result.update(rolled_fingertips_world_m=tips.tolist(),rolled_vertical_separation_m=float(vertical))
                if separation<.05 or vertical/separation<.75:
                    self.fail("Roll did not create vertical finger separation")
                    return np.zeros_like(a)
                lower_local=world_to_base(tips[np.argmin(tips[:,2])],pose)
                p=garment_local(obs,i,self.matrix)
                world_z=(p@rotation_wxyz(pose[3:]).T+pose[:3])[:,2]
                band=p[(np.abs(p[:,1]-lower_local[1])<.05)&(np.abs(world_z-self.surface)<.045)]
                if len(band)<15:
                    self.fail("Insufficient cloth edge points in approach corridor")
                    return np.zeros_like(a)
                edge=float(np.quantile(band[:,0],.05))
                retract=float(lower_local[0]-(edge-self.edge_gap))
                if not -.015<=retract<=.22:
                    self.fail("Garment edge outside feasible retraction range")
                    return np.zeros_like(a)
                self.arm_goal=float(ctl[1]-max(0.,retract))
                self.scoop_goal=self.arm_goal+self.scoop
                self.result.update(edge_base_x_m=edge,planned_retraction_m=max(0.,retract),scoop_target_m=self.scoop_goal)
                if self.arm_goal<0 or self.scoop_goal>self.arm_max:
                    self.fail("Retract or scoop outside arm travel budget")
                    return np.zeros_like(a)
                self.begin_position(obs)
                self.change("retract")
                a[:]=0
        elif self.phase=="retract":
            if lower<self.surface+.02:
                self.fail("Insufficient clearance while retracting")
                return a
            pending=float(ctl[1]-self.ref_ctl[1]-(local[0]-self.ref_local[0]))
            a[i,4]=np.clip(4*(self.arm_goal-ctl[1])/1.21,-.10,.10)
            if self.stable.update(abs(ctl[1]-self.arm_goal)<.005 and abs(pending)<.01):
                self.begin_position(obs)
                self.prev_lower=lower
                self.contact_count=0
                self.change("descend")
                a[:]=0
        elif self.phase=="descend":
            pending=float(ctl[0]-self.ref_ctl[0]-(local[2]-self.ref_local[2]))
            speed=(lower-self.prev_lower)/.05
            self.prev_lower=lower
            self.last_pending=pending
            self.last_lower_speed=speed
            if pending<-.035 or lower<self.surface-.025 or ctl[0]<self.ref_ctl[0]-.22:
                self.fail("Descent exceeded compliance or travel budget")
                return a
            # A small sustained lag with little downward tip motion near the
            # expected surface is probable contact, not a force measurement.
            probable=(pending<-.010 and abs(speed)<.012 and lower<self.surface+.035)
            self.contact_count=self.contact_count+1 if probable else 0
            # Accept a settled near-surface pose even when small compliance
            # prevents exact convergence to the nominal fingertip height.
            geometric_ready = (abs(lower-(self.surface+self.lower_clearance)) < .008
                               and abs(pending) < .010 and abs(speed) < .012)
            if self.contact_count>=5 or self.stable.update(geometric_ready):
                self.result.update(contact_mode="probable_compliance" if self.contact_count>=5 else "geometric_clearance",
                                   contact_lower_tip_m=lower,contact_tracking_error_m=pending)
                self.contact_lift_target=float(ctl[0])
                self.scoop_start=float(ctl[1])
                self.scoop_measured_start=float(local[0])
                self.contact_pending=float(pending)
                self.close_sent=False
                self.begin_position(obs)
                self.change("scoop")
            else:
                # Slow descent; when lag develops, stop accumulating target
                # until the mechanism catches up or contact is established.
                if pending>-.018 and self.contact_count==0:
                    a[i,3]=bounded_position(self.surface+self.lower_clearance-lower,pending,1.54,.025,3.)
        elif self.phase=="scoop":
            vertical_lag=self.contact_pending-(local[2]-self.ref_local[2])
            if vertical_lag<-.035 or lower<self.surface-.025:
                self.fail("Scoop exceeded estimated vertical compliance budget")
                return a
            # Zero lift action holds the current position target. Closing
            # begins during extension, after a short configurable lead-in.
            a[i,4]=np.clip(4*(self.scoop_goal-ctl[1])/1.21,0.,.06)
            traveled=float(local[0]-self.scoop_measured_start)
            self.result["measured_scoop_travel_m"]=traveled
            if traveled>=self.close_delay:
                self.close_sent=True
            if self.close_sent:
                a[i,8]=1.
            pending=float(ctl[1]-self.ref_ctl[1]-(local[0]-self.ref_local[0]))
            if abs(pending)>.035:
                self.fail("Excessive arm tracking error while scooping")
                return np.zeros_like(a)
            if self.stable.update(abs(ctl[1]-self.scoop_goal)<.006 and abs(pending)<.012):
                if not self.close_sent:
                    self.fail("Insertion ended before measured closure threshold")
                    return np.zeros_like(a)
                self.change("close_hold")
                a[:]=0
                a[i,8]=1.
        elif self.phase=="close_hold":
            a[i,8]=1.
            if self.n>=20:
                self.begin_position(obs)
                self.lift_goal=float(mid[2]+self.lift)
                self.change("lift")
        elif self.phase=="lift":
            pending=float(ctl[0]-self.ref_ctl[0]-(local[2]-self.ref_local[2]))
            err=self.lift_goal-mid[2]
            a[i,3]=bounded_position(err,pending,1.54,.10,4.)
            a[i,8]=1.
            if self.stable.update(abs(err)<.015 and abs(pending)<.015):
                self.change("verify")
                a[:]=0
        elif self.phase=="verify":
            if self.stable.update(self.evidence(obs)["elevated_near_gripper_pixels"]>=25):
                self.change("success")
            elif self.n>=40:
                self.fail("No sufficient elevated cloth evidence")
        elif self.phase=="success":
            self.fail("Visual pickup evidence lost")
        if self.phase not in ("success","failure") and self.n>220:
            self.fail("Stage did not converge")
            a[:]=0
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        if hasattr(self,"base_pose0"):
            pose,g,tips,mid,ctl=self.measure(obs)
            out.update(lower_tip_world_z_m=self.lower_tip(tips),base_displacement_m=(pose[:3]-self.base_pose0[:3]).tolist(),
                       base_tilt_change_deg=float(np.degrees(np.arccos(np.clip(rotation_wxyz(pose[3:])[:,2]@self.up0,-1,1)))),
                       lift_tracking_error_m=getattr(self,"last_pending",None),
                       lower_tip_speed_m_s=getattr(self,"last_lower_speed",None),
                       arm_target_m=float(ctl[1]),
                       close_sent=bool(getattr(self,"close_sent",False)))
        return out


def make_controller(params):
    return RollingPickup(params)
