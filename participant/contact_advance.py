"""Experimental first contact probe. Completion is motion, not dressing success."""
import numpy as np
from insertion_widen import InsertionWiden
from geometry import rotation_wxyz, yaw_from_pose, wrap_angle

def advance_plan(report, center):
    """Travel from measured grasp center to the observed hand plane + 8 cm.

    8 cm is a probe allowance (original 30 cm minus nominal 22 cm standoff),
    not an anatomical measurement. Do not infer a usable sleeve or a grasp.
    """
    if report.get("status") != "provisional" or len(report.get("hands", [])) != 2:
        raise ValueError("Missing hand pair")
    hands = np.asarray([h["center_world_m"] for h in report["hands"]], float)
    head = np.asarray(report["head_proxy_world_m"], float)
    if not np.isfinite(np.r_[hands.ravel(), head, center]).all():
        raise ValueError("Invalid hand geometry")
    axis = hands[1,:2] - hands[0,:2]
    span = np.linalg.norm(axis)
    if not .12 < span < .65:
        raise ValueError("Invalid hand span")
    axis /= span
    mid = hands[:,:2].mean(axis=0)
    direction = np.array([-axis[1],axis[0]])
    if direction @ (head[:2] - mid) < 0:
        direction = -direction
    gap = float(direction @ (mid-center))
    if not .05 <= gap <= .32 or abs(axis @ (mid-center)) > .10:
        raise ValueError("Outside bounded frontal approach")
    return direction, min(.40, gap + .08)


class InsertionProbe(InsertionWiden):
    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        try:
            self.direction, self.distance = advance_plan(self.hands, self.center)
        except ValueError as exc:
            self.fail(str(exc))
            return
        if "probe_distance_m" in self.cal:
            self.distance = float(self.cal["probe_distance_m"])
        direction = self.direction
        if not .05<=self.distance<=.40:
            self.fail("Probe distance outside bounds"); return
        self.speed=.04
        self.progress=0.
        self.result.update(probe_direction_xy=direction.tolist(),probe_distance_m=self.distance,
            probe_speed_m_s=self.speed,limitation="Fixed-height straight advance; visually verify insertion.")
        self.change("advance")

    def guard(self,obs,settled=False):
        m,_,c=self.measure(obs)
        p=np.asarray(obs["base_pose_world"],float)
        q=np.asarray(obs["joint_position"],float)
        gap=np.asarray(obs["fingertip_origin_distance"],float).reshape(2)
        displacement=p[:,:2]-self.pose0[:,:2]
        forward=displacement@self.direction
        lateral=displacement-forward[:,None]*self.direction
        checks=[
            (not np.all(obs["gripper_close_command"]),"Grip intent lost"),
            (np.max(abs(gap-self.gap0))>.025,"Finger gap drift"),
            (min(c)<8 if settled else self.loss.update(min(c)<8),"Prolonged cloth evidence loss"),
            (np.max(np.linalg.norm(lateral,axis=1))>.06,"Excess lateral drift"),
            (np.any(forward<-.04) or np.any(forward>self.distance+.05),"Travel outside probe bounds"),
            (settled and min(forward)<self.distance-.025,"Advance lost during settling"),
            (any(rotation_wxyz(x[3:])[2,2]<.995 for x in p),"Base tilt"),
            (np.ptp(forward)>.06,"Excess differential base travel"),
            (max(abs(wrap_angle(yaw_from_pose(p[i])-self.yaw0[i])) for i in (0,1))>np.deg2rad(5),"Yaw drift"),
            (np.max(abs(q[:,3]-self.q0[:,3]))>.05,"Lift drift"),
            (abs(np.linalg.norm(m[1]-m[0])-np.linalg.norm(self.m0[1]-self.m0[0]))>.08,"Excess grasp span change")]
        for bad,reason in checks:
            if bad: self.fail(reason); return False
        return True

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        if not self.guard(obs): return a
        if self.total-self.last_map>=5: self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch"); return a
        p=np.asarray(obs["base_pose_world"],float)
        forward=(p[:,:2]-self.pose0[:,:2])@self.direction
        if self.phase=="advance":
            if min(forward)>=self.distance-.012:
                self.change("hold")
                return a
            if self.n>400:
                self.fail("Probe advance timeout"); return a
            self.progress=min(self.distance,self.progress+self.speed*.05,
                              float(min(forward))+.025)
            for i in (0,1):
                goal=self.pose0[i,:2]+self.progress*self.direction
                e=rotation_wxyz(p[i,3:]).T@np.r_[goal-p[i,:2],0.]
                velocity=3.*e[:2]
                velocity*=min(1.,self.speed/max(np.linalg.norm(velocity),1e-9))
                a[i,:2]=velocity/.616
                a[i,2]=np.clip(1.2*wrap_angle(self.yaw0[i]-yaw_from_pose(p[i])),-.025,.025)
        if not self.sweep(obs,a):
            self.refresh(obs)
            if not self.sweep(obs,a):
                self.fail("Observed obstruction during contact probe"); return np.zeros_like(a)
        if self.phase=="hold" and self.n>=20:
            self.result["completion"]="Probe motion completed; insertion unverified"
            self.change("success")
        return a

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        if hasattr(self,"direction"):
            p=np.asarray(obs["base_pose_world"],float)
            out["actual_forward_m"]=((p[:,:2]-self.pose0[:,:2])@self.direction).tolist()
            m,_,_=self.measure(obs)
            out["grasp_displacement_world_m"]=(m-self.m0).tolist()
        return out

def make_controller(params):
    return InsertionProbe(params)
