"""Experimental suspended side-edge handoff; public observations only."""
import numpy as np
from geometry import base_to_world, world_to_base, yaw_from_pose, wrap_angle, rotation_wxyz
from perception import blue_mask, gold_mask
from controller import bounded_position, Stable

class SuspendedGrasp:
    def __init__(self, params):
        self.matrix = np.asarray(params["head_base_from_optical"], float)
        self.height = float(params.get("edge_height_m", .04))
        self.angle = np.deg2rad(float(params.get("approach_angle_deg", -20)))
        self.delay = float(params.get("close_delay_m", .025))
        self.penetration = float(params.get("penetration_m", .035))
        if not .0 <= self.delay <= .09+self.penetration or not .02 <= self.penetration <= .065:
            raise ValueError("Invalid pinch timing or penetration")
        # Approximate circular base envelope; tune from measured footprint.
        self.radius = float(params.get("base_radius_m", .19))
        self.margin = float(params.get("base_clearance_m", .025))
        self.min_sep = 2*self.radius+self.margin
        self.prepositioned = bool(params.get("prepositioned", False))
        self.reset()

    def reset(self):
        self.phase = "init"
        self.robot = None
        self.result = {}
        self.closest = float("inf")
        self.n = 0
        self.stable = Stable(10)

    def change(self, phase):
        self.phase = phase
        self.n = 0
        self.stable = Stable(10)

    def fail(self, reason):
        self.result.update(reason=reason, failed_phase=self.phase)
        self.phase = "failure"

    def closed(self, obs, i):
        return bool(np.asarray(obs["gripper_close_command"][i]).item())

    def mid(self, obs, i):
        return base_to_world(np.mean(obs["fingertip_position_base"][i], axis=0), obs["base_pose_world"][i])

    def cloud(self, obs, i, mask):
        k = i+3
        z = obs["depth"][k,...,0]
        v,u = np.nonzero(mask(obs["rgb"][k]) & obs["depth_valid"][k,...,0] & np.isfinite(z) & (z>0))
        h,w = z.shape
        f = w/(2*np.tan(np.deg2rad(35)))
        d = z[v,u]
        p = np.stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d),axis=1)
        p = p@self.matrix[:3,:3].T+self.matrix[:3,3]
        pose = obs["base_pose_world"][i]
        return p@rotation_wxyz(pose[3:]).T+pose[:3]

    def points(self, obs, mask):
        return np.concatenate([self.cloud(obs,i,mask) for i in (0,1)],axis=0)

    def edge(self, obs):
        p = self.points(obs,blue_mask)
        g = self.points(obs,gold_mask)
        anchor = self.mid(obs,self.holder)
        p = p[(np.linalg.norm(p[:,:2]-anchor[:2],axis=1)<.65)&(p[:,2]>anchor[2]-.70)&(p[:,2]<anchor[2]+.10)]
        g = g[(np.linalg.norm(g[:,:2]-anchor[:2],axis=1)<.65)&(g[:,2]>anchor[2]-.65)&(g[:,2]<anchor[2]+.08)]
        if len(p)<80 or len(g)<12:
            raise ValueError("Insufficient suspended blue/gold points")
        # Horizontal principal direction of visible gold rim; choose end nearest helper.
        c = np.median(g[:,:2],axis=0)
        _,_,vt = np.linalg.svd(g[:,:2]-c,full_matrices=False)
        axis = vt[0]
        helper = obs["base_pose_world"][self.robot,:2]
        if (helper-c)@axis<0: axis=-axis
        q = (g[:,:2]-c)@axis
        end = g[q>=np.quantile(q,.85)]
        e = np.median(end,axis=0)
        band = p[(abs(p[:,2]-(e[2]+self.height))<.035)&(np.linalg.norm(p[:,:2]-e[:2],axis=1)<.15)]
        if len(band)<8: raise ValueError("No blue edge above gold endpoint")
        proj = (band[:,:2]-c)@axis
        edge = np.median(band[proj>=np.quantile(proj,.8)],axis=0)
        self.result.update(blue_points=len(p),gold_points=len(g),edge_points=len(band),gold_endpoint=e.tolist())
        return edge,axis

    def evidence(self, obs):
        m = self.mid(obs,self.robot)
        p = self.points(obs,blue_mask)
        near = p[np.linalg.norm(p-m,axis=1)<.11]
        return int(len(near))

    def initialize(self, obs):
        closed = [i for i in (0,1) if self.closed(obs,i)]
        if len(closed)!=1:
            self.fail("Expected exactly one initial closed gripper")
            return
        self.holder = closed[0]
        self.robot = 1-self.holder
        self.start = obs["base_pose_world"][self.robot].copy()
        self.holder_mid = self.mid(obs,self.holder)
        self.holder_ctl = obs["controller_target"][self.holder,:5].copy()
        self.result.update(robot=self.robot,holder=self.holder)
        if self.prepositioned:
            # Preserve the manually established base and wrist orientation.
            self.out=-rotation_wxyz(self.start[3:])[:2,0]
            self.out/=np.linalg.norm(self.out)
            mid=self.mid(obs,self.robot)
            p=self.points(obs,blue_mask)
            delta=p-mid
            forward=rotation_wxyz(self.start[3:])[:,0]
            along=delta@forward
            cross=np.linalg.norm(delta-along[:,None]*forward,axis=1)
            candidates=p[(along>.04)&(along<.35)&(cross<.045)]
            if len(candidates)<8:
                self.fail("No visible blue fabric in manually aligned grasp corridor"); return
            d=(candidates-mid)@forward
            near=candidates[d<=np.quantile(d,.25)+.012]
            self.target=np.median(near,axis=0)
            self.result.update(prepositioned=True,target_world_m=self.target.tolist(),initial_midpoint_world_m=mid.tolist(),corridor_points=len(candidates),initial_target_base_error_m=(world_to_base(self.target,self.start)-world_to_base(mid,self.start)).tolist())
            self.reference(obs)
            self.change("align")
        else:
            self.change("search")

    def status(self, obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success":
            if not self.closed(obs,self.robot) or self.closed(obs,self.holder) or self.evidence(obs)<12:
                self.fail("Visual retention lost during settle")
        return self.phase if self.phase in ("success","failure") else "running"

    def drive(self, obs,a,goal,yaw,limit=.18):
        i=self.robot
        pose=obs["base_pose_world"][i]
        e=world_to_base(np.r_[goal,pose[2]],pose)[:2]
        y=wrap_angle(yaw-yaw_from_pose(pose))
        a[i,2]=np.clip(1.3*y,-.18,.18)
        if abs(y)<.25: a[i,:2]=np.clip(2*e,-limit,limit)
        return np.linalg.norm(e)<.035 and abs(y)<.035 and np.linalg.norm(obs["base_twist_world"][i,:3])<.02

    def position(self,obs,a,goal,limit=.06):
        i=self.robot
        pose=obs["base_pose_world"][i]
        local=np.mean(obs["fingertip_position_base"][i],axis=0)
        ctl=obs["controller_target"][i]
        e=world_to_base(goal,pose)-local
        pending=ctl[:2]-self.ref_ctl[:2]-np.array([local[2]-self.ref_local[2],local[0]-self.ref_local[0]])
        a[i,3]=bounded_position(e[2],pending[0],1.54,limit,4.)
        a[i,4]=bounded_position(e[0],pending[1],1.21,limit,4.)
        a[i,1]=0. if self.prepositioned else np.clip(2*e[1],-.05,.05)
        return (np.linalg.norm(e[[0,2]])<.014 and abs(e[1])<.035 if self.prepositioned else np.linalg.norm(e)<.014) and np.linalg.norm(pending)<.018

    def reference(self,obs):
        self.ref_ctl=obs["controller_target"][self.robot].copy()
        self.ref_local=np.mean(obs["fingertip_position_base"][self.robot],axis=0).copy()

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        i=self.robot
        pose=obs["base_pose_world"][i]
        self.n+=1
        if np.linalg.norm(pose[:2]-self.start[:2])>(.025 if self.prepositioned else 6) or abs(pose[2]-self.start[2])>.025 or rotation_wxyz(pose[3:])[2,2]<.995:
            self.fail("Base travel/tilt guard"); return a
        separation = float(np.linalg.norm(pose[:2]-obs["base_pose_world"][self.holder,:2]))
        self.closest = min(self.closest,separation)
        if separation<(min(self.min_sep, np.linalg.norm(self.start[:2]-obs["base_pose_world"][self.holder,:2])-.015) if self.prepositioned else self.min_sep):
            self.fail("Approximate base footprint clearance guard"); return a
        if self.phase not in ("release","post_release_lift","retain") and (not self.closed(obs,self.holder) or np.linalg.norm(self.mid(obs,self.holder)-self.holder_mid)>.05 or np.max(abs(obs["controller_target"][self.holder,:5]-self.holder_ctl))>.02):
            self.fail("Primary grasp moved or opened"); return a
        if self.n>(1400 if self.phase in ("navigate","final_approach") else 650):
            self.fail("Phase timeout"); return a
        if self.phase=="search":
            try:
                self.target,self.axis=self.edge(obs)
            except ValueError:
                # Turn toward the known primary gripper, then wait for visual evidence.
                delta=self.holder_mid[:2]-pose[:2]
                y=wrap_angle(np.arctan2(delta[1],delta[0])-yaw_from_pose(pose))
                a[i,2]=np.clip(1.3*y,-.18,.18)
                if abs(y)<.04 and self.n>60: self.fail("No visible suspended edge")
                return a
            ca,sa=np.cos(self.angle),np.sin(self.angle)
            self.out=np.array([[ca,-sa],[sa,ca]])@self.axis
            self.yaw=float(np.arctan2(-self.out[1],-self.out[0]))
            self.goal=self.target[:2]+.79*self.out
            self.result.update(target_world_m=self.target.tolist(),base_goal=self.goal.tolist(),approach_out=self.out.tolist())
            self.stage_goal=self.goal+.30*self.out
            # Stop short of the other base even if the visual goal overlaps it.
            center=obs["base_pose_world"][self.holder,:2]
            delta=self.goal-center
            distance=np.linalg.norm(delta)
            if distance<self.min_sep+.045:
                if distance<1e-6:
                    self.fail("Goal coincides with holder base"); return a
                self.goal=center+delta/distance*(self.min_sep+.045)
                self.stage_goal=self.goal+.30*self.out
            self.result.update(adjusted_base_goal=self.goal.tolist(), staging_goal=self.stage_goal.tolist(), minimum_base_separation_m=self.min_sep)
            self.change("navigate")
        elif self.phase=="navigate":
            if self.stable.update(self.drive(obs,a,self.stage_goal,self.yaw)):
                self.change("orient")
        elif self.phase=="orient":
            ctl=obs["controller_target"][i]
            a[i,5:8]=np.clip(-.8*ctl[2:5],-.10,.10)
            if self.stable.update(np.max(abs(ctl[2:5]))<.025):
                self.reference(obs)
                self.change("raise")
        elif self.phase=="raise":
            local=np.mean(obs["fingertip_position_base"][i],axis=0)
            ctl=obs["controller_target"][i]
            err=self.target[2]-self.mid(obs,i)[2]
            pending=ctl[0]-self.ref_ctl[0]-(local[2]-self.ref_local[2])
            a[i,3]=bounded_position(err,pending,1.54,.12,4.)
            if self.stable.update(abs(err)<.018 and abs(pending)<.018):
                self.change("final_approach")
        elif self.phase=="final_approach":
            if self.stable.update(self.drive(obs,a,self.goal,self.yaw,.07)):
                self.reference(obs)
                self.change("align")
        elif self.phase=="align":
            # Refine from current head observations before reaching into fabric.
            if self.n==1 and not self.prepositioned:
                try:
                    target,_=self.edge(obs)
                    if np.linalg.norm(target-self.target)<.15: self.target=target
                except ValueError: pass
                self.result["refined_target_world_m"]=self.target.tolist()
            goal=self.target+np.r_[.09*self.out,0.]
            if self.stable.update(self.position(obs,a,goal)):
                self.reference(obs)
                self.change("advance")
        elif self.phase=="advance":
            goal=self.target-np.r_[self.penetration*self.out,0.]
            self.position(obs,a,goal,.04)
            progress=float((self.target-self.mid(obs,i))[:2]@self.out)
            if progress<=.09-self.delay or self.closed(obs,i): a[i,8]=1.
            if self.stable.update((np.linalg.norm((world_to_base(self.mid(obs,i),pose)-world_to_base(goal,pose))[[0,2]])<.018 if self.prepositioned else np.linalg.norm(self.mid(obs,i)-goal)<.018)):
                self.change("close")
        elif self.phase=="close":
            a[i,8]=1.
            if self.n>=25:
                self.reference(obs)
                self.test_goal=self.mid(obs,i)+np.r_[.035*self.out,0.]
                self.change("tension")
        elif self.phase=="tension":
            if self.stable.update(self.position(obs,a,self.test_goal,.035)):
                self.change("verify")
        elif self.phase=="verify":
            if self.stable.update(self.evidence(obs)>=18 and self.closed(obs,i)):
                self.change("release")
            elif self.n>80: self.fail("Insufficient secondary visual grasp evidence")
        elif self.phase=="release":
            a[self.holder,8]=-1.
            if self.n>=15 and not self.closed(obs,self.holder):
                self.reference(obs)
                self.retain_goal=self.mid(obs,i)+np.array([0.,0.,.035])
                self.change("post_release_lift")
        elif self.phase=="post_release_lift":
            if self.stable.update(self.position(obs,a,self.retain_goal,.035)):
                self.change("retain")
        elif self.phase=="retain":
            if self.stable.count==0:
                self.stable=Stable(60)
            if self.stable.update(self.evidence(obs)>=12 and self.closed(obs,i) and not self.closed(obs,self.holder)):
                self.change("success")
            elif self.n>=160:
                self.fail("Could not sustain three seconds of visual retention after handoff")
        # Predict inward base motion from commanded translation; slow near holder,
        # suppress radial inward motion before entering the approximate envelope.
        if separation<.65:
            rot=rotation_wxyz(pose[3:])[:2,:2]
            radial=(pose[:2]-obs["base_pose_world"][self.holder,:2])/max(separation,1e-6)
            velocity=rot@a[i,:2]
            inward=float(velocity@radial)
            if inward<0:
                factor=float(np.clip((separation-self.min_sep-.015)/.18,0.,1.))
                velocity-=inward*(1-factor)*radial
            a[i,:2]=np.clip(rot.T@velocity,-.07,.07)
            a[i,2]=np.clip(a[i,2],-.07,.07)
        return a

    def diagnostics(self,obs):
        out={**self.result,"phase":self.phase}
        if self.robot is not None:
            out.update(base_separation_m=float(np.linalg.norm(obs["base_pose_world"][self.robot,:2]-obs["base_pose_world"][self.holder,:2])), closest_base_separation_m=self.closest if np.isfinite(self.closest) else None, midpoint_world_m=self.mid(obs,self.robot).tolist(),
                       near_blue_points=self.evidence(obs),
                       base_world_xy_m=obs["base_pose_world"][self.robot,:2].tolist())
        return out

def make_controller(params):
    return SuspendedGrasp(params)
