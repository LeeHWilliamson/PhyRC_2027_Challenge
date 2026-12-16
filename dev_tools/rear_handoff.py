"""Development probe: release collar, retract, route behind human, pull side."""
import numpy as np
from right_entry import RightEntry
from geometry import rotation_wxyz
from controller import bounded_position

class RearHandoff(RightEntry):
    def initialize(self, obs):
        super().initialize(obs)
        if self.phase == "failure":
            return
        head = np.asarray(self.hands["head_proxy_world_m"],float)
        self.room = float((head-self.m0[self.right]) @ self.R[1]-.18)
        self.pull_goal = max(0.,min(.15,self.room))
        self.rear = head[:2]+.65*self.R[1,:2]
        self.result.update(experiment="rear handoff",pull_goal_m=self.pull_goal,
                           rear_goal_world_m=self.rear.tolist())
        self.change("release_collar")

    def allow_garment_contact(self,i):
        return i == self.right or self.phase == "release_collar"

    def advisory_hand_hit(self,i,name,j,dt,prospective):
        return i == self.right and super().advisory_hand_hit(i,name,j,dt,prospective)

    contact_phases = ("release_collar","retract_collar","route_rear","rear_settle")

    def __call__(self,obs):
        a = np.zeros((2,9),np.float32)
        if self.status(obs)!="running":
            return a
        self.total+=1
        self.n+=1
        f,r=self.front,self.right
        p=np.asarray(obs["base_pose_world"],float)
        q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float)
        v=np.asarray(obs["base_twist_world"],float)
        closed=np.asarray(obs["gripper_close_command"],bool).reshape(2)
        grips,_,counts=self.measure(obs)
        if not np.isfinite(np.r_[p.ravel(),q.ravel(),ctl.ravel(),v.ravel(),grips.ravel()]).all() or not closed[r]:
            self.fail("Side grip intent or measurement lost")
            return a
        self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Rear handoff FK mismatch")
            return a
        progress=float((grips[r]-self.m0[r])@self.R[1])
        rear_error=float(np.linalg.norm(p[f,:2]-self.rear))
        self.result.update(side_pull_m=progress,rear_error_m=rear_error,
                           near_blue_points=counts,head_buffer_remaining_m=self.room-progress)
        if self.total>1500 or np.linalg.norm(p[r,:2]-self.pose0[r,:2])>.18:
            self.fail("Rear handoff travel or time budget")
            return a
        if self.phase=="release_collar":
            if closed[f]:
                a[f,8]=-1.
            else:
                self.change("retract_collar")
            # Avoid pulling while the departing fingers are still closing on cloth.
        elif closed[f]:
            self.fail("Collar unexpectedly closed")
            return a
        elif self.phase=="retract_collar":
            ext=float(q[f,4:8].sum())
            if ext<.035 and abs(ctl[f,1]-ext)<.015:
                self.change("route_rear")
            else:
                a[f,4]=bounded_position(.02-ext,ctl[f,1]-ext,1.21,.08,4.)
        elif self.phase=="route_rear":
            if rear_error<.12:
                self.change("rear_settle")
            else:
                # Replan from live head RGB-D and current holding base.
                self.grid.inflate(.34,p[r,:2],.55)
                goal=self.grid.cell(self.rear)
                options=self.grid.search(p[f,:2],[goal])
                if goal not in options:
                    # Nearby rear cells are acceptable, not a fixed exact pose.
                    goals=[self.grid.cell(self.rear+dx*self.R[0,:2]+dy*self.R[1,:2])
                           for dx in (-.25,0.,.25) for dy in (0.,.15,.30)]
                    options=self.grid.search(p[f,:2],goals)
                if not options:
                    self.result["route_wait_ticks"]=self.result.get("route_wait_ticks",0)+1
                    if self.result["route_wait_ticks"]>60:
                        self.fail("No observed route behind human")
                        return a
                else:
                    self.result["route_wait_ticks"]=0
                    _,path=min(options.values(),key=lambda x:x[0])
                    self.result["route_world_m"]=[x.tolist() for x in path]
                    if len(path)<=1:
                        self.change("rear_settle")
                    else:
                        start=self.grid.cell(p[f,:2])
                        target=path[1]
                        for point in path[2:8]:
                            if self.grid.clear(start,self.grid.cell(point),escape=True):
                                target=point
                            else:
                                break
                        delta=target-p[f,:2]
                        speed=min(.12,3.*np.linalg.norm(delta))
                        a[f,:2]=(rotation_wxyz(p[f,3:]).T@np.r_[delta,0.])[:2]*speed/(.616*max(np.linalg.norm(delta),1e-9))
        elif self.phase=="rear_settle":
            if progress>=self.pull_goal-.003 and self.stable.update(np.max(np.linalg.norm(v[:,:2],axis=1))<.015):
                self.change("unverified")
                return a
        if self.phase!="release_collar":
            gap=min(self.pull_goal-progress,self.room-progress)
            if counts[r]>=8 and gap>.003:
                a[r,:2]=(rotation_wxyz(p[r,3:]).T@self.R[1])[:2]*min(.02,4.*gap)/.616
            elif counts[r]<8:
                self.result["side_low_cloth_ticks"]=self.result.get("side_low_cloth_ticks",0)+1
                if self.result["side_low_cloth_ticks"]>60:
                    self.fail("Side cloth evidence lost")
                    return np.zeros_like(a)
        coast=np.zeros_like(a)
        for i in (0,1):
            coast[i,:2]=(rotation_wxyz(p[i,3:]).T@v[i,:3])[:2]/.616
            coast[i,2]=v[i,5]/2.86
        if not self.sweep(obs,coast):
            self.fail("Rear handoff measured motion veto")
            return np.zeros_like(a)
        if a.any() and not self.sweep(obs,a):
            self.result["combined_veto"]=self.last_collision
            # Permit one independently clear motion, not a blind combined move.
            for i in (r,f):
                alone=np.zeros_like(a)
                alone[i]=a[i]
                if alone.any() and self.sweep(obs,alone):
                    return self.monitor_progress(obs,alone)
            self.fail("Rear handoff command veto")
            return np.zeros_like(a)
        return self.monitor_progress(obs,a)

def make_controller(params):
    return RearHandoff(dict(params,paired_traversal=True))
