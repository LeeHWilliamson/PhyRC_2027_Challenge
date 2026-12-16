"""Development-only single-hand insertion from an expanded hem.

Move the whole formation, not the grippers relative to one another.
Visible rim bounds supply a provisional target, not a threading certificate.
"""
import numpy as np
from bilateral_insertion import BilateralInsertion
from insertion_alignment import measure_alignment, section
from controller import bounded_position
from geometry import rotation_wxyz


class ApertureEntry(BilateralInsertion):
    def reset(self):
        super().reset()
        self.samples=[]
        self.goal=None
        self.lift_goal=None
        self.next_phase=None
        self.blocker=None

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure":
            return
        self.start=np.asarray(obs["base_pose_world"],float)[:,:2].copy()
        self.start_lift=np.asarray(obs["joint_position"],float)[:,3].copy()
        self.start_grips=self.measure(obs)[0].copy()
        self.start_roll=np.asarray(obs["joint_position"],float)[:,10].copy()
        self.side=int(self.cal.get("target_side_index",1))
        if self.side not in (0,1):
            self.fail("Invalid target side")
            return
        self.result.update(target_side_index=self.side, target_hand_side=2*self.side-1,
                           limitation="Single hand target; visible envelope only; no threading verdict",
                           no_release=True, advance_speed_m_s=.03)
        self.change("sample_baseline")

    def status(self,obs):
        if self.phase=="init":
            self.initialize(obs)
        return self.phase if self.phase in ("failure","unverified") else "running"

    def sample(self,obs,label):
        row=dict(label=label,step=self.total-1)
        grips=self.measure(obs)[0]
        p=np.asarray(obs["base_pose_world"],float)[:,:2]
        row.update(grips_world_m=grips.tolist(),
                   actual_grip_delta_local_m=((grips-self.start_grips)@self.R.T).tolist(),
                   actual_base_delta_local_m=((p-self.start)@self.R[:2,:2].T).tolist(),
                   grip_span_m=float(np.linalg.norm(grips[1,:2]-grips[0,:2])),
                   formation_drift_m=float(np.linalg.norm((grips[1]-grips[0])-(self.start_grips[1]-self.start_grips[0]))))
        try:
            _,points,h,_=measure_alignment(obs,self.cal,self.rim_model,self.hands)
            lo,hi=np.percentile(points[:,0],[5,95])
            x=float(lo+(.25+.5*self.side)*(hi-lo))
            s=section(points,x,band=.045)
            row["quarter_section"]=s
            row["quarter_x_m"]=x
            row["hand_section"]=section(points,h[self.side,0],band=.045)
            if s is not None:
                row["pocket_center_local_m"]=[x,s["depth_center_m"],s["z_center_m"]]
                row["pocket_error_local_m"]=(h[self.side]-row["pocket_center_local_m"]).tolist()
        except (ValueError,StopIteration) as exc:
            row["rim_error"]=str(exc)
        self.samples.append(row)
        return row

    def move(self,obs,delta,phase,next_phase):
        delta=np.asarray(delta,float)
        p=np.asarray(obs["base_pose_world"],float)[:,:2]
        q=np.asarray(obs["joint_position"],float)[:,3]
        goal=p+delta[:2]@self.R[:2,:2]
        lift=q+delta[2]
        # Shared translations preserve the relaxed relative formation.
        if (np.max(abs((goal-self.start)@self.R[0,:2]))>.24 or
                np.max(abs((goal-self.start)@self.R[1,:2]))>.42 or
                np.max(abs(lift-self.start_lift))>.16):
            self.fail("Requested common translation exceeds probe bounds")
            return
        self.goal=goal
        self.lift_goal=lift
        self.next_phase=next_phase
        self.result.setdefault("commands",[]).append(dict(
            step=self.total,phase=phase,delta_local_m=delta.tolist(),
            bases_world_xy=goal.tolist(),lift_m=lift.tolist()))
        self.change(phase)

    def __call__(self,obs):
        zero=np.zeros((2,9),np.float32)
        if self.status(obs)!="running":
            return zero
        self.total+=1
        self.n+=1
        if not self.guard(obs):
            return zero
        if self.total-self.last_map>=5:
            self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Runtime FK mismatch")
            return zero
        p=np.asarray(obs["base_pose_world"],float)
        v=np.asarray(obs["base_twist_world"],float)
        q=np.asarray(obs["joint_position"],float)
        ctl=np.asarray(obs["controller_target"],float)
        grips=self.measure(obs)[0]
        if np.linalg.norm((grips[1]-grips[0])-(self.start_grips[1]-self.start_grips[0]))>.035:
            self.fail("Relaxed formation drift exceeded 3.5 cm")
            return zero
        if np.max(abs(q[:,10]-self.start_roll))>np.deg2rad(6):
            self.fail("Uncommanded wrist drift")
            return zero
        coast=zero.copy()
        for i in (0,1):
            coast[i,:2]=(rotation_wxyz(p[i,3:]).T@v[i,:3])[:2]/.616
            coast[i,2]=v[i,5]/2.86
        if not self.sweep(obs,coast):
            self.fail("Measured-motion sweep veto")
            return zero
        if self.phase=="sample_baseline":
            row=self.sample(obs,"baseline")
            if "pocket_error_local_m" not in row:
                self.fail("No visible target pocket after restore")
                return zero
            e=row["pocket_error_local_m"]
            # First translate laterally and vertically, without forward motion.
            self.move(obs,[e[0],0.,e[2]],"align","sample_aligned")
            return zero
        if self.phase=="sample_aligned":
            row=self.sample(obs,"aligned")
            if "pocket_error_local_m" not in row:
                self.fail("No visible pocket after alignment")
                return zero
            e=np.asarray(row["pocket_error_local_m"])
            if abs(e[0])>.025 or abs(e[2])>.025:
                if not self.result.get("alignment_retry"):
                    self.result["alignment_retry"]=True
                    self.move(obs,[e[0],0.,e[2]],"align_retry","sample_aligned")
                else:
                    self.fail("Residual pocket alignment exceeds 2.5 cm")
                return zero
            # Stop first with pocket center 6 cm distal to the hand center.
            travel=float(np.clip(e[1]-.06,0.,.32))
            self.move(obs,[0.,travel,0.],"stage","sample_staged")
            return zero
        if self.phase=="sample_staged":
            row=self.sample(obs,"staged")
            if "pocket_error_local_m" not in row:
                self.fail("No visible pocket before insertion")
                return zero
            e=np.asarray(row["pocket_error_local_m"])
            if abs(e[0])>.035 or abs(e[2])>.035 or not -.02<=e[1]<=.12:
                self.fail("Staged pocket no longer near intended hand")
                return zero
            # Aim for visible pocket center 8 cm past hand center. Not an
            # anatomical wrist estimate or a verified sleeve path.
            self.entry_start=p[:,:2].copy()
            self.entry_distance=float(np.clip(e[1]+.08,.04,.20))
            self.result["requested_entry_m"]=self.entry_distance
            self.move(obs,[0.,min(.05,self.entry_distance),0.],"advance_1","sample_entry_1")
            return zero
        if self.phase.startswith("sample_entry_"):
            k=int(self.phase.rsplit("_",1)[1])
            self.sample(obs,"entry_"+str(k))
            progress=float(np.mean((p[:,:2]-self.entry_start)@self.R[1,:2]))
            self.result["actual_entry_m"]=progress
            remaining=self.entry_distance-progress
            if remaining<=.005 or k>=5:
                self.change("hold")
            else:
                self.move(obs,[0.,min(.05,remaining),0.],
                          "advance_"+str(k+1),"sample_entry_"+str(k+1))
            return zero
        if self.phase=="hold":
            if self.n>=40:
                self.sample(obs,"final")
                self.change("unverified")
            return zero
        if self.phase=="settle":
            quiet=(np.max(np.linalg.norm(v[:,:2],axis=1))<.012 and
                   np.max(abs(v[:,5]))<.03 and np.max(abs(ctl[:,0]-q[:,3]))<.005)
            if self.n>=15 and quiet:
                self.change(self.next_phase)
            elif self.n>=60:
                self.fail("Formation failed to settle")
            return zero
        if self.phase.startswith(("align","stage","advance_")):
            arrived=(np.max(np.linalg.norm(self.goal-p[:,:2],axis=1))<.003 and
                     np.max(abs(self.lift_goal-q[:,3]))<.004)
            if arrived:
                self.change("settle")
                return zero
            if self.n>=400:
                self.fail("Common translation timed out")
                return zero
            a=self.base_commands(obs,self.goal,.03)
            for i in (0,1):
                a[i,3]=bounded_position(self.lift_goal[i]-q[i,3],ctl[i,0]-q[i,3],1.54,.025/1.54,4.)
            if not self.sweep(obs,a):
                self.blocker=self.last_collision
                self.fail("Commanded translation sweep veto")
                return zero
            return a
        self.fail("Unexpected phase")
        return zero

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out.update(aperture_entry_samples=self.samples,entry_blocker=self.blocker,
                   threading_verified=False)
        return out


def make_controller(params):
    return ApertureEntry(params)
