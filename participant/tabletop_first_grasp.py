"""G2: acquire one side of table-supported shirt, other robot stays open.
Public observations only. Success is a visual retention proxy, not attachment truth.
"""
import numpy as np
from dual_tabletop_pregrasp import DualTabletopPregrasp
from controller import bounded_position, Stable
from geometry import rotation_wxyz, world_to_base
from pickup_policy import cloud
from rolling_pickup import garment_local
from perception import blue_mask, gold_mask

class FirstGrasp(DualTabletopPregrasp):
    def __init__(self,params):
        self.edge_gap=float(params.get("edge_gap_m",.025))
        self.pull=float(params.get("retention_pull_m",.035))
        self.probe=float(params.get("retention_lift_m",.035))
        self.contact_clearance=float(params.get("contact_clearance_m",.003))
        if not .015<=self.edge_gap<=.04 or not .02<=self.pull<=.05 or not .02<=self.probe<=.05 or not 0<=self.contact_clearance<=.01:
            raise ValueError("Invalid G2 parameters")
        super().__init__(params)

    def reset(self):
        super().reset()
        self.close_sent=False; self.contact_count=0
        self.visual_history=[]; self.contact_history=[]; self.transitions=[]
        self.max_tracking_lag=0.; self.last_visual=None
        self.contact_seek_start=None; self.contact_seek_steps=0
        self.open_gap_reference=None; self.contact_evidence=None

    def change(self,phase):
        self.transitions.append(dict(step=self.total,phase=phase))
        super().change(phase)

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure": return
        i=self.robot
        tips,mid,vertical=self.measure(obs,i)
        if vertical<.9 or self.geometry(obs,i)-self.surface[i]<.05:
            self.fail("Expected rolled open hover from G1"); return
        pose=obs["base_pose_world"][i]
        ctl=np.asarray(obs["controller_target"][i],float)
        self.fixed_wrist=np.asarray(obs["controller_target"])[:,2:5].copy()
        self.other_ctl=np.asarray(obs["controller_target"][0,:5]).copy()
        self.initial_arm=float(ctl[1])
        self.initial_mid=mid.copy()
        # Measure near edge from both cameras in active robot base frame.
        p=self.cloth_world(obs,blue_only=False)
        local=(p-pose[:3])@rotation_wxyz(pose[3:])
        lower=world_to_base(tips[np.argmin(tips[:,2])],pose)
        band=local[(abs(local[:,1]-lower[1])<.035)&
                   (abs(p[:,2]-self.surface[i])<.045)]
        if len(band)<15:
            self.fail("Insufficient garment points in insertion corridor"); return
        edge=float(np.quantile(band[:,0],.05))
        retract=float(lower[0]-edge+self.edge_gap)
        if not .015<=retract<=.20 or ctl[1]-retract<0:
            self.fail("Observed edge outside feasible retraction range"); return
        self.arm_goal=float(ctl[1]-retract)
        # Return approximately to demonstrated hover reach, not a fixed 9 cm scoop.
        self.insert_goal=self.initial_arm
        self.insert_distance=self.insert_goal-self.arm_goal
        self.close_distance=max(.012,min(self.insert_distance-.008,self.edge_gap+.008))
        self.baseline_cloud=self.cloth_world(obs)
        self.baseline_local_upper=self.local_upper(self.baseline_cloud,mid)
        self.result.update(edge_base_x_m=edge,edge_corridor_points=len(band),
            planned_retraction_m=retract,arm_retracted_target_m=self.arm_goal,
            insertion_target_m=self.insert_goal,planned_insertion_m=self.insert_distance,
            close_after_measured_insertion_m=self.close_distance,
            initial_tip_midpoint_world_m=mid.tolist(),baseline_local_upper_m=self.baseline_local_upper)
        self.edge_x=edge
        try:
            self.table_z,table_stats=self.estimate_table(obs,lower,edge)
        except ValueError as exc:
            self.fail(str(exc)); return
        self.result.update(table_estimate=table_stats,table_surface_m=self.table_z,
            fabric_above_table_m=float(self.surface[i]-self.table_z),
            descent_goal_mesh_m=float(self.table_z+self.contact_clearance),
            contact_strategy="slow bounded contact seeking",
            contact_seek_max_extra_target_m=.012,
            contact_seek_max_lag_m=.012,
            contact_deflection_threshold_m=.002,
            contact_deflection_table_proximity_m=.002)
        self.reference(obs); self.change("retract")

    def estimate_table(self,obs,lower,edge):
        # Exposed nonfabric support near the insertion corridor, not a
        # privileged table pose or a fixed world height.
        pose=obs["base_pose_world"][self.robot]
        surface=self.surface[self.robot]
        all_points=[]; camera_counts=[]
        for j in (0,1):
            k=j+3
            rgb=obs["rgb"][k]; z=obs["depth"][k,...,0]
            valid=obs["depth_valid"][k,...,0].astype(bool)&np.isfinite(z)&(z>.08)&(z<5.)
            v,u=np.nonzero(valid&~(blue_mask(rgb)|gold_mask(rgb)))
            h,w=z.shape; f=w/(2*np.tan(np.deg2rad(self.hfov/2)))
            d=z[v,u]
            optical=np.column_stack(((u-w/2)*d/f,(v-h/2)*d/f,d))
            b=obs["base_pose_world"][j]
            p=(optical@self.matrix[:3,:3].T+self.matrix[:3,3])@rotation_wxyz(b[3:]).T+b[:3]
            local=(p-pose[:3])@rotation_wxyz(pose[3:])
            keep=(abs(local[:,1]-lower[1])<.12)&(local[:,0]>edge-.18)&(local[:,0]<edge+.12)&(p[:,2]>surface-.10)&(p[:,2]<surface+.008)
            p=p[keep]
            p=p[~self.grid.robot_mask(p,obs,self.transforms)]
            all_points.append(p); camera_counts.append(len(p))
        p=np.concatenate(all_points)
        if len(p)<30: raise ValueError("Insufficient exposed support depth near insertion corridor")
        # Find a dominant horizontal band, then require spatial support.
        z=p[:,2]; bins=np.arange(surface-.105,surface+.016,.005)
        counts,_=np.histogram(z,bins)
        best=int(np.argmax(counts)); center=(bins[best]+bins[best+1])/2
        plane=p[abs(z-center)<.0075]
        if len(plane)<30 or np.ptp(plane[:,0])<.025 or np.ptp(plane[:,1])<.025:
            raise ValueError("No spatially supported horizontal table estimate")
        height=float(np.median(plane[:,2]))
        if not -.005<=surface-height<=.09:
            raise ValueError("Table estimate inconsistent with observed cloth")
        return height,dict(candidate_points=len(p),camera_candidate_counts=camera_counts,
            plane_points=len(plane),plane_z_quantiles_m=np.quantile(plane[:,2],[.05,.5,.95]).tolist(),
            plane_xy_span_m=np.ptp(plane[:,:2],axis=0).tolist(),
            surface_m=height)

    def cloth_world(self,obs,blue_only=True):
        if blue_only:
            return np.concatenate([cloud(obs,j,self.matrix) for j in (0,1)])
        out=[]
        for j in (0,1):
            pose=obs["base_pose_world"][j]
            out.append(garment_local(obs,j,self.matrix)@rotation_wxyz(pose[3:]).T+pose[:3])
        return np.concatenate(out)

    def local_upper(self,p,mid):
        near=p[np.linalg.norm(p[:,:2]-mid[:2],axis=1)<.10]
        return float(np.quantile(near[:,2],.95)) if len(near)>=10 else float(self.surface[self.robot])

    def visual(self,obs):
        i=self.robot
        tips,mid,_=self.measure(obs,i)
        p=self.cloth_world(obs)
        # Small elevated patch near the gripper, while most visible fabric stays low.
        high=max(self.surface[i]+.018,self.baseline_local_upper+.012)
        near=p[(np.linalg.norm(p[:,:2]-mid[:2],axis=1)<.095)&
               (abs(p[:,2]-mid[2])<.09)&(p[:,2]>high)]
        low=p[abs(p[:,2]-self.surface[i])<.035]
        gap=float(np.linalg.norm(tips[0]-tips[1]))
        return dict(elevated_near_pixels=int(len(near)),table_height_pixels=int(len(low)),
                    visible_blue_points=int(len(p)),fingertip_origin_distance_m=gap,
                    elevated_threshold_m=float(high),local_upper_m=self.local_upper(p,mid))

    def retained(self,e):
        # Require a locally raised patch AND substantial remaining low fabric.
        return e["elevated_near_pixels"]>=8 and e["table_height_pixels"]>=30

    def status(self,obs):
        if self.phase=="init": self.initialize(obs)
        if self.phase=="success":
            e=self.visual(obs); self.last_visual=e
            if not bool(np.asarray(obs["gripper_close_command"][1]).item()) or bool(np.asarray(obs["gripper_close_command"][0]).item()) or not self.retained(e):
                self.fail("Retention proxy lost during settling")
        return self.phase if self.phase in ("success","failure") else "running"

    def __call__(self,obs):
        a=np.zeros((2,9),np.float32)
        if self.status(obs)!="running": return a
        self.total+=1; self.n+=1
        self.transforms=self.model.prepare(obs,runtime=True)
        if self.model.runtime_hold or any(any(v["finger_mismatch"]) for v in self.model.last_validation):
            if len(self.events)<100:
                self.events.append(dict(step=self.total,phase=self.phase,validation=self.model.last_validation,
                    measured_grasp_pose_base=np.asarray(obs["grasp_pose_base"]).tolist(),
                    measured_fingertip_position_base=np.asarray(obs["fingertip_position_base"]).tolist()))
        i=self.robot
        pose=obs["base_pose_world"][i]
        tips,mid,vertical=self.measure(obs,i)
        ctl=np.asarray(obs["controller_target"][i],float)
        pending=self.pending(obs)
        low=self.geometry(obs,i)
        surface=self.surface[i]
        table=self.table_z
        closed=np.asarray(obs["gripper_close_command"]).reshape(2)
        if closed[0] or (closed[i] and not self.close_sent):
            self.fail("Unexpected gripper intent"); return a
        for j,p in enumerate(obs["base_pose_world"]):
            if np.linalg.norm(p[:2]-self.start[j,:2])>.035 or abs(p[2]-self.start[j,2])>.018 or rotation_wxyz(p[3:])[2,2]<.995:
                self.fail("Base displacement or tilt guard"); return a
        if np.max(abs(np.asarray(obs["controller_target"])[:,2:5]-self.fixed_wrist))>.025 or np.max(abs(obs["controller_target"][0,:5]-self.other_ctl))>.02:
            self.fail("Unexpected wrist or waiting robot target change"); return a
        if self.n>300:
            self.fail("Acquisition phase timeout"); return a
        self.max_tracking_lag=max(self.max_tracking_lag,float(np.max(abs(pending))))
        if self.close_sent: a[i,8]=1.
        if self.total%10==0 or self.phase in ("descend","insert","close_hold"):
            lower=world_to_base(tips[np.argmin(tips[:,2])],pose)
            self.contact_history.append(dict(step=self.total,phase=self.phase,lowest_mesh_m=float(low),
                lower_tip_origin_m=float(tips[:,2].min()),pending_m=pending.tolist(),arm_target_m=float(ctl[1]),
                mesh_clearance_above_table_m=float(low-table),mesh_clearance_above_fabric_m=float(low-surface),
                lower_tip_edge_penetration_m=float(lower[0]-self.edge_x),
                lower_tip_base_m=lower.tolist(),close_command_sent=bool(self.close_sent),
                measured_close_intent=bool(closed[i]),fingertip_origin_distance_m=float(np.linalg.norm(tips[0]-tips[1]))))
        if self.phase=="retract":
            a[i,4]=np.clip(4*(self.arm_goal-ctl[1])/1.21,-.08,.08)
            if self.stable.update(abs(ctl[1]-self.arm_goal)<.005 and abs(pending[1])<.01):
                self.open_gap_reference=float(np.linalg.norm(tips[0]-tips[1]))
                self.result["open_gap_reference_m"]=self.open_gap_reference
                self.reference(obs); self.prev_low=low; self.change("descend"); a[i,4]=0
        elif self.phase=="descend":
            speed=(low-self.prev_low)/.05; self.prev_low=low
            if low<table-.012 or pending[0]<-.020 or ctl[0]<self.ref_ctl[0]-.20:
                self.fail("Descent exceeded compliance/travel budget"); return np.zeros_like(a)
            gap=float(np.linalg.norm(tips[0]-tips[1]))
            deflection=self.open_gap_reference-gap
            seeking=self.contact_seek_start is not None and not closed[i] and not self.close_sent
            lift_contact=seeking and pending[0]<-.006 and abs(speed)<.004 and low<table+.015
            finger_contact=seeking and abs(low-table)<=.002 and deflection>=.002
            contact=lift_contact or finger_contact
            self.contact_evidence=dict(lift_compliance=bool(lift_contact),
                finger_deflection=bool(finger_contact),gap_reduction_m=float(deflection),
                mesh_clearance_table_m=float(low-table),lift_tracking_lag_m=float(-pending[0]),
                lower_mesh_speed_m_s=float(speed))
            self.contact_history[-1].update(self.contact_evidence)
            self.contact_count=self.contact_count+1 if contact else 0
            if self.contact_count>=5:
                self.result.update(contact_mode="probable_compliance" if lift_contact else "probable_finger_deflection",
                    contact_evidence=self.contact_evidence.copy(),
                    contact_lowest_mesh_m=float(low),contact_tip_origins_world_m=tips.tolist(),contact_lag_m=float(pending[0]),
                    contact_mesh_clearance_table_m=float(low-table),contact_mesh_clearance_fabric_m=float(low-surface),
                    contact_seek_steps=self.contact_seek_steps,contact_consecutive_frames=self.contact_count,
                    contact_seek_extra_target_m=float(self.contact_seek_start-ctl[0]))
                self.contact_pending=float(pending[0])
                self.reference(obs); self.insert_start=float(obs["grasp_pose_base"][i,0]); self.change("insert")
            else:
                # Approach the visual plane first. Then seek physical contact
                # with a small, bounded extra downward setpoint, rather than
                # accepting a geometric hover as contact.
                if self.contact_seek_start is None and low<=table+.012:
                    self.contact_seek_start=float(ctl[0])
                    self.result["contact_seek_started_step"]=self.total
                if self.contact_seek_start is None:
                    a[i,3]=bounded_position(table+self.contact_clearance-low,pending[0],1.54,.025,3.)
                else:
                    self.contact_seek_steps+=1
                    remaining=.012-(self.contact_seek_start-float(ctl[0]))
                    # Do not keep pushing when lag appears. Allow a sustained
                    # stall to be evaluated with no additional command.
                    if remaining>0 and pending[0]>-.012 and not self.contact_count:
                        a[i,3]=-min(.005,remaining/(1.54*.05))
                    if self.contact_seek_steps>=120:
                        self.fail("No probable table contact within bounded descent")
                        return np.zeros_like(a)
                self.result.update(contact_seek_steps=self.contact_seek_steps,
                    contact_consecutive_frames=self.contact_count,
                    contact_seek_extra_target_m=(float(self.contact_seek_start-ctl[0])
                        if self.contact_seek_start is not None else 0.))
        elif self.phase=="insert":
            # Deliberate near-table contact is allowed for fingers only.
            if low<table-.015 or self.contact_pending+pending[0]<-.04 or abs(pending[1])>.04:
                self.fail("Insertion exceeded compliance budget"); return np.zeros_like(a)
            travel=float(obs["grasp_pose_base"][i,0]-self.insert_start)
            self.result["measured_insertion_m"]=travel
            a[i,4]=np.clip(4*(self.insert_goal-ctl[1])/1.21,0.,.05)
            if travel>=self.close_distance:
                if not self.close_sent:
                    lower=world_to_base(tips[np.argmin(tips[:,2])],pose)
                    self.result["closure_event"]=dict(step=self.total,measured_insertion_m=travel,
                        lower_tip_edge_penetration_m=float(lower[0]-self.edge_x),
                        lowest_mesh_m=float(low),mesh_clearance_table_m=float(low-table),
                        mesh_clearance_fabric_m=float(low-surface))
                self.close_sent=True; a[i,8]=1.
            if self.stable.update(abs(ctl[1]-self.insert_goal)<.005 and abs(pending[1])<.012):
                if not self.close_sent:
                    self.fail("Insertion ended before closure threshold"); return np.zeros_like(a)
                self.change("close_hold"); a[i,4]=0
        elif self.phase=="close_hold":
            if self.n>=20:
                self.reference(obs); self.probe_goal=float(mid[2]+self.probe); self.change("probe")
        elif self.phase=="probe":
            a[i,3]=bounded_position(self.probe_goal-mid[2],pending[0],1.54,.035,4.)
            if self.stable.update(abs(self.probe_goal-mid[2])<.008 and abs(pending[0])<.012):
                self.reference(obs); self.pull_goal=float(max(0.,ctl[1]-self.pull)); self.change("pull"); a[i,3]=0
        elif self.phase=="pull":
            a[i,4]=np.clip(4*(self.pull_goal-ctl[1])/1.21,-.035,0.)
            if self.stable.update(abs(ctl[1]-self.pull_goal)<.005 and abs(pending[1])<.012):
                self.change("verify"); a[i,4]=0
        elif self.phase=="verify":
            e=self.visual(obs); self.last_visual=e
            self.visual_history.append(dict(step=self.total,**e))
            if self.stable.update(self.retained(e)):
                self.change("success")
            elif self.n>=60:
                self.fail("No stable visual retention proxy; inspect actual grasp")
        if self.phase=="failure": return np.zeros_like(a)
        # Check non-finger components on observed nonfabric depth. The lower
        # finger is intentionally near the table in descend/insert/close.
        if np.any(a[i,3:5]) and not self.contact_sweep(obs,a):
            self.refresh(obs)
            if not self.contact_sweep(obs,a):
                self.fail("Observed non-contact component sweep obstruction")
                return np.zeros_like(a)
        return a

    def contact_sweep(self,obs,a):
        i=self.robot
        if self.map_step<0 or self.total-self.map_step>=5: self.refresh(obs)
        p=self.grid.obstacle_points
        pose=obs["base_pose_world"][i]
        local=(p-pose[:3])@rotation_wxyz(pose[3:])
        q=np.asarray(obs["joint_position"][i],float)
        dq=np.zeros(13); dq[3]=a[i,3]*1.54*.10; dq[4:8]=a[i,4]*1.21*.10/4
        current=self.physical.transforms(q)
        for fraction in (.5,1.):
            future=self.physical.transforms(q+fraction*dq)
            for link,name,lo,hi in self.physical.boxes:
                if np.allclose(current[link],future[link],atol=1e-7): continue
                if self.phase in ("descend","insert","close_hold") and "gripper_finger" in name: continue
                t=future[link]
                xyz=(local-t[:3,3])@t[:3,:3]
                hit=np.all((xyz>=lo-.006)&(xyz<=hi+.006),axis=1)
                if np.any(hit):
                    self.last_sweep=dict(component=name,phase=self.phase,step=self.total,points_world_m=p[hit][:30].tolist())
                    return False
        return True

    def diagnostics(self,obs):
        d=super().diagnostics(obs)
        d.update(close_sent=self.close_sent,transitions=self.transitions,contact_history=self.contact_history,
                 max_tracking_lag_m=self.max_tracking_lag,visual_history=self.visual_history,
                 retention_proxy=self.last_visual,retention_confirmed_by="public visual proxy only")
        return d

def make_controller(params):
    return FirstGrasp(params)
