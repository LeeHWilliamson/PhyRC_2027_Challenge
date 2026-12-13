"""Passive navigation telemetry; only public observations and existing depth map."""
from collections import deque
import numpy as np

BASE_RADIUS=.214785
WINDOW=40
SAMPLE_INTERVAL=10

def capsule_gap(points,a,b,radius):
    d=b-a
    t=np.clip((points-a)@d/max(float(d@d),1e-12),0,1)
    return float(np.min(np.linalg.norm(points-a-t[:,None]*d,axis=1)-radius))

class NavigationTelemetry:
    def __init__(self):
        self.trajectory=[[],[]]
        self.distance=np.zeros(2)
        self.last_pose=None
        self.window=deque(maxlen=WINDOW+1)
        self.stalls=[]
        self.last_stall=None
        self.clearance=[]
        self.minimum={}
        self.latest=None
        self.last_clearance_step=None

    def sample(self,step,phase,robot,goal,obs,action,grid,observation_step):
        p=np.asarray(obs["base_pose_world"],float)
        xy=p[:,:2]
        if self.last_pose is not None:
            self.distance+=np.linalg.norm(xy-self.last_pose,axis=1)
        self.last_pose=xy.copy()
        for i in (0,1):
            if not self.trajectory[i] or np.linalg.norm(xy[i]-self.trajectory[i][-1])>=.01:
                self.trajectory[i].append(xy[i].tolist())
        if robot is not None and goal is not None and phase in ("navigate","approach"):
            goal=np.asarray(goal,float)
            pos=xy[robot].copy()
            cmd=float(np.linalg.norm(action[robot,:2]))
            speed=float(np.linalg.norm(obs["base_twist_world"][robot,:2]))
            key=(robot,phase,tuple(goal))
            if self.window and self.window[-1][0]!=key: self.window.clear()
            self.window.append((key,step,pos,cmd,speed,float(np.linalg.norm(pos-goal))))
            if len(self.window)==WINDOW+1:
                w=list(self.window)
                progress=w[0][5]-w[-1][5]
                travelled=float(np.linalg.norm(np.diff(np.array([x[2] for x in w]),axis=0),axis=1).sum())
                mean_cmd=float(np.mean([x[3] for x in w]))
                mean_speed=float(np.mean([x[4] for x in w]))
                kind=None
                if progress<.01 and w[-1][5]>.035:
                    if mean_cmd<.01: kind="little_or_no_translation_command"
                    elif travelled<.01: kind="commanded_but_little_motion"
                    elif travelled>.03 and np.linalg.norm(w[-1][2]-w[0][2])<.015: kind="backtracking_or_oscillation"
                    else: kind="motion_without_waypoint_progress"
                if kind and self.last_stall!=(key,kind):
                    self.stalls.append(dict(step=step,robot=robot,phase=phase,kind=kind,
                        window_steps=WINDOW,progress_m=progress,travelled_m=travelled,
                        mean_normalized_translation_command=mean_cmd,mean_measured_speed_m_s=mean_speed,
                        waypoint_world_xy=goal.tolist()))
                self.last_stall=(key,kind) if kind else None
        else:
            self.window.clear(); self.last_stall=None
        # Partner gap sampled each tick; environment at map refresh only.
        pair=float(np.linalg.norm(xy[0]-xy[1])-2*BASE_RADIUS)
        self.record_min("partner_base_disc_gap_m",pair,step)
        if grid is not None and observation_step>=0 and observation_step!=self.last_clearance_step:
            self.last_clearance_step=observation_step
            pts=grid.obstacle_points
            rows=[]
            from geometry import rotation_wxyz
            for i in (0,1):
                row=dict(robot=i,base_planar_gap_m=None,arm_capsule_gap_m=None,
                         wrist_sphere_gap_m=None,finger_capsule_gap_m=None,head_envelope_gap_m=None)
                if len(pts):
                    local=(pts-p[i,:3])@rotation_wxyz(p[i,3:])
                    low=local[(local[:,2]>=0)&(local[:,2]<=.24)]
                    if len(low): row["base_planar_gap_m"]=float(np.min(np.linalg.norm(low[:,:2],axis=1))-BASE_RADIUS)
                    g=np.asarray(obs["grasp_pose_base"][i,:3],float)
                    tips=np.asarray(obs["fingertip_position_base"][i],float)
                    row["arm_capsule_gap_m"]=capsule_gap(local,np.array([.06,g[1],g[2]]),g,.095)
                    row["wrist_sphere_gap_m"]=float(np.min(np.linalg.norm(local-g,axis=1))-.12)
                    row["finger_capsule_gap_m"]=min(capsule_gap(local,g,t,.065) for t in tips)
                    radial=np.linalg.norm(local[:,:2],axis=1)-.24
                    vertical=np.maximum(1.48-local[:,2],local[:,2]-1.65)
                    row["head_envelope_gap_m"]=float(np.min(np.hypot(np.maximum(radial,0),np.maximum(vertical,0))+np.minimum(np.maximum(radial,vertical),0)))
                for k,v in row.items():
                    if k!="robot" and v is not None: self.record_min(f"r{i}_{k}",v,step)
                rows.append(row)
            self.latest=dict(step=step,observation_step=observation_step,phase=phase,
                             supported_points=len(pts),partner_base_disc_gap_m=pair,robots=rows)
            self.clearance.append(self.latest)

    def record_min(self,key,value,step):
        if key not in self.minimum or value<self.minimum[key]["value_m"]:
            self.minimum[key]=dict(value_m=value,step=step)

    def summary(self):
        return dict(distance_travelled_m=self.distance.tolist(),stall_events=self.stalls,
                    minimum_estimated_clearance=self.minimum,latest_clearance=self.latest,
                    clearance_sample_count=len(self.clearance),
                    caveat="Observed filtered depth only; null means no relevant samples. Negative envelope gaps are approximate, not physical collision proof. Partner base disc gap excludes arms. Environment samples only on map refresh.")

    def save(self,path):
        import json
        path.write_text(json.dumps(dict(summary=self.summary(),trajectory_world_xy=self.trajectory,
                         clearance_history=self.clearance),indent=2,allow_nan=False)+"\n")
