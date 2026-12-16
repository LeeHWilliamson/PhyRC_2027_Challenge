"""Development-only lower side grip and staggered pull, using public RGB-D."""
import numpy as np
from scipy.spatial import cKDTree
from side_regrasp import SideRegrasp
from shoulder_feed import ShoulderFeed
from geometry import rotation_wxyz, yaw_from_pose
from occupancy_nav import Grid
from approach_mapping import shaded_fabric_mask
from insertion_alignment import frame


class LowerSideGrip(SideRegrasp):
    def __call__(self, obs):
        if self.phase == "init" and self.cal.get("resume_lower"):
            self.initialize(obs)
        return super().__call__(obs)

    def initialize(self, obs):
        if self.cal.get("resume_lower"):
            self.resume_selection(obs)
            return
        super().initialize(obs)
        if self.phase == "failure":
            return
        self.old_side = self.m0[self.right].copy()
        self.paired_goal = 0.
        self.result.update(experiment="lower side regrasp only", extra_travel_m=0.,
                           target_depth_m=self.result["start_depth_m"],
                           old_side_grip_m=self.old_side.tolist(),
                           requested_drop_m=.05)
        self.change("paired_settle")

    def resume_selection(self, obs):
        # Initialize from the actual open-side state, not a synthetic closed
        # observation. Preserve the original release-relative travel bound.
        closed = np.asarray(obs["gripper_close_command"], bool).reshape(2)
        m, _, counts = self.measure(obs)
        if not closed[self.front] or closed[self.right] or counts[self.front] < 8:
            self.fail("Expected open side and supported collar on resume")
            return
        self.m0 = m.copy()
        self.center = m[:,:2].mean(0)
        self.pose0 = np.asarray(obs["base_pose_world"], float).copy()
        self.yaw0 = np.array([yaw_from_pose(p) for p in self.pose0])
        self.q0 = np.asarray(obs["joint_position"], float).copy()
        self.ctl0 = np.asarray(obs["controller_target"], float).copy()
        self.gap0 = np.asarray(obs["fingertip_origin_distance"], float).reshape(2)
        self.ext0 = self.q0[:,4:8].sum(1)
        self.q0[self.right,11:13] = np.asarray(self.cal["previous_closed_fingers"],float)
        hands = np.asarray([h["center_world_m"] for h in sorted(self.hands["hands"],key=lambda h:h["side"])],float)
        self.origin,self.R = frame(hands,np.asarray(self.hands["head_proxy_world_m"],float))
        self.hl = (hands-self.origin) @ self.R.T
        self.old_side = np.asarray(self.cal["previous_side_grip"],float)
        self.side_start = np.asarray(self.cal["previous_release_base"],float)
        self.high = float(m[self.right,2])
        self.grid = Grid(self.center,res=.05,half=3.,local_height_aware=True)
        self.grid.robot_geometry = self.mask
        self.grid.fabric_mask_fn = shaded_fabric_mask
        self.refresh(obs)
        self.result.update(collar_robot=self.front,right_robot=self.right,
                           estimated_hand_top_m=float(self.origin[2]+max(self.hl[:,2])+.035),
                           old_side_grip_m=self.old_side.tolist(),requested_drop_m=.05,
                           experiment="lower side regrasp only",resume_lower=True)
        if self.mask.runtime_hold or not self.sweep(obs,np.zeros((2,9),np.float32)):
            self.fail("Unsafe restored transfer pose")
            return
        if np.max(abs(self.q0[self.right,8:11])) >= .05:
            self.fail("Restored side wrist is not level")
            return
        self.transferring = True
        self.change("select_patch")

    def select(self, obs, grips, refine=False):
        pts, src = self.fabric(obs)
        local = (pts-self.origin) @ self.R.T
        # Restrict the descent to the exposed upper panel between the arms.
        central = min(.14, float(min(abs(self.hl[:, 0]))-.045))
        keep = ((abs(local[:, 0]) < central) & (local[:, 1] > .01) & (local[:, 1] < .39)
                & (local[:, 2] > -.16) & (local[:, 2] < .15)
                & (np.linalg.norm(pts-grips[self.front], axis=1) > .12))
        # Seek a visibly lower patch than the released side grip. Prefer
        # the hem, but never invent a hidden fabric target.
        # Height preference is soft; keep exposed reachable patches.
        self.result['patch_selection'] = dict(points=int(len(pts)),region=int(keep.sum()))
        if refine:
            keep &= np.linalg.norm(pts-self.goal, axis=1) < .045
        ids = np.flatnonzero(keep)
        if len(pts) < 6 or not len(ids):
            return None
        # Estimate surface normal and reject lower layers visible through gaps.
        dist, neighbors = cKDTree(pts).query(pts[ids], k=6)
        near = pts[neighbors]
        centered = near-near.mean(axis=1, keepdims=True)
        values, vectors = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
        up = abs(vectors[:, 2, 0])
        valid = (dist[:, -1] < .045) & (up > .15) & (values[:, 1] > 1e-5)
        self.result['patch_selection']['surface'] = int(valid.sum())
        plan = self.plan(obs, grips, pts[ids])
        if plan is None:
            return None
        delta, residual, miss = plan
        valid &= miss < .018
        self.result['patch_selection']['reachable'] = int(valid.sum())
        if not valid.any():
            return None
        x, y, z = local[ids].T
        gold = pts[~src[:, 3].astype(bool)]
        hem_dist = (cKDTree(gold).query(pts[ids])[0] if len(gold)
                    else np.full(len(ids), .10))
        score = (abs(x) + .75*abs(residual[:, 0]) + .2*abs(residual[:, 1])
                 + 3*miss + 2.*abs(pts[ids,2]-(self.old_side[2]-.05))
                 + .8*np.minimum(hem_dist,.15) - .04*up)
        if refine:
            score += 2*np.linalg.norm(pts[ids]-self.goal, axis=1)
        tried = set()
        for j in np.argsort(score):
            if not valid[j]:
                continue
            k = ids[j]
            if np.any((np.linalg.norm(pts[:, :2]-pts[k, :2], axis=1) < .02)
                      & (pts[:, 2] > pts[k, 2]+.025)):
                continue
            cell = tuple(np.floor(local[k]/.015).astype(int))
            if cell in tried:
                continue
            tried.add(cell)
            if not self.separated(obs, grips, pts[k], delta[j], residual[j]):
                self.result["rejected_overlap"] = self.result.get("rejected_overlap", 0)+1
                continue
            self.result["targets"].append(dict(step=self.total, world_m=pts[k].tolist(),
                local_m=local[k].tolist(), camera_uv=src[k,:3].tolist(), blue=bool(src[k,3]),
                normal_z=float(up[j]), base_delta_m=residual[j].tolist()))
            return pts[k].copy()
        return None


class StaggeredPull(ShoulderFeed):
    def initialize(self, obs):
        super().initialize(obs)
        if self.phase == "failure":
            return
        self.goals = np.zeros(2)
        self.goals[self.right] = min(.10, self.room[self.right])
        self.goals[self.front] = min(.05, self.room[self.front],
                                     max(0., self.goals[self.right]-.05))
        if self.goals[self.right] < .048:
            self.fail("Insufficient side travel before head buffer")
            return
        self.result.update(experiment="staggered side-first pull",
                           staggered_goals_m=self.goals.tolist(),
                           lead_target_m=.05)
        self.change("side_lead")

    def paired_step(self, obs, grips, p, still):
        a = np.zeros((2,9), np.float32)
        progress = (grips-self.m0) @ self.R[1]
        pair = (grips[self.right]-grips[self.front]) @ self.R.T
        remaining = self.room-progress
        self.result.update(grip_progress_m=progress.tolist(), pair_now_m=pair.tolist(),
                           head_buffer_remaining_m=remaining.tolist(),
                           side_lead_m=float(progress[self.right]-progress[self.front]))
        if not np.isfinite(progress).all() or not np.isfinite(pair).all():
            self.fail("Invalid grip geometry")
            return a
        if self.phase == "paired_stop":
            if self.stable.update(still):
                self.change("unverified")
            return a
        if min(remaining) <= 0 or max(self.result["front_travel_m"],
                                       self.result["right_travel_m"]) >= .13:
            self.result["partial_motion"] = "Head or base travel budget reached"
            self.record(progress, pair, "paired_stop")
            return a
        if self.phase == "side_lead" and progress[self.right] >= .047:
            self.record(progress, pair, "lead_hold")
            return a
        if self.phase == "lead_hold":
            if self.n >= 20 and still:
                self.record(progress, pair, "staggered_continue")
            return a
        goals = self.goals.copy()
        if self.phase == "side_lead":
            goals[self.right] = min(.05, goals[self.right])
            movers = (self.right,)
        else:
            movers = (self.right,self.front)
            if np.all(progress >= goals-.003):
                self.record(progress, pair, "paired_stop")
                return a
        for i in movers:
            speed = max(0., min(.02, 4.*(goals[i]-progress[i]), 4.*remaining[i]))
            if self.phase == "staggered_continue" and i == self.front:
                speed = min(speed, max(0., 4.*(progress[self.right]-progress[i]-.04)))
            a[i,:2] = (rotation_wxyz(p[i,3:]).T @ self.R[1])[:2]*speed/.616
        if not self.sweep(obs, a):
            self.fail("Staggered pull command veto")
            return np.zeros_like(a)
        return self.monitor_progress(obs, a)


def make_controller(params):
    cls = StaggeredPull if params.get("staggered_pull") else LowerSideGrip
    return cls(dict(params, paired_traversal=True))
