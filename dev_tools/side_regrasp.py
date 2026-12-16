"""Simulator-only side regrasp from a completed paired traversal. No pull."""
import numpy as np
from scipy.spatial import cKDTree

from controller import bounded_position
from geometry import rotation_wxyz
from formation_turn import footprint
from perception import blue_mask, gold_mask
from right_entry import RightEntry


class SideRegrasp(RightEntry):
    contact_phases = ("release_side", "retention", "disengage", "level_wrist",
                      "select_patch", "over_cross", "descend", "close_patch", "hold_patch")

    def reset(self):
        super().reset()
        self.transferring = False
        self.goal = None
        self.result.update(targets=[], grasp_verified=False,
                           experiment="overarm side regrasp, stop after closure")

    def initialize(self, obs):
        super().initialize(obs)
        if self.phase == "failure":
            return
        # Stay inside the observed dressing corridor. Stop before the head.
        head = np.asarray(self.hands["head_proxy_world_m"])
        head_y = float((head-self.origin) @ self.R[1])
        start = self.result["start_depth_m"]
        self.paired_goal = max(0., min(.06, .35-start, head_y-.18-start))
        self.result.update(target_depth_m=start+self.paired_goal,
                           extra_travel_m=self.paired_goal)
        self.change("paired_finish")

    def paired_step(self, obs, grips, p, still):
        zero = np.zeros((2, 9), np.float32)
        progress = (grips-self.m0) @ self.R[1]
        self.result["grip_progress_m"] = progress.tolist()
        if self.phase == "paired_settle":
            if not self.sweep(obs, zero):
                self.fail("Unsafe stationary pose before release")
            elif self.stable.update(still):
                self.transferring = True
                self.change("release_side")
                self.side_start = p[self.right, :3].copy()
                self.result["release_grips_m"] = grips.tolist()
            return zero
        if (min(progress) >= self.paired_goal-.003 or self.n >= 100
                or max(self.result["front_travel_m"], self.result["right_travel_m"])
                >= self.paired_goal+.03):
            self.result["travel_stop"] = "target" if min(progress) >= self.paired_goal-.003 else "travel budget"
            self.change("paired_settle")
            return zero
        a = zero.copy()
        for i in (0, 1):
            speed = max(0., min(.03-4.*(progress[i]-min(progress)),
                                4.*(self.paired_goal-progress[i])))
            a[i, :2] = (rotation_wxyz(p[i, 3:]).T @ self.R[1])[:2]*speed/.616
        if not self.sweep(obs, a):
            self.result.update(travel_stop="forward sweep blocked", forward_block=self.last_collision)
            self.change("paired_settle")
            return zero
        return self.monitor_progress(obs, a)

    def fabric(self, obs):
        prepared = self.mask.prepare(obs, runtime=True)
        clouds, sources = [], []
        for i, pose in enumerate(obs["base_pose_world"]):
            k = i+3
            rgb = obs["rgb"][k]
            z = obs["depth"][k, ..., 0]
            valid = obs["depth_valid"][k, ..., 0].astype(bool) & (z > .08) & (z < 8.)
            blue = blue_mask(rgb)
            v, u = np.nonzero(valid & (blue | gold_mask(rgb)))
            h, w = z.shape
            f = w/(2*np.tan(np.deg2rad(self.hfov)/2))
            d = z[v, u]
            pts = np.column_stack(((u-(w-1)/2)*d/f, (v-(h-1)/2)*d/f, d))
            pts = (pts @ self.matrix[:3, :3].T+self.matrix[:3, 3]) @ rotation_wxyz(pose[3:]).T+pose[:3]
            if len(pts):
                keep = ~self.grid.robot_mask(pts, obs, prepared)
                clouds.append(pts[keep])
                sources.append(np.column_stack((np.full(len(u), k), u, v, blue[v, u]))[keep])
        if not clouds or self.mask.runtime_hold:
            return np.empty((0, 3)), np.empty((0, 4), int)
        points = np.concatenate(clouds)
        _, ids = np.unique(np.floor(points/.006), axis=0, return_index=True)
        return points[ids], np.concatenate(sources)[ids]

    def plan(self, obs, grips, targets):
        # Solve extension and residual base travel in the hand frame. The
        # lateral displacement limit is relative to release, never cumulative.
        i = self.right
        p = np.asarray(obs["base_pose_world"], float)
        q = np.asarray(obs["joint_position"], float)
        trial = q.copy()
        trial[i, 4:8] += .0025
        axis = (self.tip_fk(trial, p)[i]-self.tip_fk(q, p)[i]) @ self.R.T / .01
        if axis[0] < .25:
            return None
        err = (targets-grips[i]) @ self.R.T
        ext = q[i, 4:8].sum()
        delta = np.clip(err[:, 0]/axis[0], -ext, .46-ext)
        residual = err[:, :2]-delta[:, None]*axis[:2]
        offset = (p[i, :3]-self.side_start) @ self.R.T
        residual[:, 0] = np.clip(residual[:, 0]+offset[0], -.03, .18)-offset[0]
        residual[:, 1] = np.clip(residual[:, 1]+offset[1], -.25, .12)-offset[1]
        miss = np.linalg.norm(err[:, :2]-delta[:, None]*axis[:2]-residual, axis=1)
        return delta, residual, miss

    def separated(self, obs, grips, target, extension, shift):
        # Sweep the partner boxes against the high reach, vertical approach
        # and open-to-closed finger poses. Live sweeps still check the scene.
        i = self.right
        future = dict(obs)
        q = future["joint_position"] = np.array(obs["joint_position"], float)
        p = future["base_pose_world"] = np.array(obs["base_pose_world"], float)
        p[i,:2] += shift @ self.R[:2,:2]
        q[i,4:8] += extension/4
        drop = target[2]-grips[i,2]
        fingers = q[i,11:13].copy()
        support = footprint(self.physical, obs)[self.front]
        lo = np.array([v.min(0) for _, v in support])
        hi = np.array([v.max(0) for _, v in support])
        for fraction in (0., .5, 1.):
            q[i,11:13] = fingers + fraction*(self.q0[i,11:13]-fingers)
            for _, v in footprint(self.physical, future)[i]:
                low, high = v.min(0), v.max(0)
                low[2] += min(0., drop)
                high[2] += max(0., drop)
                if np.any(np.all(hi+.012 >= low, 1) & np.all(high+.012 >= lo, 1)):
                    return False
        return True

    def select(self, obs, grips, refine=False):
        pts, src = self.fabric(obs)
        local = (pts-self.origin) @ self.R.T
        # Restrict the descent to the exposed upper panel between the arms.
        central = min(.14, float(min(abs(self.hl[:, 0]))-.045))
        keep = ((abs(local[:, 0]) < central) & (local[:, 1] > .01) & (local[:, 1] < .39)
                & (local[:, 2] > -.055) & (local[:, 2] < .15)
                & (np.linalg.norm(pts-grips[self.front], axis=1) > .12))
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
        valid = (dist[:, -1] < .045) & (up > .45) & (values[:, 1] > 1e-5)
        plan = self.plan(obs, grips, pts[ids])
        if plan is None:
            return None
        delta, residual, miss = plan
        valid &= miss < .018
        if not valid.any():
            return None
        x, y, z = local[ids].T
        score = (abs(x) + .75*abs(residual[:, 0]) + .2*abs(residual[:, 1])
                 + 3*miss - .18*y - .45*z - .04*up - .02*src[ids, 3])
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

    def __call__(self, obs):
        if not self.transferring:
            return super().__call__(obs)
        a = np.zeros((2, 9), np.float32)
        if self.status(obs) != "running":
            return a
        self.total += 1
        self.n += 1
        i = self.right
        closed = np.asarray(obs["gripper_close_command"], bool).reshape(2)
        p = np.asarray(obs["base_pose_world"], float)
        q = np.asarray(obs["joint_position"], float)[i]
        ctl = np.asarray(obs["controller_target"], float)[i]
        v = np.asarray(obs["base_twist_world"], float)
        grips, _, counts = self.measure(obs)
        if not closed[self.front]:
            self.fail("Front support opened")
            return a
        if not all(np.isfinite(x).all() for x in (p, q, ctl, v, grips)):
            self.fail("Invalid transfer measurement")
            return a
        self.refresh(obs)
        if self.mask.runtime_hold:
            self.fail("Transfer FK mismatch")
            return a
        offset = (p[i,:3]-self.side_start) @ self.R.T
        self.result.update(side_offset_m=offset.tolist(), side_grip_m=grips[i].tolist(),
                           support_z_m=float(grips[self.front,2]))
        if offset[0] > .20 or (p[i,:3]-self.origin) @ self.R[0] >= min(self.hl[:,0])-.22:
            self.fail("Side base clearance exhausted")
            return a
        coast = a.copy()
        for j in (0, 1):
            coast[j,:2] = (rotation_wxyz(p[j,3:]).T @ v[j,:3])[:2]/.616
            coast[j,2] = v[j,5]/2.86
        if not self.sweep(obs, coast):
            self.fail("Transfer measured motion veto")
            return a
        if self.n > 180:
            self.fail("Transfer phase stalled: "+self.phase)
            return a
        ext = float(q[4:8].sum())
        if self.phase == "release_side":
            if closed[i]:
                a[i,8] = -1.
            else:
                self.change("retention")
                self.retract = max(.02, ext-.16)
        elif self.phase == "retention":
            if self.n >= 60:
                self.change("disengage")
        elif self.phase == "disengage":
            if ext <= self.retract+.01:
                self.change("raise_side")
            else:
                a[i,4] = bounded_position(self.retract-ext, ctl[1]-ext, 1.21, .08, 4.)
        elif self.phase == "raise_side":
            self.high = max(self.result["estimated_hand_top_m"]+.09, grips[self.front,2]+.07)
            if grips[i,2] >= self.high-.01 or (self.n >= 65 and grips[i,2] >= self.high-.045):
                self.change("level_wrist")
            else:
                a[i,3] = bounded_position(self.high-grips[i,2], ctl[0]-q[3], 1.54, .07)
        elif self.phase == "level_wrist":
            if np.max(abs(q[8:11])) < .05:
                self.high = float(grips[i,2])
                self.change("select_patch")
            else:
                a[i,5:8] = np.clip(-.8*ctl[2:5], -.12, .12)
        elif self.phase == "select_patch":
            if self.n == 1 or self.n % 10 == 0:
                self.goal = self.select(obs, grips)
                if self.goal is not None:
                    self.change("over_cross")
                elif self.n >= 40:
                    self.fail("No visible reachable upper patch")
        elif self.phase in ("over_cross", "descend"):
            cross = self.phase == "over_cross"
            err = self.goal-grips[i]
            if cross:
                # Check the actual underside of the extended tool at arm level.
                # Only compare against the proxy where a link overlaps the arm span.
                underside = min((float(v[:,2].min()) for _, v in footprint(self.physical, obs)[i]
                                 if max((v-self.origin) @ self.R[0]) >= min(self.hl[:,0])-.05),
                                default=float(grips[i,2]))
                margin = underside-self.result["estimated_hand_top_m"]
                self.result["min_overhead_margin_m"] = min(
                    margin, self.result.get("min_overhead_margin_m", margin))
                if margin <= 0 or grips[i,2] < self.result["estimated_hand_top_m"]+.04:
                    self.fail("Lost overhead clearance")
                    return a
            if cross and np.linalg.norm(err[:2]) < .022 and np.linalg.norm(v[i,:2]) < .015:
                target = self.select(obs, grips, refine=True)
                if target is not None:
                    self.goal = target
                self.change("descend")
                return a
            if not cross and np.linalg.norm(err) < .025:
                self.result.update(closure_error_m=float(np.linalg.norm(err)), near_blue=counts)
                self.change("close_patch")
                return a
            plan = self.plan(obs, grips, self.goal[None,:])
            if plan is None:
                self.fail("Side extension points away from center")
                return a
            delta, residual, _ = plan
            world = residual[0] @ self.R[:2,:2]
            speed = min(2., .055/max(np.linalg.norm(world), 1e-6))
            a[i,:2] = (rotation_wxyz(p[i,3:]).T @ np.r_[world, 0.])[:2]*speed/.616
            a[i,4] = bounded_position(delta[0], ctl[1]-ext, 1.21, .07)
            if not cross:
                a[i,3] = bounded_position(err[2], ctl[0]-q[3], 1.54, .04)
        elif self.phase == "close_patch":
            a[i,8] = 1.
            if closed[i] and self.n >= 20:
                a[i,8] = 0.
                self.change("hold_patch")
        elif self.phase == "hold_patch":
            if not closed[i]:
                self.fail("Side grip reopened")
            elif self.n >= 20:
                self.result.update(closure_grips_m=grips.tolist(), final_patch_near_blue=counts)
                self.change("unverified")
        if closed[i] and self.phase not in ("release_side", "close_patch", "hold_patch", "unverified", "failure"):
            self.fail("Unexpected early side closure")
            return np.zeros_like(a)
        if self.mask.runtime_hold or (a.any() and not self.sweep(obs, a)):
            self.fail("Transfer FK or command veto")
            return np.zeros_like(a)
        return self.monitor_progress(obs, a)


def make_controller(params):
    return SideRegrasp(dict(params, paired_traversal=True))
