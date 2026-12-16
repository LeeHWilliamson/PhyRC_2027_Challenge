"""One left-wrist retention experiment. No traversal or partner handoff."""
import numpy as np

from bilateral_insertion import BilateralInsertion
from probe_contact import ProbeContact
from geometry import rotation_wxyz
from contact_tolerant_insertion import ContactTolerantInsertion
from rear_neckline_grasp import RearNecklineGrasp


class WristAdvance(ProbeContact, ContactTolerantInsertion):
    # Experimental distance along the public hand-frame forward axis.
    def __init__(self, params):
        self.past_center = .30 if params.get("forearm_test") else .14
        # Preserve the original approach allowance plus the extra 16 cm.
        self.travel_limit = .40 + (self.past_center - .14)
        super().__init__(params)

    def begin_entry(self, obs):
        super().begin_entry(obs)
        self.right, self.left = map(int, self.side_order)
        self.stationary_start = np.asarray(obs["base_pose_world"])[self.right, :2].copy()
        gap = self.past_center - self.depth(obs)
        # A fixed 40 cm cap could stop before the wrist when the starting
        # gap alone was nearly 40 cm. Use the measured approach plus the
        # requested depth and the existing compliance allowance.
        if self.cal.get("continuous_entry"):
            self.travel_limit = max(self.travel_limit, gap + .04)
        # Leave room for the bilateral parent's 12 mm completion tolerance on
        # a short checkpoint restart. The actual stop below uses gripper depth.
        self.distance = float(np.clip(gap, .025, self.travel_limit))
        self.result.update(left_robot=self.left, right_robot=self.right,
                           advance_distance_m=self.distance, target_depth_m=self.past_center,
                           left_initial_gap_m=float(gap-self.past_center))

    def depth(self, obs):
        m, _, _ = self.measure(obs)
        return float((m[self.left]-self.origin) @ self.R[1])

    def base_commands(self, obs, goal, cap, feed=None):
        if self.phase != "advance":
            return super().base_commands(obs, goal, cap, feed)
        # Override the bilateral goal before the parent's velocity and action sweeps.
        target = self.advance_start.copy()
        direction = self.R[1, :2]
        position = np.asarray(obs["base_pose_world"])[self.left, :2]
        traveled = float((position - target[self.left]) @ direction)
        # Base yaw and arm compliance change the grip offset during travel.
        # Feed the same public FK measurement into both command and stop.
        remaining = self.past_center - self.depth(obs)
        limit = min(self.travel_limit, self.distance + .04)
        target[self.left] += np.clip(traveled + remaining, 0., limit) * direction
        a = super().base_commands(obs, target, min(cap, .15))
        a[self.right] = 0.
        return a


class WristRetention:
    def __init__(self, params):
        self.params = dict(params, hem_lift_m=.18)
        self.relief = bool(params.get("partner_relief"))
        self.observe_ticks = 60 if self.relief or params.get("forearm_test") else 20
        self.advance = WristAdvance(self.params)
        self.reset()

    def reset(self):
        self.advance.reset()
        self.collar = None
        self.stage = "entry"
        self.ticks = self.step = 0
        self.events = []
        self.release_samples = []
        self.reason = None
        self.max_drift = 0.
        self.spacing_log = []
        self.stable = self.waits = self.clear_ticks = 0
        self.slow = self.recovering = bool(self.params.get("resume_partner"))
        self.lane = 0.
        self.detour_y = None
        self.recovery_log = []

    @property
    def phase(self):
        if self.stage in ("partner_forward", "partner_inward"):
            if self.recovering:
                return self.stage + "_brake"
            if self.detour_y is not None:
                return "partner_outward"
        if self.stage == "after_release" and self.observe_ticks == 60:
            # stage_runner captures debug views whenever this label changes.
            return f"after_release_{self.ticks // 10 * 500:04d}ms"
        if self.stage == "entry":
            return self.advance.phase
        if self.stage == "collar":
            return "collar_" + self.collar.phase
        return self.stage

    def change(self, stage, **details):
        self.stage = stage
        self.ticks = 0
        self.events.append(dict(step=self.step, stage=stage, **details))

    def stop(self, reason):
        self.reason = reason
        self.change("failure", reason=reason)
        return np.zeros((2, 9), np.float32)

    def status(self, obs):
        if self.stage == "entry":
            c = self.advance
            if c.phase == "init" and self.params.get("resume_wrist_advance"):
                c.initialize(obs)
                if c.phase != "failure":
                    c.fit_envelopes(obs)
                    c.begin_entry(obs)
                    if self.params.get("resume_inward_veto"):
                        self.start_span = self.params["pre_relief_span_m"]
                        self.change("partner_settle", restored=True, **self.spacing(obs))
                    elif self.params.get("resume_partner"):
                        self.change("partner_forward", restored=True, **self.spacing(obs))
                    else:
                        self.events.append(dict(step=self.step, stage="restored_advance",
                                                depth_m=c.depth(obs)))
            if self.advance.status(obs) == "failure":
                self.stop(self.advance.result.get("reason", "Insertion failed"))
        elif self.stage == "collar":
            status = self.collar.status(obs)
            if status == "failure":
                self.stop(self.collar.result.get("reason", "Collar controller failed"))
            elif status == "unverified":
                if self.collar.lift_start is None:
                    self.stop(self.collar.result.get("completion", "No collar lift"))
                else:
                    rise = self.collar.measure(obs)[0][self.advance.left, 2] - self.collar.lift_start[2]
                    self.change("done", achieved_lift_m=float(rise))
        return {"failure": "failure", "done": "unverified"}.get(self.stage, "running")

    def spacing(self, obs):
        c = self.advance
        grasps = c.measure(obs)[0]
        xy = ((grasps - c.origin) @ c.R.T)[:, :2]
        return dict(grip_xy_m=xy.tolist(), span_m=float(np.linalg.norm(grasps[0]-grasps[1])),
                    lead_m=float(xy[c.left, 1]-xy[c.right, 1]))

    def partner_hold(self, cause, hit):
        self.waits += 1
        self.stable = self.clear_ticks = 0
        self.recovering = self.slow = True
        self.recovery_log.append(dict(step=self.step, cause=cause, collision=hit))
        if self.stage == "partner_inward" and cause == "command":
            # Never retry a blocked inward command. Both bases coast to rest.
            self.change("partner_settle", restored=False)
            return np.zeros((2, 9), np.float32)
        if self.waits >= 20:
            return self.stop("Partner motion veto")
        return np.zeros((2, 9), np.float32)

    def choose_lane(self, obs, xy):
        # Screen a lateral leg followed by a slow forward leg on the fresh map.
        # Offsets are absolute relative to the original lane, never cumulative.
        c = self.advance
        r = c.right
        p = np.asarray(obs["base_pose_world"])
        remaining = max(0., self.relief_goal[r, 1] - xy[r, 1])
        a = np.zeros((2, 9), np.float32)
        a[r, :2] = (rotation_wxyz(p[r, 3:]).T @ c.R[1])[:2] * .04 / .616
        times = np.linspace(0., remaining/.04, max(2, int(np.ceil(remaining/.005))+1))
        for outward in (0., .02, .04, .05):
            if outward < self.lane:
                continue
            x = self.nominal_x - outward
            offset = np.zeros((2, 2))
            offset[r] = (x - xy[r, 0]) * c.R[0, :2]
            clear, hit = c.correction_clear(obs, offset)
            if clear:
                old = c.last_collision
                c.last_collision = None
                clear = c.sweep(obs, a, horizons=times, base_offset=offset, prospective=True)
                hit = c.last_collision
                c.last_collision = old
            self.recovery_log.append(dict(step=self.step, candidate_m=outward,
                                          clear=bool(clear), collision=hit))
            if clear:
                self.lane = outward
                self.relief_goal[r, 0] = x
                self.detour_y = float(xy[r, 1]) if abs(x-xy[r, 0]) > .004 else None
                return True
        return False

    def partner_move(self, obs):
        # This is a separate two-grip maneuver, without the left-only travel goal.
        c = self.advance
        c.total += 1
        if not c.guard(obs):
            return self.stop(c.result.get("reason", "Partner grip lost"))
        c.refresh(obs)
        if c.mask.runtime_hold:
            return self.stop("Partner FK mismatch")
        p = np.asarray(obs["base_pose_world"], float)
        v = np.asarray(obs["base_twist_world"], float)
        data = self.spacing(obs)
        xy = np.asarray(data["grip_xy_m"])
        r, l = c.right, c.left
        if not np.isfinite(xy).all() or xy[l, 1] <= 0:
            return self.stop("Lost left grip depth during relief")
        if self.stage == "partner_settle":
            if self.ticks > 40:
                return self.stop("Partner release pose failed to settle")
        elif self.ticks == 1:
            if self.stage == "partner_forward":
                self.start_span = data["span_m"]
                self.relief_goal = xy.copy()
                self.nominal_x = float(xy[r, 0])
                # Leave at most a small longitudinal stagger. Never back the partner up.
                catch_up = max(0., data["lead_m"] - .015)
                self.catch_up = catch_up
                self.relief_goal[r, 1] += (catch_up if self.params.get("continuous_entry")
                                           else min(catch_up, .35))
            else:
                self.relief_goal[r, 0] = self.nominal_x + .02
        budget = 300 if self.slow else 150
        if self.stage == "partner_forward" and self.params.get("continuous_entry"):
            # Allow travel beyond the old 35 cm cap at the current speed.
            extra = max(0., self.catch_up - .35)
            budget += int(np.ceil(extra / (.04 if self.slow else .10) * 20))
        if self.ticks > budget:
            return self.stop("Partner motion failed to settle")
        speed = np.max(np.linalg.norm(v[:, :2], axis=1))
        coast = np.zeros((2, 9), np.float32)
        for i in (0, 1):
            coast[i, :2] = (rotation_wxyz(p[i, 3:]).T @ v[i, :3])[:2] / .616
            coast[i, 2] = v[i, 5] / 2.86
        if not c.sweep(obs, coast):
            return self.partner_hold("measured_motion", c.last_collision)
        if self.stage == "partner_settle":
            zero = np.zeros_like(coast)
            if not c.sweep(obs, zero):
                return self.partner_hold("stationary", c.last_collision)
            still = speed < .015 and np.max(np.abs(v[:, 5])) < .03
            self.stable = self.stable + 1 if still else 0
            if self.stable >= 5:
                self.change("release", fallback="inward_veto", depth_m=c.depth(obs),
                            hands=c.entry_sample(obs),
                            span_reduction_m=self.start_span-data["span_m"], **data)
            return zero
        if self.recovering:
            zero = np.zeros_like(coast)
            if not c.sweep(obs, zero):
                return self.partner_hold("stationary", c.last_collision)
            self.clear_ticks = self.clear_ticks + 1 if speed < .015 else 0
            if self.clear_ticks < 3:
                return zero
            if self.stage == "partner_forward" and not self.choose_lane(obs, xy):
                return self.partner_hold("no_clear_lane", None)
            self.recovering = False
        target = self.relief_goal.copy()
        if self.detour_y is not None:
            if abs(xy[r, 0] - target[r, 0]) < .003 and speed < .015:
                self.detour_y = None
            else:
                target[r, 1] = self.detour_y
        err = target - xy
        if self.ticks == 1 or self.ticks % 5 == 0:
            self.spacing_log.append(dict(step=self.step, stage=self.stage,
                                         goal_xy_m=target.tolist(), **data))
        close = self.detour_y is None and np.max(np.linalg.norm(err, axis=1)) < .009
        self.stable = self.stable + 1 if close and speed < .018 else 0
        if self.stable >= 5:
            self.stable = 0
            if self.stage == "partner_forward":
                self.change("partner_inward", hands=c.entry_sample(obs), **data)
            else:
                if data["span_m"] >= self.start_span and not self.params.get("continuous_entry"):
                    return self.stop("Grip separation did not decrease")
                self.change("release", depth_m=c.depth(obs), hands=c.entry_sample(obs),
                            span_reduction_m=self.start_span-data["span_m"], **data)
            return np.zeros((2, 9), np.float32)
        # Hold the left grasp against drift while tracking right grip position.
        goal = p[:, :2] + err @ c.R[:2, :2]
        cap = .10 if self.stage == "partner_forward" and not self.slow else .04
        a = BilateralInsertion.base_commands(c, obs, goal, cap)
        if not c.sweep(obs, a):
            return self.partner_hold("command", c.last_collision)
        a = c.monitor_progress(obs, a)
        if c.phase == "failure":
            return self.stop(c.result["reason"])
        return a

    def __call__(self, obs):
        zero = np.zeros((2, 9), np.float32)
        if self.status(obs) != "running":
            return zero
        self.step += 1
        self.ticks += 1
        c = self.advance
        if self.stage == "entry" and c.phase != "advance":
            return c(obs)  # normal two-robot preparation from roll
        closed = np.asarray(obs["gripper_close_command"], bool).reshape(2)
        if not closed[c.right]:
            return self.stop("Retained grip opened")
        p = np.asarray(obs["base_pose_world"])
        if self.stage in ("partner_forward", "partner_inward", "partner_settle"):
            if not closed[c.left]:
                return self.stop("Left grip opened during relief")
            return self.partner_move(obs)
        if not self.relief or self.stage in ("entry", "before_release"):
            self.max_drift = max(self.max_drift, float(np.linalg.norm(
                p[c.right, :2] - c.stationary_start)))
        if self.stage == "entry":
            if not closed[c.left]:
                return self.stop("Left grip opened during advance")
            if c.depth(obs) >= c.past_center - .01:
                self.change("before_release", depth_m=c.depth(obs), hands=c.entry_sample(obs))
                return zero
            a = c(obs)
            if c.phase == "advance":
                a = c.monitor_progress(obs, a)
            if c.phase == "failure":
                return self.stop(c.result.get("reason", "Advance vetoed"))
            if c.phase != "advance":
                return self.stop("Single-side travel stalled before wrist target")
            return a
        if self.stage == "before_release":
            if not closed[c.left]:
                return self.stop("Left grip opened early")
            speed = np.linalg.norm(np.asarray(obs["base_twist_world"])[c.left, :2])
            if self.ticks >= 40:
                return self.stop("Left base did not settle")
            if self.ticks >= 10 and speed < .015:
                # The wrist proxy was reached. Record recoil during settling
                # instead of requiring a second millimetric position target.
                depth = c.depth(obs)
                if not np.isfinite(depth) or depth <= 0:
                    return self.stop("Left grip no longer past the hand plane")
                self.change("partner_forward" if self.relief else "release", depth_m=depth,
                            recoil_m=self.events[-1]["depth_m"] - depth,
                            hands=c.entry_sample(obs))
            return zero
        if self.stage == "release":
            if not closed[c.left]:
                self.change("after_release", hands=c.entry_sample(obs))
                return zero
            if self.ticks >= 20:
                return self.stop("Release not accepted")
            zero[c.left, 8] = -1.
            return zero
        if self.stage == "after_release":
            if closed[c.left]:
                return self.stop("Released gripper closed unexpectedly")
            if self.ticks % 10 == 0 and self.ticks < self.observe_ticks:
                self.release_samples.append(dict(step=self.step, elapsed_s=self.ticks / 20.,
                                                 hands=c.entry_sample(obs)))
            if self.ticks >= self.observe_ticks:
                self.collar = RearNecklineGrasp(self.params)
                self.change("collar", hands=c.entry_sample(obs))
            return zero
        if self.collar.helper != c.left:
            return self.stop("Unexpected collar helper")
        a = self.collar(obs)
        if np.any(a[c.right]):
            return self.stop("Unexpected partner command")
        return a

    def diagnostics(self, obs):
        child = self.collar if self.collar is not None else self.advance
        d = child.diagnostics(obs)
        d["wrist_test"] = dict(events=self.events, phase=self.phase, reason=self.reason,
                               target_depth_m=self.advance.past_center,
                               observe_ticks=self.observe_ticks,
                               release_samples=self.release_samples,
                               partner_relief=self.relief, spacing_log=self.spacing_log,
                               partner_veto_ticks=self.waits, recovery_log=self.recovery_log,
                               max_stationary_base_drift_m=self.max_drift,
                               left_robot=self.advance.result.get("left_robot"),
                               retention_verified=False)
        return d


def make_controller(params):
    return WristRetention(params)
