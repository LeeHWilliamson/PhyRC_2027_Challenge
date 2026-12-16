"""Insertion-only experiment. Compare visible rim depths along one hand-frame axis."""
import numpy as np

from bilateral_insertion import local_metrics
from contact_tolerant_insertion import ContactTolerantInsertion
from insertion_alignment import measure_alignment


def rim_gaps(points, hands, evidence=None):
    """Rows are ordered hands, columns are lower and upper visible trim.
    These bands approximate the edges and cannot certify an open aperture.
    """
    gaps = []
    for side, (x, y, z) in enumerate(hands):
        row = dict(side=side)
        if evidence is not None:
            evidence.append(row)
        patch = points[(abs(points[:, 0] - x) <= .045) &
                       (abs(points[:, 2] - z) <= .12)]
        row["samples"] = len(patch)
        if len(patch) < 12 or not np.isfinite(patch).all():
            row["reason"] = "sparse_or_invalid"
            return None
        # Match local_metrics' vertical envelope even with unequal edge visibility.
        # Keep the outer quartiles, clipped strictly to their own side of the hand.
        dz = patch[:, 2] - z
        low, q1, q3, high = np.percentile(dz, [10, 25, 75, 90])
        row["height_quantiles_from_hand_m"] = [float(v) for v in (low, q1, q3, high)]
        if not low < 0 < high:
            row["reason"] = "no_straddle"
            return None
        bands = [patch[(dz <= q1) & (dz < 0)], patch[(dz >= q3) & (dz > 0)]]
        row["band_counts"] = list(map(len, bands))
        if min(map(len, bands)) < 3:
            row["reason"] = "sparse_edge"
            return None
        gaps.append([float(y - np.median(b[:, 1])) for b in bands])
    return gaps


def depth_plan(rows):
    # Require the same sign on both bands in all three fresh observations.
    if len(rows) != 3 or any(row is None for row in rows):
        return dict(reason="missing_band")
    gaps = np.asarray(rows)
    if not np.isfinite(gaps).all() or gaps.min() < .08:
        return dict(reason="uncertain_or_near_contact")
    diff = gaps[:, 0] - gaps[:, 1]
    side = int(np.median(diff) < 0)
    signed = diff if side == 0 else -diff
    info = dict(band_delta_m=np.median(diff, axis=0).tolist())
    if signed.min() <= .01:
        return dict(info, reason="within_tolerance_or_disagreement")
    # Limit each advance to 2 cm and the smaller of the two median errors.
    distance = min(.02, float(np.median(signed, axis=0).min()))
    return dict(info, side=side, distance_m=distance, reason="candidate")


class FabricEntry(ContactTolerantInsertion):
    def reset(self):
        super().reset()
        self.depth_rows = []
        self.depth_moves = 0
        self.depth_side = None
        self.depth_start = None
        self.depth_stopped = False

    def observe_rim(self, obs):
        if self.phase != "pre_entry_check":
            return super().observe_rim(obs)
        if not self.vertical_rows:
            self.depth_rows = []
        try:
            _, points, hands, grasps = measure_alignment(obs, self.cal, self.rim_model, self.hands)
            self.latest = local_metrics(points, hands)
            self.latest.update(grasp_local_m=grasps.tolist(), step=self.total)
            evidence = []
            self.depth_rows.append(rim_gaps(points, hands, evidence))
            self.latest["depth_bands"] = evidence
        except (ValueError, StopIteration) as exc:
            self.latest = None
            self.result["last_rim_error"] = str(exc)
            self.depth_rows.append(None)
        return self.latest

    def begin_entry(self, obs):
        # Parent reaches here only after its normal vertical checks and retries.
        p = np.asarray(obs["base_pose_world"], float)[:, :2]
        log = self.result.setdefault("fabric_depth_checks", [])
        if self.depth_start is not None:
            log[-1]["measured_base_forward_m"] = ((p - self.depth_start) @ self.R[1, :2]).tolist()
            self.depth_start = None
        plan = depth_plan(self.depth_rows)
        plan.update(step=self.total, gaps_m=self.depth_rows)
        log.append(plan)
        if plan["reason"] != "candidate":
            return super().begin_entry(obs)
        side = plan["side"]
        if self.depth_stopped or self.depth_moves >= 2 or self.total > 1250:
            plan["reason"] = "budget_or_block"
        elif self.result["vertical_entry_state"] != "straddles":
            plan["reason"] = "uncertain_vertical"
        elif self.depth_side is not None and self.depth_side != side:
            plan["reason"] = "no_reversal"
        else:
            robot = int(self.side_order[side])
            offset = np.zeros((2, 2))
            offset[robot] = plan["distance_m"] * self.R[1, :2]
            safe, hit = self.correction_clear(obs, offset)
            plan.update(robot=robot, blocker=hit)
            if safe:
                plan["reason"] = "advance_one_side"
                self.depth_start = p.copy()
                self.depth_moves += 1
                self.depth_side = side
                self.base_goal = p + offset
                # Reuse live sweeps, settling, height control and clearance replanning.
                self.change("clearance_move")
                return
            plan["reason"] = "sweep_blocked"
        return super().begin_entry(obs)

    def fail(self, reason):
        super().fail(reason)
        if self.phase == "correction_abandoned":
            self.depth_stopped = True


def make_controller(params):
    return FabricEntry(params)
