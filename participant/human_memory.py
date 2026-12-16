"""Episode-local world estimates from the public RGB-D head cameras only."""
from collections import Counter
import numpy as np
from geometry import yaw_from_pose, wrap_angle
from hand_localization import propose_hands, fuse_proposals
from human_localization import localize
from robot_mask_model import RobotMaskModel


def agrees(head, forward, other_head, other_forward):
    """Tighter than the G7 in-motion rejection thresholds (25 cm, 35 degrees)."""
    return (np.linalg.norm(head-other_head) <= .15 and
            forward @ other_forward >= np.cos(np.deg2rad(25)))


class HumanMemory:
    """One vote per distinct observing viewpoint, no cross-episode state.

    Clusters are anchored at the first observation to avoid chained drift.
    The head-camera mounts are fixed to the bases. Movement of a robot
    that did not supply a seed does not count as a new view.
    """
    def __init__(self, params):
        self.matrix = np.asarray(params["head_base_from_optical"], float)
        self.hfov = params["horizontal_fov_deg"]
        self.model = RobotMaskModel.load(params["robot_mask_model_path"], .025)
        self.groups = []
        self.samples = Counter()
        self.reasons = Counter()
        self.last_tick = -1
        self.last = {}
        self.partial = None
        self.cached = None

    def sample(self, obs, stage, tick):
        if tick <= self.last_tick:
            return
        self.last_tick = tick
        self.samples[stage] += 1
        result = localize(obs, self.matrix, self.hfov, self.model)
        self.record(result, obs["base_pose_world"], stage, tick)

    def record(self, result, poses, stage, tick):
        valid = [c for c in result["candidates"] if c["orientation"]["status"] == "provisional"]
        self.last = dict(stage=stage, tick=tick, candidates=len(result["candidates"]),
                         provisional=len(valid))
        if result["geometry_hold"]:
            self.reasons["geometry hold"] += 1
            return
        if len(valid) != 1:
            self.reasons["multiple orientations" if valid else "no orientation"] += 1
            for candidate in result["candidates"]:
                o = candidate["orientation"]
                if "torso_proxy_world_m" in o and not valid:
                    self.partial = dict(tick=tick, stage=stage, cameras=candidate["cameras"],
                        head=o["head_proxy_world_m"], torso=o["torso_proxy_world_m"], reason=o["reason"])
                if not valid:
                    self.reasons[o["reason"]] += 1
            return
        c = valid[0]
        o = c["orientation"]
        head = np.asarray(o["head_proxy_world_m"], float)
        torso = np.asarray(o["torso_proxy_world_m"], float)
        f = np.asarray(o["forward_xy"], float)
        if not np.isfinite(np.r_[head,torso,f]).all() or np.linalg.norm(f) < 1e-6:
            self.reasons["invalid pose"] += 1
            return
        f = f/np.linalg.norm(f)
        views = {}
        for cam in c["cameras"]:
            pose = poses[cam-3]
            views[cam] = np.r_[pose[:2], yaw_from_pose(pose)]
        group = next((g for g in self.groups if agrees(head,f,g[0]["head"],g[0]["f"])), None)
        if group is None:
            group = []
            self.groups.append(group)
        # Avoid letting a long static grasp dominate a brief scan. Up to
        # 48 separated views per cluster; retain early evidence at occlusion.
        def seen(cam, pose):
            for row in group:
                prev = row["views"].get(cam)
                if prev is not None and np.linalg.norm(pose[:2]-prev[:2]) < .03 and abs(
                        wrap_angle(pose[2]-prev[2])) < np.deg2rad(3):
                    return True
            return False
        if len(group)>=48 or all(seen(k,v) for k,v in views.items()):
            self.reasons["redundant view"] += 1
            return
        hands = [{k:v for k,v in p.items() if k!="indices"}
                 for p in propose_hands(result,head,f)]
        group.append(dict(stage=stage,tick=tick,head=head,torso=torso,f=f,views=views,hands=hands))
        self.cached = None

    def consensus(self):
        if self.cached is not None:
            return self.cached
        ranked = sorted(self.groups,key=len,reverse=True)
        out = dict(status="uncertain",view_counts=[len(g) for g in ranked])
        self.cached = out
        if not ranked:
            return out
        best = ranked[0]
        head = np.median([r["head"] for r in best],axis=0)
        f = np.mean([r["f"] for r in best],axis=0)
        f /= np.linalg.norm(f)
        out.update(head_proxy_world_m=head.tolist(),forward_xy=f.tolist(),
                   torso_proxy_world_m=np.median([r["torso"] for r in best],axis=0).tolist(),
                   observations=[dict(tick=r["tick"],stage=r["stage"],cameras=sorted(r["views"])) for r in best],
                   head_spread_m=max(float(np.linalg.norm(r["head"]-head)) for r in best),
                   angle_spread_deg=max(float(np.degrees(np.arccos(np.clip(r["f"]@f,-1,1)))) for r in best))
        if len(best)<3:
            out["reason"]="fewer than three viewpoints"
        elif len(ranked)>1 and 2*len(ranked[1])>=len(best):
            out["reason"]="competing pose clusters"
        elif not all(agrees(head,f,r["head"],r["f"]) for r in best):
            out["reason"]="inconsistent views"
        else:
            out["status"]="provisional"
            # Preserve raw episode-local proposals from the accepted pose cluster.
            out["early_hands"]=fuse_proposals((r["tick"],r["hands"]) for r in best)
            out["early_hand_proposals"]=[dict(tick=r["tick"], proposals=r["hands"])
                                         for r in best]
        return out

    def report(self):
        return dict(samples=dict(self.samples),rejections=dict(self.reasons),last=self.last,
                    latest_partial=self.partial,consensus=self.consensus())
