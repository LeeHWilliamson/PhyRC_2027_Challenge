"""G8a: pose-specific hand proposals from public head RGB-D.

Cached coarse head/forward is obtained from earlier public observations in
the SAME episode. No hidden anatomy. Distal surface proxies are not joints.
"""
import numpy as np
from human_localization import localize, clusters

def propose_hands(result,head,forward):
    p=result["points"]; s=result["sources"]; c=result["colors"].astype(float)
    h=np.asarray(head,float); f=np.asarray(forward,float); f=f/np.linalg.norm(f)
    side=np.array([-f[1],f[0]])
    d=p[:,:2]-h[:2]; longitudinal=d@f; lateral=d@side
    r,g,b=c.T
    # Pale exposed skin can have much weaker chroma than the face seeds.
    warm=(r>85)&(r>g+4)&(g>=b)&(r-b>7)
    # Generous search region, not a prescribed hand position.
    region=(longitudinal>.20)&(longitudinal<.90)&(abs(lateral)<.55)&(p[:,2]>h[2]-.35)&(p[:,2]<h[2]+.25)
    proposals=[]
    for sign in (-1,1):
        ids=np.flatnonzero(region&warm&(sign*lateral>.045))
        for group in clusters(p[ids],.035):
            ix=ids[group]
            if len(ix)<5: continue
            q=p[ix]; center=np.median(q,axis=0)
            if np.ptp(q,axis=0).max()>.16: continue
            # Nearby raised arm geometry behind the candidate, not just skin.
            a=p-center; along=a[:,:2]@f; across=a[:,:2]@side
            support=region&(along<-.035)&(along>-.23)&(abs(across)<.085)&(abs(a[:,2])<.14)
            proposals.append(dict(side=sign,center_world_m=center.tolist(),
                points=len(ix),arm_support=int(support.sum()),
                forward_m=float((center[:2]-h[:2])@f),
                lateral_m=float((center[:2]-h[:2])@side),
                cameras=sorted(set(s[ix,0].tolist())),indices=ix))
    return proposals

def fuse_proposals(frames):
    """Cluster repeated observations by side and world position; abstain on ambiguity."""
    hands=[]
    for sign in (-1,1):
        rows=[(frame,p) for frame,ps in frames for p in ps if p["side"]==sign and p["arm_support"]>=8]
        if not rows: continue
        xyz=np.asarray([p["center_world_m"] for _,p in rows])
        groups=clusters(xyz,.04)
        candidates=[]
        for group in groups:
            selected=[rows[i] for i in group]
            by_frame={}
            for frame,p in selected:
                if frame not in by_frame or p["points"]>by_frame[frame]["points"]: by_frame[frame]=p
            q=np.asarray([p["center_world_m"] for p in by_frame.values()])
            center=np.median(q,axis=0)
            spread=float(np.max(np.linalg.norm(q-center,axis=1)))
            candidates.append(dict(side=sign,center_world_m=center.tolist(),frames=len(by_frame),
                spread_m=spread,total_pixels=sum(p["points"] for p in by_frame.values()),
                cameras=sorted({k for p in by_frame.values() for k in p["cameras"]}),
                frame_ids=list(by_frame)))
        candidates.sort(key=lambda x:(-x["frames"],-x["total_pixels"]))
        best=candidates[0]
        best["status"]="provisional" if best["frames"]>=3 and best["spread_m"]<=.055 and (
            len(candidates)==1 or candidates[1]["frames"]<.5*best["frames"]) else "uncertain"
        best["alternatives"]=candidates[1:]
        hands.append(best)
    report=dict(status="uncertain",hands=hands)
    if len(hands)==2 and all(h["status"]=="provisional" for h in hands):
        a,b=np.asarray([h["center_world_m"] for h in hands])
        span=float(np.linalg.norm((b-a)[:2]))
        report.update(hand_span_xy_m=span,hand_height_difference_m=float(b[2]-a[2]),
            hand_midpoint_world_m=((a+b)/2).tolist())
        if .12<span<.65 and abs(b[2]-a[2])<.15:
            report["status"]="provisional"
    return report


class OnlineHands:
    """Reuse G7's sparse localization passes. Retain proposals, never RGB-D."""

    def __init__(self):
        self.head = self.forward = None
        self.frames = {}

    def observe(self, tick, result):
        if tick in self.frames or result["geometry_hold"]:
            return
        if self.head is None:
            if len(result["candidates"]) != 1:
                return
            o = result["candidates"][0]["orientation"]
            if o["status"] != "provisional":
                return
            h = np.asarray(o["head_proxy_world_m"], float)
            f = np.asarray(o["forward_xy"], float)
            if (h.shape != (3,) or f.shape != (2,) or
                    not np.isfinite(np.r_[h, f]).all() or np.linalg.norm(f) < 1e-6):
                return
            self.head, self.forward = h.copy(), f / np.linalg.norm(f)
        # Face occlusion is common near the person. Use the initial world
        # reference throughout. G7 independently rejects conflicting poses.
        proposals = propose_hands(result, self.head, self.forward)
        self.frames[tick] = [{k: v for k, v in p.items() if k != "indices"}
                             for p in proposals]

    def report(self):
        result = fuse_proposals(self.frames.items())
        result["frame_count"] = len(self.frames)
        if self.head is not None:
            result.update(head_proxy_world_m=self.head.tolist(),
                          forward_xy=self.forward.tolist())
        return result
