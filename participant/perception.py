"""Color/depth garment detection using only public RGB-D observations."""
import numpy as np

CAMERAS = ("overview", "robot_0_wrist", "robot_1_wrist", "robot_0_head", "robot_1_head")

def blue_mask(rgb):
    r,g,b = np.moveaxis(np.asarray(rgb,dtype=np.float32),-1,0)
    return (b > 70) & (b > 1.3*r) & (b > 1.3*g)

def gold_mask(rgb):
    r,g,b = np.moveaxis(np.asarray(rgb,dtype=np.float32),-1,0)
    return (r > 130) & (g > 100) & (b < 0.7*np.minimum(r,g))

def detect_garments(obs, min_pixels=20):
    """Return detections in pixel coordinates and optical-axis depth (metres).
    No camera/world transform is assumed. Gold is diagnostic, not required.
    """
    detections = []
    for i,name in enumerate(CAMERAS):
        rgb = obs["rgb"][i]
        depth = np.asarray(obs["depth"][i])[...,0]
        valid = np.asarray(obs["depth_valid"][i])[...,0].astype(bool)
        mask = blue_mask(rgb)
        usable = mask & valid & np.isfinite(depth) & (depth > 0)
        ys,xs = np.nonzero(usable)
        if len(xs) < min_pixels:
            continue
        detections.append(dict(camera=i, camera_name=name,
            robot=None if i==0 else (i-1)%2,
            pixel_count=int(mask.sum()), valid_count=len(xs),
            center_uv=(float(np.median(xs)),float(np.median(ys))),
            bbox_xyxy=(int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())),
            median_depth_m=float(np.median(depth[usable])),
            gold_pixels=int(gold_mask(rgb).sum())))
    return detections

def best_head_detection(obs, min_pixels=20):
    candidates = [d for d in detect_garments(obs,min_pixels) if d["camera"] in (3,4)]
    return max(candidates,key=lambda d:d["valid_count"],default=None)
