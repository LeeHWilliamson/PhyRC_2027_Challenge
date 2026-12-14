"""Geometry primitives using only public calibration and robot state."""
import numpy as np

def optical_point(u, v, z, width=256, height=256, hfov_deg=70):
    """Back-project optical-axis depth; square pixels, centered principal point."""
    f = width / (2*np.tan(np.deg2rad(hfov_deg)/2))
    return np.array([(u-(width-1)/2)*z/f, (v-(height-1)/2)*z/f, z], dtype=float)

def rotation_wxyz(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    w,x,y,z = q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def base_to_world(point, pose):
    return rotation_wxyz(pose[3:]) @ point + pose[:3]

def world_to_base(point, pose):
    return rotation_wxyz(pose[3:]).T @ (point-pose[:3])

def yaw_from_pose(pose):
    r = rotation_wxyz(pose[3:])
    return float(np.arctan2(r[1,0],r[0,0]))

def wrap_angle(a):
    return (a+np.pi)%(2*np.pi)-np.pi


def inside_box(points, lo, hi):
    """Inclusive AABB membership without allocating two (N,3) temporaries."""
    x, y, z = points.T
    return ((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
            & (z >= lo[2]) & (z <= hi[2]))


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])
