"""Offline regression for the height-limited upper-assembly mask.
Run from repo root: python dev_tools/test_head_mask.py
No simulator or privileged data required.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "participant"))
from occupancy_nav import Grid
from geometry import rotation_wxyz

def main():
    # Corners spanning the public v4 blocking-point bounds, plus controls.
    returns = np.array([[x,y,z] for x in (-.1615,-.1092)
                        for y in (.1306,.1444) for z in (1.5388,1.5734)])
    controls = np.array([[.21,0,1.40],[.25,0,1.55],[.21,0,1.70]])
    # Measured base radius .214785 m; housing top .218 m.
    base_points=np.array([[.214785,0,.20],[0,.206,.218],[0,0,0.]])
    outside_base=np.array([[.25,0,.20],[.22,0,.25],[.29,0,.31]])
    assert Grid.base_mask(base_points).all()
    assert not Grid.base_mask(outside_base).any()
    assert Grid.column_mask(np.array([[-.13,-.10,.25]])).all()
    assert Grid.head_mask(returns).all()
    assert not Grid.head_mask(controls).any()
    bases = np.array([[2.,3.,0.,1.,0.,0.,0.],
                      [-2.,-3.,0.,.7071067811865476,0.,0.,.7071067811865476]])
    obs = dict(base_pose_world=bases,
               grasp_pose_base=np.array([[.3,0,.7],[.3,0,.7]]),
               fingertip_position_base=np.array([[[.3,.02,.7],[.3,-.02,.7]]]*2))
    grid = Grid([0.,0.])
    for base in bases:
        world = np.vstack((returns,base_points,controls,outside_base)) @ rotation_wxyz(base[3:]).T + base[:3]
        mask = grid.robot_mask(world,obs)
        n=len(returns)+len(base_points)
        assert mask[:n].all()
        assert not mask[n:].any()
    print("PASS: both robot frames, v4 envelope corners, outside-mask controls")

if __name__ == "__main__":
    main()
