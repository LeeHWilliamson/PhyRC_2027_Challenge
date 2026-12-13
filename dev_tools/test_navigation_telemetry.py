"""Offline synthetic checks: python dev_tools/test_navigation_telemetry.py."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from navigation_telemetry import NavigationTelemetry, BASE_RADIUS, capsule_gap

def main():
    obs=dict(base_pose_world=np.array([[0.,0.,0.,1.,0.,0.,0.],[1.,0.,0.,1.,0.,0.,0.]]),
             base_twist_world=np.zeros((2,6)),
             grasp_pose_base=np.array([[.3,0,.7],[.3,0,.7]]),
             fingertip_position_base=np.array([[[.3,.02,.7],[.3,-.02,.7]]]*2))
    grid=SimpleNamespace(obstacle_points=np.array([[0.,.4,.1],[0.,.4,1.55]]))
    a=np.zeros((2,9)); a[0,0]=.1
    t=NavigationTelemetry()
    for k in range(41):
        t.sample(k,"navigate",0,[2.,0.],obs,a,grid,0)
    assert len(t.stalls)==1 and t.stalls[0]["kind"]=="commanded_but_little_motion"
    assert len(t.clearance)==1
    assert np.isclose(t.minimum["partner_base_disc_gap_m"]["value_m"],1-2*BASE_RADIUS)
    assert np.isclose(t.latest["robots"][0]["base_planar_gap_m"],.4-BASE_RADIUS)
    obs["base_pose_world"][0,0]=.1
    t.sample(41,"orient",0,None,obs,a,grid,41)
    assert np.isclose(t.distance[0],.1) and len(t.trajectory[0])==2
    assert len(t.clearance)==2
    grid.obstacle_points=np.empty((0,3))
    t.sample(42,"orient",0,None,obs,a,grid,42)
    assert t.latest["robots"][0]["base_planar_gap_m"] is None
    assert np.isclose(capsule_gap(np.array([[.5,.2,0.]]),np.zeros(3),np.array([1.,0.,0.]),.1),.1)
    print("PASS: stall, trajectory, clearance, empty depth and map refresh checks")

if __name__=="__main__": main()
