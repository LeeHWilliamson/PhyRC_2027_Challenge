"""Synthetic FK/mask regression; no Isaac or private scene state."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from robot_mask_model import RobotMaskModel, JOINT_NAMES, ANCHORS, joint_motion
from geometry import rotation_wxyz

def translation(x=0.,y=0.,z=0.):
    a=np.eye(4); a[:3,3]=[x,y,z]; return a

def edge(parent,child,joint=None,kind="fixed",axis="X",offset=(0,0,0),reverse=False):
    return dict(parent=parent,child=child,joint=joint or "fixed",kind=kind,axis=axis,
                frame0=translation(*offset).tolist(),frame1_inverse=np.eye(4).tolist(),reverse=reverse)

def fixture():
    # Artificial geometry, NOT an estimate of the Stretch dimensions.
    return RobotMaskModel(dict(schema="stretch_mask_fk_v1",joint_names=list(JOINT_NAMES),root="base",
        tree=[edge("base","lift","lift_joint","prismatic","Z",(.1,0,.2)),
              edge("lift","arm","arm_l1_joint","prismatic","X"),
              edge("arm","yaw","wrist_yaw_joint","revolute","Z"),
              edge("yaw","pitch","wrist_pitch_joint","revolute","Y"),
              edge("pitch","roll","wrist_roll_joint","revolute","X"),
              edge("roll","camera",offset=(.1,.03,.02)),
              edge("roll","grasp",offset=(.2,0,0)),
              edge("roll","left","gripper_finger_left_joint","revolute","Z",(.2,.04,0)),
              edge("roll","right","gripper_finger_right_joint","revolute","Z",(.2,-.04,0))],
        anchors=dict(zip(ANCHORS,("grasp","left","right"))),
        boxes=[dict(link="camera",component="wrist_camera",lo=[-.025,-.02,-.015],hi=[.025,.02,.015]),
               dict(link="lift",component="lift_carriage",lo=[-.04,-.04,-.03],hi=[.04,.04,.03])]),padding=.01)

def main():
    model=fixture()
    q=np.zeros(13)
    t0=model.transforms(q)
    p0=t0["camera"][:3,3]
    assert model.mask(np.array([p0]),t0)[0]
    q[3]=.4; q[4]=.2
    t1=model.transforms(q)
    p1=t1["camera"][:3,3]
    assert np.allclose(p1-p0,[.2,0,.4])
    assert model.mask(np.array([p1]),t1)[0]
    assert not model.mask(np.array([p0]),t1)[0]
    q[8]=np.pi/2
    t2=model.transforms(q)
    assert np.allclose(t2["camera"][:3,3],t2["yaw"][:3,3]+[-.03,.1,.02])
    assert model.mask(np.array([t2["camera"][:3,3]]),t2)[0]
    assert not model.mask(np.array([p1]),t2)[0]
    # A rotated box must retain a local interior point and reject nearby free space.
    q[9]=.4; q[10]=-.6
    t3=model.transforms(q)
    cam=t3["camera"]
    pts=np.array([[.02,.01,0],[.10,0,0]])@cam[:3,:3].T+cam[:3,3]
    masks=dict(model.component_masks(pts,t3))
    assert masks["wrist_camera"].tolist()==[True,False]
    # A public end-effector pose inconsistent with FK is detectable.
    q=np.zeros(13); t=model.transforms(q)
    grasp=np.r_[t["grasp"][:3,3],1.,0.,0.,0.]
    tips=np.array([t["left"][:3,3],t["right"][:3,3]])
    obs=dict(joint_position=np.stack([q,q]),grasp_pose_base=np.stack([grasp,grasp]),
             fingertip_position_base=np.stack([tips,tips]))
    model.prepare(obs)
    obs["grasp_pose_base"][1,2]+=.10
    try: model.prepare(obs)
    except ValueError: pass
    else: raise AssertionError("Bad public pose was accepted")
    # Runtime disagreement in one finger is not a whole-model failure.
    obs["grasp_pose_base"][1,2]-=.10
    obs["fingertip_position_base"][0,0,2]+=.03
    corrected=model.prepare(obs,runtime=True)
    assert not model.runtime_hold
    assert model.last_validation[0]["finger_mismatch"]==[True,False]
    assert np.allclose(corrected[0]["left"][:3,3],obs["fingertip_position_base"][0,0])
    assert np.allclose(corrected[0]["camera"],t["camera"])
    # Larger deviations are logged but not blindly used to expand a mask.
    obs["fingertip_position_base"][0,0,2]+=.07
    corrected=model.prepare(obs,runtime=True)
    assert not model.runtime_hold
    assert np.allclose(corrected[0]["left"],t["left"])
    # A grasp mismatch requests a hold; a clean next frame clears it.
    obs["grasp_pose_base"][1,2]+=.10
    model.prepare(obs,runtime=True)
    assert model.runtime_hold and model.bad_grasp_frames==[0,1]
    model.prepare(obs,runtime=True)
    assert model.bad_grasp_frames==[0,2]
    obs["grasp_pose_base"][1,2]-=.10
    model.prepare(obs,runtime=True)
    assert not model.runtime_hold and model.bad_grasp_frames==[0,0]
    model.reset_monitor()
    assert model.warning_frames==[0,0] and model.runtime_frames==0
    # Base translation/yaw and long-distance cross-observation don't change membership.
    r=rotation_wxyz([np.sqrt(.5),0,0,np.sqrt(.5)])
    world=np.array([p0])@r.T+[10.,-3.,0.]
    assert model.mask((world-[10.,-3.,0.])@r,t0)[0]
    assert np.allclose(joint_motion("revolute","Z",np.pi/2)[:3,:3]@[1,0,0],[0,1,0])
    print("PASS: lift, extension, wrist yaw/pitch/roll, local box, pose check, translated/rotated base")

if __name__=="__main__": main()
