import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"participant"))
from policy import Sequence, STAGES, calibration, load_policy
from robot_mask_model import ANCHORS, RobotMaskModel


class Stage:
    def __init__(self, params):
        self.params = params
        self.phase = "running"
        self.result = {}
        self.hands = Mock()
        self.hands.report.return_value = dict(status="provisional", frame_count=4)

    def status(self, obs):
        return self.phase

    def __call__(self, obs):
        self.phase = "success"
        return np.full((2,9), .25)


class TestSequence(unittest.TestCase):
    def setUp(self):
        self.out = contextlib.redirect_stdout(io.StringIO())
        self.out.__enter__()
        self.addCleanup(self.out.__exit__,None,None,None)
        self.obs = dict(base_twist_world=np.zeros((2,6)))
        self.p = Sequence([("approach", Stage, 1), ("alignment", Stage, 1)])

    def settle(self):
        for _ in range(20):
            np.testing.assert_array_equal(self.p(self.obs),0)

    def test_navigation_remembers_confirmed_obstacles_by_default(self):
        seq = Sequence()
        name, factory, _ = seq.stages[0]
        self.assertEqual(name, "nav")
        nav = factory(seq.params)
        self.assertTrue(nav.persistence_enabled)
        nav.reset()
        self.assertTrue(nav.persistence_enabled)
        comparison = factory(dict(seq.params, navigation_persistence_enabled=False))
        self.assertFalse(comparison.persistence_enabled)

    def test_same_observation_transition_and_reset(self):
        np.testing.assert_array_equal(self.p(self.obs),.25)
        self.settle()
        self.assertEqual(self.p.index,0)
        np.testing.assert_array_equal(self.p(self.obs),.25)
        self.assertEqual(self.p.child.params["hand_reference"]["frame_count"],4)
        self.settle()
        self.p(self.obs)
        self.assertEqual(self.p.status(self.obs),"success")
        self.p.reset()
        self.assertIsNone(self.p.child)
        self.assertNotIn("hand_reference",self.p.params)
        self.assertEqual(self.p.events,[])

    def test_handoff_rejections(self):
        for mode in ("uncertain","speed","lost"):
            self.p.reset()
            self.p(self.obs)
            self.settle()
            obs = dict(self.obs)
            if mode == "uncertain":
                self.p.child.hands.report.return_value["status"] = mode
            elif mode == "speed":
                obs["base_twist_world"] = np.ones((2,6))
            else:
                self.p.child.phase = "running"
            self.p(obs)
            self.assertEqual(self.p.outcome,"failure")
            self.assertEqual(self.p.index,0)
            np.testing.assert_array_equal(self.p(self.obs),0)

    def test_invalid_output_and_exception_latch(self):
        for value in (np.ones(18), np.full((2,9),np.nan), np.full((2,9),1.1), ValueError("bad sensor")):
            bad = Mock(phase="running")
            bad.status.return_value = "running"
            bad.side_effect = [value]
            self.p.child = bad
            for _ in range(3):
                a = self.p(self.obs)
                self.assertEqual(a.dtype,np.float32)
                np.testing.assert_array_equal(a,0)
            self.assertEqual(self.p.outcome,"failure")
            self.assertEqual(bad.call_count,1)
            self.p.reset()

    def test_timeout_and_mid_action_abort(self):
        for phase in ("running","failure"):
            c = Mock(phase=phase, result={"reason":"blocked"},return_value=np.ones((2,9)))
            c.status.return_value = "running"
            self.p.reset()
            self.p.child = c
            np.testing.assert_array_equal(self.p(self.obs),1 if phase=="running" else 0)
            np.testing.assert_array_equal(self.p(self.obs),0)
            self.assertEqual(self.p.outcome,"failure")
            self.assertEqual(c.call_count,1)

    def test_real_factories_and_order(self):
        self.assertEqual([s[0] for s in STAGES],
            "nav pregrasp first_grasp second_grasp lift turn approach alignment roll insertion inchworm front regrasp central_lift overarm".split())
        for _,factory,_ in STAGES:
            self.assertEqual(factory(dict(calibration(), hand_reference={})).phase,"init")

    def test_real_navigation_from_synthetic_public_obs(self):
        model = RobotMaskModel.load(calibration()["robot_mask_model_path"])
        q = np.zeros((2,13))
        fk = model.transforms(q[0])
        from scipy.spatial.transform import Rotation
        g,l,r = [fk[model.anchors[k]] for k in ANCHORS]
        quat = np.roll(Rotation.from_matrix(g[:3,:3]).as_quat(),1)
        obs = dict(self.obs, joint_position=q, controller_target=np.zeros((2,9)),
                   gripper_close_command=np.zeros((2,1),bool),
                   base_pose_world=np.array([[0,0,0,1,0,0,0],[2,0,0,1,0,0,0]],float),
                   fingertip_position_base=np.tile([l[:3,3],r[:3,3]],(2,1,1)),
                   grasp_pose_base=np.tile(np.r_[g[:3,3],quat],(2,1)),
                   rgb=np.zeros((5,256,256,3),np.uint8),depth=np.zeros((5,256,256,1)),
                   depth_valid=np.zeros((5,256,256,1),bool))
        p = load_policy(None,None,None)
        a = p(obs)
        self.assertEqual(p.phase,"nav_raise_travel",p.events)
        self.assertTrue(np.all(a[:,3]>0))
        self.assertTrue(np.all(a[:,:3]==0))
        p.reset()
        obs["gripper_close_command"][:] = True
        np.testing.assert_array_equal(p(obs),0)
        self.assertIn("open",p.events[-1]["reason"])

    def test_invalid_pose_and_geometry_hold_stop_motion(self):
        import json
        np.testing.assert_array_equal(self.p(dict(base_pose_world=np.zeros((2,7)))),0)
        self.assertEqual(self.p.outcome,"failure")
        self.p.reset()
        self.p.child = Stage({})
        self.p.child.mask = Mock(runtime_hold=True)
        self.p.child.result = dict(values=np.array([1,np.inf]),ok=np.bool_(False))
        np.testing.assert_array_equal(self.p(self.obs),0)
        self.assertIn("FK",self.p.events[-1]["reason"])
        json.dumps(self.p.diagnostics(self.obs),allow_nan=False)
