"""Use the actual stage factories and terminal checks with synthetic observations."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from policy import Sequence, STAGES, WIDEN_STAGES, make_controller
from stage_checkpoints import MILESTONES, SHARED, read_handoff, restore, save_handoff


class FloofSequence(unittest.TestCase):
    def setUp(self):
        out=contextlib.redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__,None,None,None)
        self.obs=dict(gripper_close_command=np.ones((2,1),bool),
                      joint_position=np.zeros((2,13)),controller_target=np.zeros((2,9)),
                      base_twist_world=np.zeros((2,6)),simulation_time_s=0.)
        self.names=[s[0] for s in STAGES]

    def at(self,name,helper=None):
        seq=Sequence()
        seq.params["hand_reference"]=dict(status="provisional")
        if helper is not None:
            seq.params["lift_robot"]=helper
        seq.index=self.names.index(name)
        seq.child=STAGES[seq.index][1](seq.params)
        return seq

    def test_legacy_resume_only_from_exact_pre_widen_suffix(self):
        self.assertEqual([s[0] for s in make_controller(dict(widen_only=True)).stages],
                         list(SHARED)+["widen"])
        for i,name in enumerate(SHARED):
            state=self.saved_state(self.at(name),name)
            state["remaining"]=[s[0] for s in WIDEN_STAGES[i+1:]]
            restored=Sequence()
            restore(restored,state)
            self.assertEqual(restored.index,i+1)
            state["remaining"].append("contact")
            with self.assertRaises(ValueError):
                restore(Sequence(),state)

    def saved_state(self,seq,name):
        with tempfile.TemporaryDirectory() as folder:
            def save(dest,key):
                np.savez(dest/f"slot_{key}.npz",time=0)
                return True
            save_handoff(seq,dict(stage=name,tick=55,prior_inference_s=1.),Path(folder),
                         save,dict(seed=1,source_commit=None,trial=0))
            return read_handoff(Path(folder)/"checkpoints"/name/f"slot_{name}.npz")

    def test_incomplete_motion_cannot_trigger_release_or_lift(self):
        seq=self.at("inchworm")
        seq.child.phase="complete"
        seq(self.obs)
        self.assertIn("without selective release",seq.events[-1]["reason"])
        seq=self.at("regrasp",0)
        seq.child.phase="complete"
        seq.child.helper=0
        seq(self.obs)
        self.assertIn("Missing lift",seq.events[-1]["reason"])
        seq=self.at("central_lift",1)
        seq.child.start=0.
        seq.child.phase="complete"
        seq(self.obs)
        self.assertIn("Insufficient measured lift",seq.events[-1]["reason"])

    def test_both_release_orders_and_continuous_handoffs(self):
        self.assertEqual(list(MILESTONES),self.names[:-1])
        for helper in (0,1):
            obs=self.obs
            obs["joint_position"][:]=0.
            obs["gripper_close_command"][:]=True
            seq=self.at("insertion")
            # Substitute completed motions, retaining controller status checks,
            # same-tick transitions, checkpoint metadata and real lift commands.
            seq.child.phase="success"
            seq.child.guard=Mock(return_value=True)
            original=seq.stages
            def prepared(name,phase):
                def factory(params):
                    c=original[self.names.index(name)][1](params)
                    c.phase=phase
                    c.helper=helper
                    if name=="inchworm":
                        c.result["release_trigger"]=dict(robot=helper)
                    elif name=="regrasp":
                        c.lift_start=np.zeros(3)
                        c.measure=Mock(return_value=(np.ones((2,3))*.18,None,None))
                    return c
                return factory
            seq.stages=tuple((n,prepared(n,"running") if n in ("inchworm","front","regrasp") else f,cap)
                             for n,f,cap in original)
            # Stub moving steps only, leaving real terminal branches active.
            from unittest.mock import patch
            with contextlib.ExitStack() as stack:
                for n in ("inchworm","front","regrasp"):
                    stack.enter_context(patch.object(original[self.names.index(n)][1],
                                                     "__call__",return_value=np.zeros((2,9))))
                seq(obs)
                self.assertEqual(seq.phase,"inchworm_running",seq.events)
                obs["gripper_close_command"][helper]=False
                seq.child.phase="complete"
                seq(obs)
                self.assertEqual(seq.phase,"front_running",seq.events)
                seq.child.phase="locate"
                for _ in range(21):
                    seq(obs)
                self.assertEqual(seq.phase,"regrasp_running",seq.events)
                obs["gripper_close_command"][:]=True
                seq.child.phase="complete"
                a=seq(obs)
            self.assertEqual(seq.phase,"central_lift_lift",seq.events)
            self.assertGreater(a[helper,3],0)
            np.testing.assert_array_equal(a[1-helper],0)
            obs["joint_position"][helper,3]=.30
            seq(obs)
            obs["simulation_time_s"]+=1.1
            seq(obs)
            a=seq(obs)
            self.assertEqual(seq.phase,"overarm_release_partner",seq.events)
            np.testing.assert_array_equal(a[helper],0)
            self.assertEqual(a[1-helper,8],-1)
            for stage in ("insertion","inchworm","front","regrasp","central_lift"):
                state=self.saved_state(seq,stage)
                restored=Sequence()
                restore(restored,state)
                self.assertEqual(restored.index,self.names.index(stage)+1)
                if stage!="insertion":
                    self.assertEqual(restored.params["lift_robot"],helper)
                    state.pop("lift_robot")
                    with self.assertRaises(ValueError):
                        restore(Sequence(),state)
            seq.child.phase="complete"
            seq.child.helper=1-helper
            seq.child.result["closure_error_m"]=.02
            seq(obs)
            self.assertEqual(seq.outcome,"unverified",seq.events)
            seq.reset()
            self.assertNotIn("lift_robot",seq.params)
