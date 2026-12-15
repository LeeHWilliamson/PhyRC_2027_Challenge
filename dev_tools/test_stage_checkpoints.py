"""Exercise the real harness and policy loader with fake physics and controls."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import stage_runner as runner
from stage_checkpoints import read_handoff, restore, MILESTONES
from bench_result import summarize


class Stage:
    def __init__(self, params):
        self.phase="running"
        self.result={}
        self.hands=Mock()
        self.hands.report.return_value=dict(status="provisional",frame_count=5)

    def status(self, obs):
        return self.phase

    def __call__(self, obs):
        self.phase="success"
        return np.ones((2,9))*.1


class Stop(Stage):
    def __call__(self, obs):
        self.phase="failure"
        return np.zeros((2,9))


class FakeEnv:
    def __init__(self):
        self.M=SimpleNamespace(STATE_DIR="initial",save_state_slot=self.save)
        self.cloths=self.rigs=None

    def save(self, key, *args):
        np.savez(Path(self.M.STATE_DIR)/f"slot_{key}.npz",step=self.n)
        return True

    def reset(self, seed):
        self.n=0
        return self.obs(),{}

    def obs(self):
        return dict(base_twist_world=np.zeros((2,6)),simulation_time_s=self.n*.05)

    def step(self, action):
        self.n+=1
        return self.obs(),0,False,False,{}


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path=Path(d.name)
        self.args=SimpleNamespace(controller=runner.ROOT/"participant/policy.py",slot=None,
            seed=47,debug_views=False,contact_diagnostics=False,log_every=40,steps=160,
            save_milestones=True,save_failure=False,save_success=False,resume_milestone=False)
        self.module=runner.load_controller(self.args.controller)
        stages=[(name,Stage,1) for name in MILESTONES]+[("widen",Stop,1)]
        self.module.make_controller=lambda params: self.module.Sequence(stages)
        self.env=FakeEnv()
        output=contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__,None,None,None)

    def run_trial(self, name):
        return runner.trial(self.env,self.module,{},self.args,self.path/name,0)

    def test_save_before_next_action_and_resume_after_failure(self):
        report=self.run_trial("first")
        self.assertEqual(report["status"],"failure")
        self.assertEqual(self.env.M.STATE_DIR,"initial")
        self.assertEqual([r["stage"] for r in report["checkpoints"]],list(MILESTONES))
        for i,key in enumerate(MILESTONES,1):
            slot=self.path/"first"/"checkpoints"/key/f"slot_{key}.npz"
            with np.load(slot) as a:
                self.assertEqual(a["step"],21*i)
            state=read_handoff(slot)
            self.assertEqual(state["tick"],21*i)
        self.args.slot=self.path/"first/checkpoints/approach/slot_approach.npz"
        self.args.resume_milestone=True
        again=self.run_trial("resume")
        self.assertEqual(again["status"],"failure")
        self.assertEqual(again["diagnostics"]["events"][0]["stage"],"alignment")
        self.assertEqual(again["diagnostics"]["hands"]["frame_count"],5)
        self.assertEqual(again["checkpoints"][0]["tick"],84)
        self.args.slot.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            read_handoff(self.args.slot)

    def test_memory_types_and_repeated_restore(self):
        self.run_trial("first")
        state=read_handoff(self.path/"first/checkpoints/lift/slot_lift.npz")
        state["memory"]["groups"]=[[dict(head=[1,2,1],torso=[1,2,.9],f=[0,1],
            views={"3":[i*.1,0,0]},tick=i,stage="nav",hands=[]) for i in range(3)]]
        for _ in range(2):
            controller=self.module.make_controller({})
            restore(controller,state)
            self.assertEqual(controller.human_memory.consensus()["status"],"provisional")
            self.assertIn(3,controller.human_memory.groups[0][0]["views"])

    def test_benchmark_overlap_and_invalid_sample(self):
        for name,start,end in [("views",1,121),("lean",201,261),("pair_a",301,381),("pair_b",302,382)]:
            file=self.path/"pair_b.json" if name=="pair_b" else self.path/name/"trial_0000/report.json"
            file.parent.mkdir(parents=True,exist_ok=True)
            r=dict(status="timeout",steps=140,seed=47,loop_start_s=start,loop_end_s=end,
                   diagnostics=dict(inference_s=1))
            file.write_text(json.dumps(r))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            summarize(self.path,True)
        self.assertIn("1.48x",out.getvalue())
        r.update(loop_start_s=400,loop_end_s=480)
        file.write_text(json.dumps(r))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            summarize(self.path,True)
        self.assertIn("Inconclusive",out.getvalue())
        r.update(status="failure")
        file.write_text(json.dumps(r))
        with self.assertRaises(ValueError):
            summarize(self.path,True)
