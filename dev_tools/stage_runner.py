#!/usr/bin/env python3
"""Local stage experiments only. Never submit this harness or checkpoint slots.

One Isaac process per invocation, one input slot per process. Repeat resets
reuse that process. Controllers receive only public observations and user
parameters; private slot data and simulator info never enter the controller.
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/PhyRC_Sim"))
sys.path.insert(0, str(ROOT / "participant"))
NEUTRAL = np.zeros((2, 9), dtype=np.float32)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def snapshot(folder, label, obs):
    np.savez_compressed(folder / (label + ".npz"), **obs)
    if "rgb" in obs:
        for i, rgb in enumerate(obs["rgb"]):
            h, w = rgb.shape[:2]
            with (folder / f"{label}_cam{i}.ppm").open("wb") as f:
                f.write(f"P6\n{w} {h}\n255\n".encode())
                f.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())


def save_policy_views(folder, event, obs):
    """Use the existing five RGB frames, with no new render products."""
    from debug_views import png
    dest = folder / "policy_views"
    dest.mkdir(exist_ok=True)
    label = f"{event['tick']:06d}_{event['stage']}_{event['event']}"
    for i, rgb in enumerate(obs["rgb"]):
        png(dest / f"{label}_cam{i}.png", rgb)


def state_summary(obs):
    return {k: np.asarray(v).tolist() for k,v in obs.items()
            if k not in ("rgb", "depth", "depth_valid")}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_revision():
    try:
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT),
             "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def configurations(params, grid):
    if not isinstance(params, dict) or not isinstance(grid, dict):
        raise ValueError("params and grid must be JSON objects")
    for k, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"Grid {k} must be a nonempty list")
    for values in itertools.product(*grid.values()):
        yield {**params, **dict(zip(grid.keys(), values))}


def load_controller(path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("local_stage_controller", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_slot(env, folder, name="stage"):
    # Only the official simulator serializer touches private state. It is
    # solely for a subsequent local reset, never read by a controller.
    previous = env.M.STATE_DIR
    try:
        env.M.STATE_DIR = str(folder)
        return bool(env.M.save_state_slot(name, env.cloths, env.rigs))
    finally:
        env.M.STATE_DIR = previous


def trial(env, module, params, args, folder, index):
    folder.mkdir(exist_ok=False)
    started = time.perf_counter()
    report = {"trial": index, "params": params, "status": "running",
              "controller_sha256": sha(args.controller),
              "slot_sha256": sha(args.slot) if args.slot is not None else None,
              "seed": getattr(args, "seed", 0), "source_commit": repo_revision(),
              "slot": str(args.slot) if args.slot is not None else None, "controller": str(args.controller)}
    write_json(folder / "report.json", report)
    obs = None
    views = None
    cloth_load = None
    coverage = None
    coverage_last_phase = None
    coverage_count = 0
    coverage_errors = []
    try:
        obs, reset_info = env.reset(seed=getattr(args, "seed", 0))
        report["reset_settling"] = reset_info.get("reset_settling")
        snapshot(folder, "initial", obs)
        controller = module.make_controller(dict(params))
        if hasattr(controller, "reset"):
            controller.reset()
        milestones = getattr(args, "save_milestones", False)
        resume = getattr(args, "resume_milestone", False)
        if milestones or resume:
            from policy import Sequence
            from stage_checkpoints import MILESTONES, read_handoff, restore, save_handoff
            if not isinstance(controller, (Sequence, getattr(module, "Sequence", Sequence))):
                raise ValueError("Milestones require an integrated Sequence controller")
            report["checkpoints"] = []
            if resume:
                state = read_handoff(args.slot)
                restore(controller, state)
                report.update(resumed_after=state["stage"], seed=state["seed"],
                              original_commit=state["source_commit"])
        debug_folder = folder / "debug_views"
        if args.debug_views:
            from debug_views import DebugViews
            debug_folder.mkdir()
            views = DebugViews(env, args.debug_size)
        def capture_debug(label):
            if args.debug_views and hasattr(controller, "save_debug_map"):
                controller.save_debug_map(obs, debug_folder / f"{label}_occupancy.ppm")
            if views is None:
                return
            selected = args.debug_robot
            if selected is None:
                selected = getattr(controller, "robot", None)
            if selected in (0, 1):
                views.capture(debug_folder, label, obs, int(selected))
            else:
                for robot in (0, 1):
                    views.capture(debug_folder, label, obs, robot)
        last_phase = None
        diagnostic_folder = folder / "contact_diagnostics"
        if args.contact_diagnostics:
            diagnostic_folder.mkdir()
            from overlay_contact_geometry import capture_contact
        observation_folder = folder / "observations"
        snapshot_every = getattr(args, "snapshot_every", 0)
        if snapshot_every: observation_folder.mkdir()
        if args.cloth_load_diagnostics:
            from cloth_load_diagnostics import ClothLoadDiagnostics
            cloth_load = ClothLoadDiagnostics(env, folder)
        initial_t = float(obs["simulation_time_s"])
        trace = (folder / "trace.jsonl").open("w", buffering=1)
        steps = 0
        try:
            while True:
                if snapshot_every and steps % snapshot_every == 0:
                    np.savez_compressed(observation_folder / f"{steps:06d}.npz", **obs)
                if steps == 20 and getattr(args, "measure_loop", False):
                    report["loop_start_s"] = time.time()
                status = controller.status(obs)
                if status not in ("running", "success", "failure", "unverified"):
                    raise ValueError(f"Unknown controller status {status!r}")
                phase = str(getattr(controller, "phase", getattr(controller, "state", status)))
                if views is not None and (steps == 0 or phase != last_phase):
                    safe_phase = "".join(c if c.isalnum() or c in "_-" else "_" for c in phase)[:60]
                    capture_debug(f"{steps:04d}_{safe_phase}")
                if getattr(args,"probe_checkpoints",False) and phase.startswith("sample_") and phase!=last_phase:
                    # Development-only: save the settled observation before its
                    # next action. Neither slot nor external views enter policy.
                    label = f"{steps:06d}_{phase}"
                    dest = folder / "probe_samples" / label
                    dest.mkdir(parents=True, exist_ok=False)
                    snapshot(dest, "observation", obs)
                    saved = save_slot(env, dest, "probe")
                    report.setdefault("probe_checkpoints", []).append(dict(
                        step=steps, phase=phase, folder=str(dest), saved=saved))
                    write_json(dest / "state.json", dict(
                        step=steps, phase=phase, hand_reference=params.get("hand_reference"),
                        slot_sha256=sha(dest/"slot_probe.npz") if saved else None))
                    write_json(folder / "report.json", report)
                last_phase = phase
                if getattr(args,"hand_coverage",False) and (steps%10==0 or phase!=coverage_last_phase or status!="running"):
                    coverage_last_phase=phase
                    # Diagnostic observer only. Never pass its outputs to a controller.
                    try:
                        cp=getattr(controller,"params",{})
                        ref=cp.get("hand_reference") or params.get("hand_reference")
                        if ref and ref.get("status")=="provisional":
                            if coverage is None:
                                from hand_coverage import HandCoverage
                                coverage=HandCoverage({**params,**cp})
                            sample=coverage.sample(obs,ref)
                            sample.update(step=steps,phase=phase,sim_time_s=float(obs["simulation_time_s"]),
                                          closed=np.asarray(obs["gripper_close_command"],bool).reshape(2).tolist())
                            with (folder/"hand_coverage.jsonl").open("a") as stream:
                                stream.write(json.dumps(sample,allow_nan=False)+"\n")
                            coverage_count+=1
                    except Exception as exc:
                        if len(coverage_errors)<10:
                            coverage_errors.append(dict(step=steps,error=repr(exc)))
                if steps % args.log_every == 0 or status != "running":
                    row = {"step": steps, "status": status,
                           "elapsed_sim_s": float(obs["simulation_time_s"]) - initial_t,
                           "state": state_summary(obs)}
                    if hasattr(controller, "diagnostics"):
                        row["diagnostics"] = controller.diagnostics(obs)
                    trace.write(json.dumps(row, allow_nan=False) + "\n")
                if status != "running":
                    report["status"] = status
                    break
                if steps >= args.steps:
                    report["status"] = "timeout"
                    break
                if milestones:
                    before = len(controller.events)
                action = np.asarray(controller(obs), dtype=np.float32)
                if milestones:
                    for event in controller.events[before:]:
                        if event["event"] == "alignment_warning":
                            report.setdefault("alignment_warnings", []).append(event)
                            write_json(folder / "report.json", report)
                        if ("rgb" in obs and event["event"] in ("start","alignment_warning","failure","motion_complete")):
                            try:
                                save_policy_views(folder, event, obs)
                            except OSError as exc:
                                report.setdefault("image_errors", []).append(str(exc))
                        if event["event"] in ("settled","motion_complete") and event["stage"] in MILESTONES:
                            info = save_handoff(controller, event, folder,
                                lambda dest, key: save_slot(env, dest, key), report)
                            report["checkpoints"].append(info)
                            write_json(folder / "report.json", report)
                # Capture the very observation used to decide a transition,
                # before env.step advances the physics or debug cameras.
                if args.contact_diagnostics:
                    after = str(getattr(controller, "phase", phase))
                    label = None
                    if phase != after and after in ("descend", "insert", "close_hold"):
                        label = f"{steps:04d}_{phase}_to_{after}"
                    elif phase == "insert" and bool(getattr(controller, "close_sent", False)) and not bool(np.asarray(obs["gripper_close_command"])[controller.robot].item()):
                        label = f"{steps:04d}_closure_command"
                    elif phase == "insert" and steps % 5 == 0:
                        label = f"{steps:04d}_insertion"
                    if label is not None:
                        try:
                            capture_contact(diagnostic_folder, label, obs, controller, steps, phase, after, action)
                        except Exception:
                            (diagnostic_folder / f"{label}_error.txt").write_text(traceback.format_exc())
                if action.shape != (2,9) or not np.isfinite(action).all() or np.any(np.abs(action)>1):
                    raise ValueError("Invalid action: expected finite (2,9) within [-1,1]")
                if cloth_load is not None:
                    cloth_load.step = steps
                    cloth_load.phase = str(getattr(controller, "phase", phase))
                    cloth_load.action = action.tolist()
                obs, _, terminated, truncated, _ = env.step(action)
                steps += 1
                if terminated or truncated:
                    report["status"] = "environment_ended"
                    break
            if "loop_start_s" in report:
                report["loop_end_s"] = time.time()
            report["steps"] = steps
            report["elapsed_sim_s"] = float(obs["simulation_time_s"]) - initial_t
        finally:
            trace.close()
            if cloth_load is not None:
                report["cloth_load_private"] = cloth_load.close()
                cloth_load = None
        snapshot(folder, "final", obs)
        if args.save_failure and report["status"] == "unverified":
            report["unverified_checkpoint_saved"] = save_slot(env, folder, "unverified")
        if args.save_failure and report["status"] not in ("success", "unverified"):
            report["failure_checkpoint_saved"] = save_slot(env, folder, "failure")
        capture_debug("final")
        if report["status"] == "success" and args.save_success:
            for _ in range(args.settle_steps):
                obs, _, terminated, truncated, _ = env.step(NEUTRAL)
                if terminated or truncated:
                    raise RuntimeError("Environment ended during checkpoint settling")
            snapshot(folder, "settled", obs)
            capture_debug("settled")
            settled_status = controller.status(obs)
            speeds = np.linalg.norm(obs["base_twist_world"][:,:3], axis=1)
            report["settled_status"] = settled_status
            report["base_speed_m_s"] = speeds.tolist()
            report["checkpoint_saved"] = False
            if settled_status == "success" and float(speeds.max()) <= 0.05:
                report["checkpoint_saved"] = save_slot(env, folder)
        if hasattr(controller, "diagnostics"):
            report["diagnostics"] = controller.diagnostics(obs)
    except Exception as exc:
        report["status"] = "error"
        report["error"] = repr(exc)
        (folder / "error.txt").write_text(traceback.format_exc())
    finally:
        if cloth_load is not None:
            report["cloth_load_private"] = cloth_load.close()
        if views is not None:
            views.close()
        if getattr(args,"hand_coverage",False):
            report["hand_coverage"]=dict(samples=coverage_count,file="hand_coverage.jsonl" if coverage_count else None,
                                        errors=coverage_errors)
        report["wall_s"] = time.perf_counter() - started
        write_json(folder / "report.json", report)
        print("[experiment]", json.dumps(report, allow_nan=False), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--slot", type=Path)
    source.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--controller", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--params", default="{}")
    p.add_argument("--grid", default="{}")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--snapshot-every", type=int, default=0,
                   help="Save public observation NPZ every N steps; 0 disables")
    p.add_argument("--probe-checkpoints", action="store_true", help="Save development slots and public observations on sample_ phase entry")
    p.add_argument("--save-success", action="store_true")
    p.add_argument("--save-failure", action="store_true", help="Save terminal non-success state for local inspection, without settling")
    p.add_argument("--settle-steps", type=int, default=20)
    p.add_argument("--reset-settle-ticks", type=int, default=90,
                   help="Development reset settling at 60 Hz; minimum 60, default 90")
    p.add_argument("--cloth-load-diagnostics", action="store_true", help="Private human-only native control-tick strain/compliance trace; never policy input")
    p.add_argument("--contact-diagnostics", action="store_true", help="Save synchronized public RGB-D and geometric overlays at grasp transitions")
    p.add_argument("--hand-coverage", action="store_true", help="Passive public RGB-D hand/forearm circumferential diagnostics")
    p.add_argument("--debug-views", action="store_true", help="Human-only external camera PNGs at phase transitions and endpoints")
    p.add_argument("--debug-robot", type=int, choices=(0,1), default=None, help="Override automatic camera tracking robot selection")
    p.add_argument("--debug-size", type=int, choices=(256,512,768), default=512)
    p.add_argument("--save-milestones", action="store_true", help="Save settled sequence stages with public policy memory")
    p.add_argument("--resume-milestone", action="store_true", help="Continue integrated sequence from --slot and matching state.json")
    p.add_argument("--measure-loop", action="store_true", help="Record benchmark interval after 20 warmup actions")
    args = p.parse_args()
    if args.resume_milestone:
        if args.slot is None:
            p.error("--resume-milestone requires --slot")
        from stage_checkpoints import read_handoff
        read_handoff(args.slot)
    if min(args.steps, args.repeats, args.log_every) < 1 or args.settle_steps < 0 or args.snapshot_every < 0:
        p.error("Positive steps, repeats and log-every required; settle-steps >= 0")
    if args.reset_settle_ticks < 60:
        p.error("--reset-settle-ticks must be at least 60")
    if args.slot is not None:
        args.slot = args.slot.resolve()
    if args.seeds is not None and (min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)):
        p.error("Use distinct nonnegative seeds")
    args.controller = args.controller.resolve()
    if (args.slot is not None and not args.slot.is_file()) or not args.controller.is_file():
        p.error("Slot or controller does not exist")
    configs = list(configurations(json.loads(args.params), json.loads(args.grid)))
    args.output.mkdir(parents=True, exist_ok=False)
    from Policy.environment import DressingEnv
    env = DressingEnv(initial_slot=args.slot,
                      settle_ticks=args.reset_settle_ticks,
                      max_episode_steps=args.steps + args.settle_steps + 10)
    reports = []
    try:
        module = load_controller(args.controller)
        for seed, params in itertools.product(args.seeds or [0], configs):
            args.seed = seed
            for _ in range(args.repeats):
                i = len(reports)
                report = trial(env, module, params, args, args.output / f"trial_{i:04d}", i)
                reports.append(report)
                counts = {s: sum(r["status"] == s for r in reports)
                          for s in ("success","failure","unverified","timeout","environment_ended","error")}
                write_json(args.output / "summary.json", {"counts": counts, "trials": reports})
                # An error may leave Isaac in an invalid state; do not continue blindly.
                if report["status"] == "error":
                    raise RuntimeError("Trial error; inspect error.txt")
    finally:
        env.close()


if __name__ == "__main__":
    main()
