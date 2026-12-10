#!/usr/bin/env python3
"""LOCAL DEVELOPMENT ONLY: save/restore navigation stages using official slots.

Never include this runner or its slots in a submission. Scene internals are
handled exclusively by the simulator's own save/load routines for local resets.
The controller receives only public observations, never slot contents or seeds.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/PhyRC_Sim"))
sys.path.insert(0, str(ROOT / "participant"))
from navigation_policy import ApproachPolicy
from perception import detect_garments

NEUTRAL = np.zeros((2, 9), dtype=np.float32)


def save_public(folder, label, obs):
    np.savez_compressed(folder / (label + ".npz"), **obs)
    for i, rgb in enumerate(obs["rgb"]):
        h, w = rgb.shape[:2]
        with (folder / f"{label}_cam{i}.ppm").open("wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode())
            f.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())


def write_json(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def create_slots(args):
    from Policy.environment import DressingEnv
    env = DressingEnv(max_episode_steps=args.steps + 40)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for seed in args.seeds:
            folder = args.output / f"seed_{seed}"
            folder.mkdir(exist_ok=False)
            policy = ApproachPolicy()
            obs, _ = env.reset(seed=seed)
            policy.reset()
            count = 0
            for count in range(1, args.steps + 1):
                action = policy(obs)
                if policy.state == "arrived":
                    break
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
            report = {"seed": seed, "state": policy.state,
                      "selected_robot": policy.robot,
                      "approach_steps": count, "saved": False}
            if policy.state == "arrived":
                # Stop before saving; a moving base is not faithfully restored.
                for _ in range(20):
                    obs, _, terminated, truncated, _ = env.step(NEUTRAL)
                    if terminated or truncated:
                        raise RuntimeError("Unexpected end while settling")
                save_public(folder, "before_restore", obs)
                report["detections"] = detect_garments(obs)
                report["base_speed_m_s"] = np.linalg.norm(
                    obs["base_twist_world"][:, :3], axis=1).tolist()
                if max(report["base_speed_m_s"]) > 0.05:
                    report["reason"] = "base not settled"
                else:
                    previous = env.M.STATE_DIR
                    try:
                        env.M.STATE_DIR = str(folder)
                        report["saved"] = bool(env.M.save_state_slot(
                            "navigation", env.cloths, env.rigs))
                    finally:
                        env.M.STATE_DIR = previous
            else:
                report["reason"] = "navigation did not reach arrival condition"
                save_public(folder, "timeout", obs)
            write_json(folder / "report.json", report)
            print("[checkpoint]", json.dumps(report), flush=True)
    finally:
        env.close()


def verify_slot(args):
    from Policy.environment import DressingEnv
    slot = args.slot.resolve()
    folder = slot.parent
    # This reference contains ONLY public observations; no slot internals are
    # read by this script. The simulator handles restoration.
    with np.load(folder / "before_restore.npz", allow_pickle=False) as f:
        reference = {k: f[k] for k in f.files}
    env = DressingEnv(initial_slot=slot, max_episode_steps=100)
    try:
        obs, _ = env.reset(seed=0)
        save_public(folder, "after_restore", obs)
        report = {
            "base_position_error_m": np.linalg.norm(
                obs["base_pose_world"][:, :3] - reference["base_pose_world"][:, :3],
                axis=1).tolist(),
            "base_orientation_error_deg": np.rad2deg(2*np.arccos(np.clip(
                np.abs(np.sum(
                    obs["base_pose_world"][:, 3:] * reference["base_pose_world"][:, 3:],
                    axis=1)), 0., 1.))).tolist(),
            "grasp_position_error_m": np.linalg.norm(
                obs["grasp_pose_base"][:, :3] - reference["grasp_pose_base"][:, :3],
                axis=1).tolist(),
            "joint_max_abs_error": np.max(np.abs(
                obs["joint_position"] - reference["joint_position"]), axis=1).tolist(),
            "before_detections": detect_garments(reference),
            "after_detections": detect_garments(obs),
        }
        write_json(folder / "restore_report.json", report)
        print("[restore]", json.dumps(report), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    save = sub.add_parser("save")
    save.add_argument("--seeds", nargs="+", type=int, required=True)
    save.add_argument("--steps", type=int, default=900)
    save.add_argument("--output", type=Path, required=True)
    restore = sub.add_parser("verify")
    restore.add_argument("--slot", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "save":
        if args.steps < 1 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
            parser.error("Use positive steps and distinct nonnegative seeds")
        create_slots(args)
    else:
        verify_slot(args)


if __name__ == "__main__":
    main()
