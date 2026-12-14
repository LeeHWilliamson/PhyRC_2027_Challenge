#!/usr/bin/env python3
"""Development-only public observation bank; one Isaac instance, no policy motion.

Seed identifiers and optional private checkpoints are development metadata,
never controller inputs. Each NPZ contains exactly the public observation.
"""
import argparse
from pathlib import Path
import time
import traceback

import numpy as np

from stage_runner import write_json, repo_revision, sha, save_slot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--save-slots", action="store_true",
                   help="Optional private local restore slots, separate from public observations")
    p.add_argument("--preview", action="store_true", help="Save public RGB camera PPMs")
    args = p.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        p.error("Use distinct nonnegative seeds")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(format_version=1, development_only=True,
                    source_commit=repo_revision(), requested_seeds=args.seeds,
                    profile="actor_rgbd", entries=[])
    manifest_path = args.output / "manifest.json"
    write_json(manifest_path, manifest)
    from Policy.environment import DressingEnv
    env = DressingEnv(profile="actor_rgbd")
    try:
        for seed in args.seeds:
            started = time.perf_counter()
            folder = args.output / f"seed_{seed:06d}"
            folder.mkdir()
            entry = dict(seed=seed, status="running", directory=folder.name)
            manifest["entries"].append(entry)
            write_json(manifest_path, manifest)
            try:
                # The official reset already settles physics. No additional actions.
                obs, _ = env.reset(seed=seed)
                arrays = {k: np.asarray(v) for k, v in obs.items()}
                if any(a.dtype.hasobject for a in arrays.values()):
                    raise ValueError("Unexpected object array in public observation")
                target = folder / "initial.npz"
                temp = folder / "initial.tmp.npz"
                np.savez_compressed(temp, **arrays)
                temp.replace(target)
                entry.update(observation=str(target.relative_to(args.output)),
                             observation_sha256=sha(target),
                             fields={k: dict(shape=list(a.shape), dtype=str(a.dtype))
                                     for k, a in arrays.items()},
                             bytes=target.stat().st_size,
                             simulation_time_s=float(obs["simulation_time_s"]))
                if args.preview:
                    for i, rgb in enumerate(arrays["rgb"]):
                        h, w = rgb.shape[:2]
                        with (folder / f"cam{i}.ppm").open("wb") as f:
                            f.write(f"P6\n{w} {h}\n255\n".encode())
                            f.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
                if args.save_slots:
                    slots = folder / "private_restore"
                    slots.mkdir()
                    if not save_slot(env, slots, "initial"):
                        raise RuntimeError("Local slot save failed")
                    entry["private_restore_directory"] = str(slots.relative_to(args.output))
                entry["status"] = "success"
            except Exception as exc:
                entry.update(status="error", error=repr(exc))
                (folder / "error.txt").write_text(traceback.format_exc())
                raise
            finally:
                entry["wall_s"] = time.perf_counter() - started
                write_json(manifest_path, manifest)
                print(f"[seed_bank] seed={seed} status={entry['status']} "
                      f"wall_s={entry['wall_s']:.1f}", flush=True)
    finally:
        env.close()
    print(f"[seed_bank] captured {len(manifest['entries'])} seeds: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
