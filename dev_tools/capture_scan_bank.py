#!/usr/bin/env python3
"""Development only: run the production scan, save its perception inputs."""
import argparse
import json
from pathlib import Path
import time
import traceback
import numpy as np
from stage_runner import ROOT, write_json, repo_revision, sha, save_slot
from dual_tabletop_navigation import make_controller
from benchmark_navigation import plain

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--calibration",type=Path,default=Path("/output/dev_calibration/head_camera.json"))
    p.add_argument("--robot-model",type=Path,default=Path("/output/dev_calibration/robot_mesh_model.json"))
    p.add_argument("--params",default="{}")
    p.add_argument("--steps",type=int,default=1100)
    p.add_argument("--save-slots",action="store_true")
    args=p.parse_args()
    if min(args.seeds)<0 or len(set(args.seeds))!=len(args.seeds) or args.steps<1:
        p.error("Distinct nonnegative seeds and positive step budget required")
    params=json.loads(args.calibration.read_text())
    params.update(json.loads(args.params))
    params["robot_mask_model_path"]=str(args.robot_model.resolve())
    make_controller(params)
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=dict(format_version=2,profile="actor_rgbd",development_only=True,
                  source_commit=repo_revision(),requested_seeds=args.seeds,
                  params=params,calibration_sha256=sha(args.calibration),
                  robot_model_sha256=sha(args.robot_model),
                  navigation_sha256=sha(ROOT/"participant/dual_tabletop_navigation.py"),entries=[])
    mpath=args.output/"manifest.json"
    write_json(mpath,manifest)
    from Policy.environment import DressingEnv
    env=DressingEnv(max_episode_steps=args.steps+10)
    try:
        for seed in args.seeds:
            start=time.perf_counter()
            folder=args.output/f"seed_{seed:06d}"
            folder.mkdir()
            entry=dict(seed=seed,status="running",directory=folder.name,scan_frames=[])
            manifest["entries"].append(entry)
            write_json(mpath,manifest)
            try:
                obs,_=env.reset(seed=seed)
                c=make_controller(params)
                def capture(label,observation):
                    path=folder/(label+".npz")
                    np.savez_compressed(path,**observation)
                    return dict(observation=str(path.relative_to(args.output)),observation_sha256=sha(path))
                entry.update(capture("initial",obs))
                original=c.observe
                def observe_recorded(observation,reset=False):
                    # Exact frames used by the production perception method,
                    # including any recovery refreshes; preserve call order.
                    frame=capture(f"scan_{len(entry['scan_frames']):04d}",observation)
                    frame.update(step=c.total,reset=bool(reset))
                    entry["scan_frames"].append(frame)
                    return original(observation,reset=reset)
                c.observe=observe_recorded
                steps=0
                ended=False
                while steps<args.steps:
                    c.status(obs)
                    if c.phase not in ("init","scan"): break
                    action=np.asarray(c(obs),dtype=np.float32)
                    if action.shape!=(2,9) or not np.isfinite(action).all() or np.any(abs(action)>1):
                        raise ValueError("Invalid production action")
                    if c.phase=="failure": break
                    if c.phase not in ("scan","allocate"):
                        raise RuntimeError("Unexpected scan transition: "+c.phase)
                    obs,_,terminated,truncated,_=env.step(action)
                    steps+=1
                    if terminated or truncated:
                        ended=True
                        break
                entry["final"]=capture("final",obs)
                entry.update(scan_phase=c.phase,steps=steps,scan_complete=bool(c.phase=="allocate" and not ended),
                             scan_reason=c.result.get("reason"),live_hem=plain(c.hem),
                             scan_status="environment_ended" if ended else ("complete" if c.phase=="allocate" else ("failure" if c.phase=="failure" else "timeout")))
                # Capture success means usable recordings, not successful scanning.
                if args.save_slots and entry["scan_complete"]:
                    private=folder/"private_restore"
                    private.mkdir()
                    if not save_slot(env,private,"scan"): raise RuntimeError("Slot save failed")
                    entry["private_restore_directory"]=str(private.relative_to(args.output))
                entry["status"]="success"
            except Exception as exc:
                entry.update(status="error",error=repr(exc))
                (folder/"error.txt").write_text(traceback.format_exc())
                raise
            finally:
                entry["wall_s"]=time.perf_counter()-start
                write_json(mpath,manifest)
                print(f"[scan_bank] seed={seed} status={entry['status']} scan={entry.get('scan_status')} frames={len(entry['scan_frames'])} wall_s={entry['wall_s']:.1f}",flush=True)
    finally:
        env.close()

if __name__=="__main__":
    main()
