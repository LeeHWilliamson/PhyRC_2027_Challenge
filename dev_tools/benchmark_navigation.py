#!/usr/bin/env python3
"""Offline initial-view navigation benchmark, not a closed-loop success test."""
import argparse
import csv
import json
from pathlib import Path
import time
import traceback

import numpy as np
from stage_runner import ROOT, write_json, repo_revision, sha
from dual_tabletop_navigation import make_controller
from hem_perception import estimate_hem
from perception import detect_garments


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def path_metrics(grid, start, route, goal):
    points = [np.asarray(start), *route[1], np.asarray(goal)]
    cells = set()
    for a, b in zip(points[:-1], points[1:]):
        cells.update(grid.line(grid.cell(a), grid.cell(b)))
    cells = [c for c in cells if grid.inside(c)]
    return dict(weighted_cost_m=route[0],
                geometric_length_m=sum(float(np.linalg.norm(b-a)) for a,b in zip(points[:-1],points[1:])),
                observed_cell_fraction=float(np.mean([grid.seen[c] for c in cells])) if cells else None,
                waypoints_world_xy=[p.tolist() for p in points])


def benchmark(obs, params, folder, scan=None, bank=None):
    c = make_controller(params)
    result = dict(status="running", detections=detect_garments(obs), head_hem_estimates=[])
    c.initialize(obs)
    if c.phase == "failure":
        return dict(result, status="initialization_rejected", reason=c.result.get("reason"))
    if not c.guard(obs):
        return dict(result, status="initialization_rejected", reason=c.result.get("reason"))
    for robot in (0,1):
        try:
            h = estimate_hem(obs, robot, c.matrix, c.hfov)
            result["head_hem_estimates"].append(h)
        except (ValueError, np.linalg.LinAlgError) as exc:
            result["head_hem_estimates"].append(dict(robot=robot, error=str(exc)))
    scan_stats=[]
    if scan is not None:
        # Replay exact perception calls and original policy tick numbers.
        # This is perception replay, not a counterfactual motion rollout.
        for frame in scan["scan_frames"]:
            view=load_observation(bank,frame)
            c.total=int(frame["step"])
            c.mask_transforms=c.robot_geometry.prepare(view)
            c.observe(view,reset=frame["reset"])
            scan_stats.append(dict(step=c.total,hem_score=c.hem_score,
                                   map_hits=int(c.grid.hits.sum()),
                                   map_seen=int(c.grid.seen.sum()),
                                   self_filtered=int(c.grid.self_filtered)))
        obs=load_observation(bank,scan["final"])
        c.total=int(scan["steps"])+1
        c.mask_transforms=c.robot_geometry.prepare(obs)
        result.update(scan_status=scan["scan_status"],scan_reason=scan["scan_reason"],
                      scan_frames=len(scan_stats),scan_history=scan_stats,
                      live_hem=scan["live_hem"])
    # Live allocation resets transient hits but preserves accumulated coverage
    # and the best hem observed during scanning.
    c.observe(obs, reset=True)
    g = c.grid
    result.update(hem=c.hem, map_hits=int(g.hits.sum()), map_seen=int(g.seen.sum()),
                  self_filtered=int(g.self_filtered), unsupported_depth_samples=int(g.unsupported_samples),
                  obstacle_points_by_camera={str(i):int(np.sum(g.obstacle_sources[:,0]==i)) for i in (3,4)})
    if scan is not None and not scan["scan_complete"]:
        result.update(status="scan_incomplete", reason=scan["scan_reason"] or scan["scan_status"])
    elif c.hem is None:
        result.update(status="needs_scan" if scan is None else "no_scan_hem", reason="No confident hem in recorded views")
    else:
        ok = c.allocate(obs)
        result.update(allocation_options=c.options, feasible_options=sum("combined_cost_m" in x for x in c.options),
                      assignment=c.assignment, order=c.order)
        if not ok:
            result.update(status="no_initial_route" if scan is None else "no_scan_route", reason="No feasible assignment on recorded final-view map")
        else:
            poses=obs["base_pose_world"][:,:2]
            first,second=c.order
            routes=[]
            for robot,other in ((first,poses[second]),(second,c.assignment[first]["goal_world_xy"])):
                candidate=c.assignment[robot]
                route=c.route(poses[robot],candidate,other)
                if route is None:
                    raise RuntimeError("Selected allocation did not reproduce")
                routes.append(dict(robot=robot, **path_metrics(g,poses[robot],route,candidate["goal_world_xy"])))
            result.update(status="initial_plan_feasible" if scan is None else "scan_plan_feasible", routes=routes)
            # Restore first-leg inflation for the existing debug map.
            c.route(poses[first],c.assignment[first],poses[second])
    c.save_debug_map(obs, folder / "occupancy.ppm")
    np.savez_compressed(folder / "map.npz", hits=g.hits, seen=g.seen, blocked=g.blocked,
                        origin=g.origin, resolution=g.res, obstacle_points=g.obstacle_points,
                        obstacle_sources=g.obstacle_sources)
    return result


def load_observation(bank,entry):
    path=bank/entry["observation"]
    if sha(path)!=entry["observation_sha256"]:
        raise ValueError("Observation hash mismatch: "+str(path))
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--calibration",type=Path,default=ROOT/"output/dev_calibration/head_camera.json")
    p.add_argument("--robot-model",type=Path,default=ROOT/"output/dev_calibration/robot_mesh_model.json")
    p.add_argument("--params",default="{}",help="Optional JSON overrides for navigation settings")
    p.add_argument("--seeds",nargs="+",type=int)
    args=p.parse_args()
    manifest=json.loads((args.bank/"manifest.json").read_text())
    if manifest.get("format_version") not in (1,2) or manifest.get("profile")!="actor_rgbd":
        p.error("Expected actor_rgbd seed bank format 1 or 2")
    scan_mode=manifest["format_version"]==2
    params=json.loads(args.calibration.read_text())
    if scan_mode: params.update(manifest["params"])
    params.update(json.loads(args.params))
    params["robot_mask_model_path"]=str(args.robot_model.resolve())
    if not args.robot_model.is_file(): p.error("Robot model missing")
    # Fail early for invalid calibration/model rather than repeating per seed.
    make_controller(params)
    entries=[e for e in manifest["entries"] if e["status"]=="success" and
             (args.seeds is None or e["seed"] in args.seeds)]
    if not entries: p.error("No matching successful captures")
    args.output.mkdir(parents=True,exist_ok=False)
    summary=dict(source_commit=repo_revision(),bank=str(args.bank.resolve()),params=params,
                 calibration_sha256=sha(args.calibration),robot_model_sha256=sha(args.robot_model),
                 navigation_sha256=sha(ROOT/"participant/dual_tabletop_navigation.py"),
                 scope="recorded scan perception replay; not physical navigation or grasp success" if scan_mode else "initial public views only; not full scan, physical navigation or grasp success",trials=[])
    for e in entries:
        seed=e["seed"]
        folder=args.output/f"seed_{seed:06d}"
        folder.mkdir()
        started=time.perf_counter()
        try:
            obs=load_observation(args.bank,e)
            result=benchmark(obs,params,folder,scan=e if scan_mode else None,bank=args.bank)
        except Exception as exc:
            result=dict(status="error",reason=repr(exc))
            (folder/"error.txt").write_text(traceback.format_exc())
        result=plain(dict(result,seed=seed,wall_s=time.perf_counter()-started))
        write_json(folder/"report.json",result)
        summary["trials"].append(result)
        summary["counts"]={s:sum(t["status"]==s for t in summary["trials"]) for s in
                           ("initial_plan_feasible","needs_scan","no_initial_route","scan_plan_feasible","no_scan_route","no_scan_hem","scan_incomplete","initialization_rejected","error")}
        write_json(args.output/"summary.json",summary)
        print(f"[navigation] seed={seed} {result['status']} options={result.get('feasible_options','-')} "
              f"wall_s={result['wall_s']:.2f}",flush=True)
    with (args.output/"summary.csv").open("w",newline="") as f:
        cols=["seed","status","feasible_options","map_hits","map_seen","wall_s","reason"]
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary["trials"])
    print(summary["counts"],flush=True)

if __name__=="__main__":
    main()
