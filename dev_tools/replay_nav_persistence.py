#!/usr/bin/env python3
"""CPU-only counterfactual map replay; recorded motion is not policy success."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"participant"))
from dual_tabletop_navigation import make_controller
from approach_mapping import ClearingObstacleMemory

def load(path):
    with np.load(path,allow_pickle=False) as z: return dict(z)

def ppm(path,g,baseline,poses):
    im=np.full((*g.hits.shape,3),[45,48,55],np.uint8)
    im[g.seen]=[210,215,220]
    im[baseline]=[100,55,40]
    im[g.hits&~baseline]=[180,50,190]
    for pose in poses:
        c=g.cell(pose[:2])
        if g.inside(c): im[c]=[0,220,220]
    im=np.repeat(np.repeat(im.transpose(1,0,2)[::-1],3,0),3,1)
    with path.open("wb") as f:
        f.write(f"P6\n{im.shape[1]} {im.shape[0]}\n255\n".encode())
        f.write(im.tobytes())

def self_test():
    m=ClearingObstacleMemory()
    p=np.array([[0.,0.,1.]])
    s=np.array([[3,2,2]])
    poses=np.array([[0.,0.,0.,1.,0.,0.,0.],[0.,0.,0.,1.,0.,0.,0.]])
    for tick in (0,10,20,30):
        poses[0,0]=tick*.004
        m.update(p,s,poses,tick)
    assert m.promoted==1 and len(m.rows)==1
    empty=np.empty((0,3))
    m.update(empty,empty.astype(int),poses,60)
    assert len(m.rows)==1
    # Identity optical calibration, point centered in a 5x5 image.
    obs={"base_pose_world":poses.copy(),"depth":np.full((5,5,5,1),2.),
         "depth_valid":np.ones((5,5,5,1),bool)}
    obs["base_pose_world"][:,:3]=0.
    obs["depth_valid"][:]=False
    m.contradict(obs,np.eye(4),70.,60,empty)
    assert len(m.rows)==1
    obs["depth_valid"][:]=True
    for tick in (70,80,90):
        m.contradict(obs,np.eye(4),70.,tick,empty)
    assert m.cleared==1 and not m.rows
    m=ClearingObstacleMemory()
    m.update(p,s,poses,0)
    m.update(empty,empty.astype(int),poses,21)
    assert not m.rows and m.expired==1
    print("Synthetic promotion, occlusion retention, clearing and expiration: PASS",flush=True)

def replay(trial,out,model,ttl):
    report=json.loads((trial/"report.json").read_text())
    params=dict(report["params"],robot_mask_model_path=str(model.resolve()),
                occupancy_hit_ttl_steps=ttl)
    initial=load(trial/"initial.npz")
    controllers=[make_controller(dict(params,navigation_persistence_enabled=x,
                  navigation_raise_enabled=False)) for x in (False,True)]
    for c in controllers:
        c.initialize(initial)
        if c.phase=="failure": raise RuntimeError(c.result)
    files=sorted((trial/"observations").glob("*.npz"))
    if not files: raise ValueError("No periodic observations: "+str(trial))
    frames={int(p.stem):p for p in files if p.stem.isdigit()}
    frames[0]=trial/"initial.npz"
    frames[int(report["steps"])]=trial/"final.npz"
    d=report["diagnostics"]
    history=[h for h in d.get("history",[]) if "path_world_xy" in h]
    allocation_step=history[0]["step"] if history else None
    out.mkdir(parents=True,exist_ok=False)
    stats=[]; last=0; allocated=False
    # Sparse replay uses recorded tick numbers, not fabricated intermediate frames.
    for tick,path in sorted(frames.items()):
        obs=load(path)
        reset=allocation_step is not None and tick>=allocation_step and not allocated
        allocated|=reset
        for c in controllers:
            c.total=tick
            c.mask_transforms=c.robot_geometry.prepare(obs,runtime=True)
            if c.robot_geometry.runtime_hold: raise RuntimeError(f"FK hold at {tick}")
            c.observe_grid(obs,reset=reset)
        a,b=controllers
        extra=b.grid.hits&~a.grid.hits
        rec=dict(step=tick,gap_steps=tick-last,baseline_hits=int(a.grid.hits.sum()),
            persistent_hits=int(b.grid.hits.sum()),extra_cells=int(extra.sum()),
            retained_cells=len(b.persistent_cells),promoted=b.memory.promoted,cleared=b.memory.cleared,
            robots_raw_extra=[bool(extra[b.grid.cell(p[:2])]) for p in obs["base_pose_world"]])
        # Would the recorded robot position or installed route be blocked?
        # This is a diagnostic, not a prediction of actual alternate motion.
        paths=[h for h in history if h["step"]<=tick]
        if paths:
            h=paths[-1]; i=h["robot"]
            pose=obs["base_pose_world"][i,:2]
            route=np.asarray(h["path_world_xy"])
            j=int(np.argmin(np.linalg.norm(route-pose,axis=1)))
            for label,c in zip(("baseline","persistent"),controllers):
                g=c.grid;g.inflate(c.clearance,obs["base_pose_world"][1-i,:2],max(.48,2*c.clearance))
                rec[label+"_start_raw"]=bool(g.hits[g.cell(pose)])
                rec[label+"_start_inflated"]=bool(g.blocked[g.cell(pose)])
                rec[label+"_nearest_waypoint_clear"]=bool(g.clear(g.cell(pose),g.cell(route[j]),escape=True))
        stats.append(rec);last=tick
        if reset or tick==max(frames) or len(stats)%10==0:
            ppm(out/f"map_{tick:06d}.ppm",b.grid,a.grid.hits,obs["base_pose_world"])
    result=dict(seed=report.get("seed"),source=str(trial),frames=len(stats),ttl_steps=ttl,
        max_gap_steps=max(s["gap_steps"] for s in stats),
        peak_extra_cells=max(s["extra_cells"] for s in stats),
        final=stats[-1],extra_raw_robot_frames=sum(any(s["robots_raw_extra"]) for s in stats),
        additional_blocked_nearest_waypoint_frames=sum(s.get("baseline_nearest_waypoint_clear",False) and not s.get("persistent_nearest_waypoint_clear",True) for s in stats),
        clear_events=controllers[1].memory.clear_events,history=stats,
        limitations="Sparse recorded views; not exact live refresh schedule or alternate trajectory. Nearest recorded waypoint is a proxy, not original active waypoint. Additional occupied cells are not necessarily false positives.")
    (out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial",type=Path,nargs="+")
    p.add_argument("--output",type=Path)
    p.add_argument("--model",type=Path,default=ROOT/"output/dev_calibration/robot_mesh_model.json")
    p.add_argument("--ttl",type=int,default=20)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    self_test()
    if not args.trial:
        if args.self_test:return
        p.error("--trial required")
    if not args.output:p.error("--output required")
    args.output.mkdir(parents=True,exist_ok=False)
    results=[]
    for i,trial in enumerate(args.trial):
        start=time.perf_counter()
        r=replay(trial,args.output/f"trial_{i:02d}",args.model,args.ttl)
        r["wall_s"]=time.perf_counter()-start
        results.append({k:v for k,v in r.items() if k!="history"})
        (args.output/"summary.json").write_text(json.dumps(results,indent=2)+"\n")
        print(f"seed={r['seed']} frames={r['frames']} promoted={r['final']['promoted']} extra_peak={r['peak_extra_cells']} cleared={r['final']['cleared']} wall_s={r['wall_s']:.1f}",flush=True)
if __name__=="__main__":main()
