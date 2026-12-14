#!/usr/bin/env python3
"""Development-only host scheduler; never submitted as policy."""
import argparse
import ast
import csv
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
# name, controller, maximum control ticks, wall minutes, snapshot interval
STAGES=[
    ("nav","dual_tabletop_navigation",5000,45,40),
    ("pregrasp","dual_tabletop_pregrasp",3200,30,20),
    ("first_grasp","tabletop_first_grasp",2200,25,10),
    ("second_grasp","tabletop_second_grasp",2200,25,10),
    ("lift","tabletop_bilateral_lift",1800,25,20),
    ("turn","formation_turn",3600,50,40),
    ("approach","human_approach",2400,35,40),
    ("alignment","dressing_alignment",2400,30,20),
]
PRIMARY=(47,48,50,55)
ALL=tuple(range(47,67))

def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def container_path(path):
    return "/output/"+str(path.resolve().relative_to(ROOT/"output"))

def command(stage,seed,out,slot,params):
    name,controller,steps,minutes,every=stage
    cmd=["./run.sh","python","/project/dev_tools/stage_runner.py",
         "--controller","/project/participant/"+controller+".py",
         "--output",container_path(out),"--params",json.dumps(params,separators=(",",":")),
         "--steps",str(steps),"--repeats","1","--settle-steps","20",
         "--snapshot-every",str(every),"--log-every","40",
         "--save-success","--save-failure"]
    cmd+=["--seeds",str(seed)] if slot is None else ["--slot",container_path(slot)]
    # Public final camera images are always saved by stage_runner.
    # Limit expensive extra renders to final alignment.
    if name=="alignment": cmd+=["--debug-views","--debug-size","512"]
    return cmd

def project_containers():
    return set(subprocess.check_output(["docker","ps","-q","--filter","label=phyrc.project=PhyRC_2027"],text=True,timeout=15).split())

def run(cmd,log,seconds,isaac=False):
    if seconds<=0: return "budget",None
    before=project_containers() if isaac else set()
    if before: raise RuntimeError("Another PhyRC container is active")
    with log.open("w") as f:
        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            return "exit",proc.wait(timeout=seconds)
        except (subprocess.TimeoutExpired,KeyboardInterrupt) as exc:
            # Stop the Docker container itself, not just the attached client.
            # No other project container may be launched during this batch.
            if isaac:
                for cid in project_containers()-before:
                    subprocess.run(["docker","kill",cid],stdout=f,stderr=f,timeout=20,check=True)
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait(timeout=20)
            if isinstance(exc,KeyboardInterrupt): raise
            if isaac and project_containers(): raise RuntimeError("Container cleanup incomplete")
            return "wall_timeout",None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--hours",type=float,default=7.)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--through",choices=[s[0] for s in STAGES],default="alignment")
    p.add_argument("--navigation-persistence",action="store_true")
    p.add_argument("--wait-idle",action="store_true",help="Wait for existing project run to release runtime lock before starting budget")
    p.add_argument("--primary",nargs="+",type=int,default=list(PRIMARY))
    p.add_argument("--seeds",nargs="+",type=int,default=list(ALL))
    p.add_argument("--min-free-gb",type=float,default=10.)
    args=p.parse_args()
    if not 0<args.hours<=24 or args.min_free_gb<0: p.error("Invalid budget")
    if len(set(args.seeds))!=len(args.seeds) or len(set(args.primary))!=len(args.primary) or not set(args.primary)<=set(args.seeds) or min(args.seeds)<0:
        p.error("Use distinct nonnegative seeds; primary must be subset")
    out=args.output.resolve()
    container_path(out)
    if out.exists(): p.error("Output already exists")
    cal=ROOT/"output/dev_calibration/head_camera.json"
    model=ROOT/"output/dev_calibration/robot_mesh_model.json"
    params=json.loads(cal.read_text())
    params["robot_mask_model_path"]=container_path(model)
    params["turn_angle_deg"]=180
    if not json.loads(model.read_text()).get("meshes"): p.error("Mesh-enabled robot model required")
    for path in [ROOT/"dev_tools/stage_runner.py",ROOT/"dev_tools/inspect_hands.py"]+[ROOT/"participant"/(s[1]+".py") for s in STAGES]:
        ast.parse(path.read_text(),filename=str(path))
    # Host dependencies for same-episode public hand localization.
    subprocess.run([sys.executable,"-c","import numpy; import PIL"],check=True)
    subprocess.run(["docker","info","--format","{{.ServerVersion}}"],check=True,timeout=20)
    if args.wait_idle and not args.dry_run:
        import fcntl
        lock=ROOT/"cache/runtime.lock"
        lock.parent.mkdir(exist_ok=True)
        print("Waiting for existing project run to finish...",flush=True)
        with lock.open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
        while project_containers(): time.sleep(5)
    elif project_containers() and not (args.dry_run and args.wait_idle):
        p.error("Stop active PhyRC container first")
    stages=STAGES[:next(i+1 for i,s in enumerate(STAGES) if s[0]==args.through)]
    if args.navigation_persistence:
        params["navigation_persistence_enabled"]=True
        stages=[(s[0],s[1],s[2],s[3],20) if s[0]=="nav" else s for s in stages]
    if not (ROOT/".runtime/PhyRC_Sim/Assets/Garment/Tops/Modelink/t_shirt_short.usd").is_file(): p.error("Prepared assets missing")
    secondary=[s for s in args.seeds if s not in args.primary]
    plan=dict(primary=args.primary,secondary=secondary,hours=args.hours,
              stages=[dict(name=s[0],controller=s[1],steps=s[2],wall_minutes=s[3],snapshot_every=s[4]) for s in stages],
              source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              params=params)
    print(json.dumps(plan,indent=2),flush=True)
    if args.dry_run:
        print("DRY RUN: prerequisites checked; no simulator started. Runtime handoffs remain untested.")
        return
    out.mkdir(parents=True)
    summary=dict(plan=plan,rows=[],status="running")
    start=time.monotonic()
    deadline=start+args.hours*3600
    def record(row):
        summary["rows"].append(row)
        summary["elapsed_wall_s"]=time.monotonic()-start
        write(out/"summary.json",summary)
        cols=["batch","seed","stage","status","wall_s","steps","elapsed_sim_s","reason","checkpoint","directory"]
        with (out/"summary.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore"); w.writeheader(); w.writerows(summary["rows"])
        print("[overnight]",json.dumps(row),flush=True)
    def remaining():
        if shutil.disk_usage(out).free<args.min_free_gb*1e9: return 0
        return max(0,deadline-time.monotonic()-60)
    def stage_run(batch,seed,stage,slot):
        name=stage[0]
        folder=out/f"seed_{seed:06d}"/name
        folder.parent.mkdir(parents=True,exist_ok=True)
        row=dict(batch=batch,seed=seed,stage=name,directory=str(folder.relative_to(out)))
        t=time.monotonic()
        try:
            if remaining()<=0: return None
            local=dict(params)
            if name=="alignment":
                hands=folder.parent/"hands"
                cmd=[sys.executable,str(ROOT/"dev_tools/inspect_hands.py"),"--trial",
                     str(folder.parent/"approach"/"trial_0000"),"--calibration",str(cal),
                     "--model",str(model),"--output",str(hands)]
                why,code=run(cmd,folder.parent/"hands.log",min(300,remaining()))
                if why!="exit" or code!=0: raise ValueError("Hand localization failed: "+str((why,code)))
                hand=json.loads((hands/"report.json").read_text())
                if hand.get("status")!="provisional" or len(hand.get("hands",[]))!=2:
                    raise ValueError("No provisional same-episode bilateral hand estimate")
                local["hand_reference"]={k:v for k,v in hand.items() if k!="frames"}
            why,code=run(command(stage,seed,folder,slot,local),folder.parent/(name+".log"),
                         min(stage[3]*60,remaining()),isaac=True)
            report_path=folder/"trial_0000/report.json"
            report=json.loads(report_path.read_text()) if report_path.is_file() else {}
            checkpoint=folder/"trial_0000/slot_stage.npz"
            row.update(status=report.get("status","missing_report") if why=="exit" else why,
                       steps=report.get("steps"),elapsed_sim_s=report.get("elapsed_sim_s"),
                       reason=report.get("error") or report.get("diagnostics",{}).get("reason"))
            if why=="exit" and code==0 and report.get("status")=="success" and report.get("settled_status")=="success" and report.get("checkpoint_saved") and checkpoint.is_file():
                row.update(status="success",checkpoint=str(checkpoint.relative_to(out)))
                return checkpoint
            if row["status"]=="success": row.update(status="checkpoint_rejected",reason="Process/settled/checkpoint validation failed")
            elif not row["reason"]: row["reason"]=f"runner={why}, exit={code}"
            return None
        except (ValueError,OSError) as exc:
            row.update(status="error",reason=repr(exc))
            return None
        finally:
            if "status" in row:
                row["wall_s"]=time.monotonic()-t; record(row)
    try:
        # A: four complete independent chains. B: fresh navigation for others.
        # C: pregrasp from successful B checkpoints only.
        arrivals={}
        for seed in args.primary:
            slot=None
            for stage in stages:
                if remaining()<=0: break
                slot=stage_run("A",seed,stage,slot)
                if slot is None: break
        for seed in secondary:
            if remaining()<=0: break
            slot=stage_run("B",seed,STAGES[0],None)
            if slot is not None: arrivals[seed]=slot
        for seed,slot in arrivals.items():
            if remaining()<=0: break
            stage_run("C",seed,STAGES[1],slot)
        summary["status"]="budget_or_disk_stop" if remaining()<=0 else "finished"
    except KeyboardInterrupt:
        summary["status"]="interrupted"
        raise
    except Exception as exc:
        summary.update(status="scheduler_error",error=repr(exc))
        raise
    finally:
        summary["elapsed_wall_s"]=time.monotonic()-start
        write(out/"summary.json",summary)

if __name__=="__main__": main()
