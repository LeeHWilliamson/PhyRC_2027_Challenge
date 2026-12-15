#!/usr/bin/env python3
"""Host-only cross-checkpoint dressing validation. Run from prepared repo."""
import argparse,json,time,csv,subprocess,shutil
from pathlib import Path
from overnight_batch import ROOT,container_path,run,write,project_containers

STAGES=[
 ("alignment","dressing_alignment",2400,"success"),
 ("roll","opening_roll",1000,"success"),
 ("insertion","contact_tolerant_insertion",1000,"unverified"),
 ("inchworm","operation_floof_alternating",600,"unverified"),
 ("front","rear_navigation_only",1500,"success"),
 ("regrasp","rear_lower_center_grasp_only",500,"unverified"),
 ("lift","central_lift_probe",200,"unverified"),
]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--input",type=Path,required=True)
 p.add_argument("--output",type=Path,required=True)
 p.add_argument("--hours",type=float,default=7.)
 p.add_argument("--dry-run",action="store_true")
 p.add_argument("--start",choices=["alignment","roll","insertion"],default="alignment")
 a=p.parse_args()
 slots=sorted(a.input.resolve().glob("*.npz"))
 if not slots: p.error("No NPZ files")
 out=a.output.resolve()
 container_path(out)
 for slot in slots: container_path(slot)
 if out.exists(): p.error("Output already exists")
 params=json.loads((ROOT/"output/dev_calibration/head_camera.json").read_text())
 params.update(robot_mask_model_path="/output/dev_calibration/robot_mesh_model.json",
  wrist_roll_limits_deg=json.loads((ROOT/"participant/stretch.json").read_text())["wrist_roll_limits_deg"],
  insertion_speed_m_s=.25)
 stages=STAGES[next(i for i,s in enumerate(STAGES) if s[0]==a.start):]
 print(json.dumps(dict(inputs=[str(s) for s in slots],stages=stages,hours=a.hours),indent=2),flush=True)
 if a.dry_run: return
 if project_containers(): p.error("Close active simulator first")
 out.mkdir(parents=True)
 deadline=time.monotonic()+a.hours*3600
 summary={"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),"rows":[]}
 def record(row):
  summary["rows"].append(row); write(out/"summary.json",summary)
  with (out/"summary.csv").open("w",newline="") as f:
   w=csv.DictWriter(f,fieldnames=["case","stage","status","steps","elapsed_sim_s","reason","checkpoint"],extrasaction="ignore")
   w.writeheader(); w.writerows(summary["rows"])
  print("[dress]",json.dumps(row),flush=True)
 def stage(case,name,controller,steps,slot,local,expected):
  folder=case/name
  row=dict(case=case.name,stage=name)
  remaining=deadline-time.monotonic()
  if remaining<60 or shutil.disk_usage(out).free<10e9: return None,{}
  cmd=["./run.sh","python","/project/dev_tools/stage_runner.py","--slot",container_path(slot),
    "--controller","/project/participant/"+controller+".py","--output",container_path(folder),
    "--params",json.dumps(local,separators=(",",":")),"--repeats","1","--steps",str(steps),
    "--settle-steps","20" if expected=="success" else "0","--save-success","--save-failure","--log-every","20"]
  if name in ("insertion","inchworm","regrasp","lift"): cmd+=["--cloth-load-diagnostics"]
  why,code=run(cmd,case/(name+".log"),min(remaining,1800),isaac=True)
  report_path=folder/"trial_0000/report.json"
  report=json.loads(report_path.read_text()) if report_path.is_file() else {}
  d=report.get("diagnostics",{})
  status=report.get("status","missing_report")
  row.update(status=status if why=="exit" else why,steps=report.get("steps"),elapsed_sim_s=report.get("elapsed_sim_s"),
   reason=report.get("error") or d.get("reason") or d.get("completion"))
  cp=folder/"trial_0000"/("slot_stage.npz" if expected=="success" else "slot_unverified.npz")
  ok=why=="exit" and code==0 and status==expected and cp.is_file()
  if expected=="success": ok=ok and report.get("checkpoint_saved") and report.get("settled_status")=="success"
  # Unverified completion is a motion outcome, not a dressing success.
  if name=="inchworm": ok=ok and bool(d.get("release_trigger"))
  if name=="regrasp": ok=ok and d.get("helper_close_intent") is True and d.get("achieved_lift_m",0)>.05
  if name=="lift": ok=ok and d.get("achieved_lift_m",0)>.05
  if ok: row["checkpoint"]=str(cp.relative_to(out))
  elif status==expected: row["status"]="handoff_rejected"
  record(row)
  return (cp if ok else None),report
 for i,slot in enumerate(slots):
  if deadline-time.monotonic()<60: break
  case=out/f"{i:02d}_{slot.stem}"; case.mkdir()
  local=dict(params)
  try:
   # Optional same-episode report beside source checkpoint; otherwise collect
   # fresh public observations. Never reuse another seed's hand coordinates.
   sidecar=slot.with_suffix(".hands.json")
   if sidecar.is_file():
    hand=json.loads(sidecar.read_text())
   else:
    _,r=stage(case,"hands","dressing_hand_probe",40,slot,local,"unverified")
    hand=r.get("diagnostics",{}).get("hand_reference",{})
   if hand.get("status")!="provisional" or len(hand.get("hands",[]))!=2:
    record(dict(case=case.name,stage="hand_reference",status="uncertain",reason="No reliable same-episode bilateral estimate"))
    continue
   local["hand_reference"]={k:v for k,v in hand.items() if k!="frames"}
   write(case/"params.json",local)
   for name,ctrl,steps,expected in stages:
    if name=="lift":
     # The released helper varies by seed; use actual regrasp report.
     local["lift_robot"]=int(last_report["diagnostics"]["helper"])
    slot,last_report=stage(case,name,ctrl,steps,slot,local,expected)
    if slot is None: break
  except (ValueError,OSError,KeyError) as e:
   record(dict(case=case.name,stage="case",status="error",reason=repr(e)))
 summary["status"]="finished";write(out/"summary.json",summary)
if __name__=="__main__": main()
