"""G9b offline visible-hem diagnostic. No simulation or privileged inputs."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from garment_opening import inspect_opening
from robot_mask_model import RobotMaskModel, ANCHORS
from geometry import rotation_wxyz
from formation_turn import footprint
from occupancy_nav import Grid
from approach_mapping import shaded_fabric_mask

from insertion_alignment import measure_alignment, rank_retractions

def inspect(obs,cal,model,hands_report,mask):
    report,p,hl,ml=measure_alignment(obs,cal,mask,hands_report)
    grid=Grid(np.asarray(report["frame_origin_world_m"])[:2],res=.05,half=3.,local_height_aware=True)
    grid.robot_geometry=mask
    grid.fabric_mask_fn=shaded_fabric_mask
    grid.observe(obs,np.asarray(cal["head_base_from_optical"],float),float(cal.get("horizontal_fov_deg",70)),mask.prepare(obs,runtime=True))
    report["candidates"],report["ranked_candidates"]=rank_retractions(obs,model,grid.obstacle_points,report)
    report["limitation"]="Visible rim envelope, not a verified aperture. Retraction ranking assumes local edge follows corresponding tip; cloth deformation is unknown. No motion executed."
    return report,p,hl,ml

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("obs","calibration","model","hands","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    with np.load(a.obs,allow_pickle=False) as z: obs=dict(z)
    report,cloud,hands,grips=inspect(obs,json.loads(a.calibration.read_text()),RobotMaskModel.load(a.model,0.),json.loads(a.hands.read_text()),RobotMaskModel.load(a.model,.025))
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(12,6))
    for ax,k,label in zip(axes,(1,2),("Toward human (cm)","Height relative to hand midpoint (cm)")):
        ax.scatter(cloud[:,0]*100,cloud[:,k]*100,s=7,c="goldenrod",label="visible gold rim")
        ax.scatter(hands[:,0]*100,hands[:,k]*100,c="tab:green",marker="x",s=90,label="hand surface proxies")
        ax.scatter(grips[:,0]*100,grips[:,k]*100,c="tab:blue",marker="s",label="grippers")
        for h in hands:
            ax.axvline(h[0]*100,color="tab:green",ls="--",alpha=.5)
            if k==1: ax.annotate("",xy=(h[0]*100,h[1]*100),xytext=(h[0]*100,cloud[:,1].min()*100-3),arrowprops=dict(arrowstyle="->",color="tab:green"))
        ax.set(xlabel="Hand-axis lateral position (cm)",ylabel=label,aspect="equal")
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(a.output/"alignment.png",dpi=160); plt.close(fig)
    print(json.dumps(dict(sides=[{k:v for k,v in x.items() if k!="sections"} for x in report["sides"]],
                         best=report["ranked_candidates"][:5],limitation=report["limitation"]),indent=2,allow_nan=False))
if __name__=="__main__": main()
