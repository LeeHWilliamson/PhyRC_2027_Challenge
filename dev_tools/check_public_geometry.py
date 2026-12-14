"""Check portable FK and visible hem on public observation snapshots only."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"participant"))
from robot_mask_model import RobotMaskModel
from garment_opening import inspect_opening


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations", type=Path)
    p.add_argument("--full-model", type=Path)
    args = p.parse_args()
    path = Path(__file__).resolve().parents[1]/"participant/stretch.json"
    cal = json.loads(path.read_text())
    model = RobotMaskModel.load(path)
    full = RobotMaskModel.load(args.full_model) if args.full_model else None
    names = {m[1] for m in model.meshes}
    residuals, extrema, widths = [], [], []
    for file in sorted(args.observations.glob("*.npz")):
        with np.load(file, allow_pickle=False) as data:
            obs = {k: data[k] for k in ("joint_position","grasp_pose_base","base_pose_world",
                    "fingertip_position_base","rgb","depth","depth_valid")}
        transforms = model.prepare(obs, runtime=True)
        for v in model.last_validation:
            residuals.append([v["grasp_error_m"],v["grasp_orientation_error_deg"],
                              max(v["fingertip_errors_m"])])
        if full:
            for t, q in zip(transforms, obs["joint_position"]):
                def limits(m, fk):
                    pts = np.concatenate([v for _,v in m.mesh_vertices(fk, names)])
                    return np.stack([pts.min(0),pts.max(0)])
                extrema.append(np.max(abs(limits(model,t)-limits(full,full.transforms(q)))))
        rim, _ = inspect_opening(obs,np.asarray(cal["head_base_from_optical"]),70,model)
        if rim["status"] == "provisional":
            widths.append(rim["selected"]["transverse_width_m"])
    if not residuals:
        p.error("No public snapshots")
    print("frames",len(residuals)//2,"max grasp m / deg / tip m",np.max(residuals,0))
    print("unique rims",len(widths),"width range m", (min(widths),max(widths)) if widths else None)
    if extrema:
        print("max extrema difference m",max(extrema))
        np.testing.assert_allclose(extrema,0,atol=1e-10)


if __name__ == "__main__":
    main()
