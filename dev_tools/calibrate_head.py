#!/usr/bin/env python3
"""Extract STATIC head-camera calibration from the published robot asset only.

No simulator scene, object geometry, dynamic camera matrices or slot data.
Run in the official container. The result is a constant robot calibration.
"""
import argparse
import json
from pathlib import Path
import numpy as np

def main():
    print('[calibration] importing USD', flush=True)
    from pxr import Usd, UsdGeom, UsdPhysics
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", type=Path, default=Path("../RCareWorld-2.0/assets/robots/stretch_4/stretch_4.usd"))
    p.add_argument("--output", type=Path, default=Path("/output/dev_calibration/head_camera.json"))
    args = p.parse_args()
    print(f'[calibration] asset={args.asset.resolve()} exists={args.asset.is_file()}', flush=True)
    if not args.asset.is_file():
        raise FileNotFoundError(args.asset.resolve())
    stage = Usd.Stage.Open(str(args.asset.resolve()))
    print('[calibration] stage opened', flush=True)
    if not stage:
        raise RuntimeError("Could not open robot asset")
    def find(name):
        matches = [x for x in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()) if x.GetName() == name]
        for prim in matches:
            print(f"[calibration] candidate {prim.GetPath()} type={prim.GetTypeName()} rigid={prim.HasAPI(UsdPhysics.RigidBodyAPI)}", flush=True)
        rigid = [prim for prim in matches if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(rigid) == 1:
            return rigid[0]
        if len(matches) == 1 and matches[0].IsA(UsdGeom.Xformable):
            return matches[0]
        raise RuntimeError(f"Ambiguous {name}: {len(matches)} candidates, {len(rigid)} rigid bodies; inspect candidate paths above")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    base = np.asarray(cache.GetLocalToWorldTransform(find("base_footprint")),dtype=float).T
    head = np.asarray(cache.GetLocalToWorldTransform(find("camera_center_link")),dtype=float).T
    relative = np.linalg.inv(base) @ head
    print(f'[calibration] mount transform: {relative.tolist()}', flush=True)
    # Public config: head optical +Z = mount +X, image up = mount -Z.
    # Optical +X = image right = mount +Y, optical +Y = mount +Z.
    mount_from_optical = np.eye(4)
    mount_from_optical[:3,:3] = np.array([[0,0,1],[1,0,0],[0,1,0]])
    mount_from_optical[:3,3] = [0.0017,0,0]
    matrix = relative @ mount_from_optical
    if not np.allclose(matrix[:3,:3].T @ matrix[:3,:3],np.eye(3),atol=1e-4) or not np.isclose(np.linalg.det(matrix[:3,:3]),1,atol=1e-4):
        raise RuntimeError("Nonrigid static transform; inspect robot asset units/scale")
    # Refuse an implausible forward/down head pose instead of silently guessing.
    if matrix[0,2] < .5 or matrix[2,2] >= 0:
        raise RuntimeError(f"Unexpected head forward axis: {matrix[:,2]}")
    report = {"head_base_from_optical": matrix.tolist(),
              "source": str(args.asset), "horizontal_fov_deg": 70,
              "note": "Static authored robot geometry; validate against public observations before grasping."}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)

if __name__ == "__main__":
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    import traceback
    import sys
    try:
        main()
    except BaseException:
        detail = traceback.format_exc()
        print(detail, file=sys.stderr, flush=True)
        try:
            log = Path('/output/dev_calibration/error.txt')
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(detail)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
        raise
    finally:
        app.close()
