#!/usr/bin/env python3
"""Measure published Stretch robot mesh geometry in base coordinates.

Development-only static asset inspection. No scene, checkpoint, actions,
or garment/manikin geometry. Mesh vertices measure authored geometry,
not tracking uncertainty or a swept volume.
"""
import argparse
import json
from pathlib import Path
import numpy as np

def main():
    from pxr import Usd, UsdGeom, UsdPhysics
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", type=Path, default=Path("../RCareWorld-2.0/assets/robots/stretch_4/stretch_4.usd"))
    p.add_argument("--output", type=Path, default=Path("/output/dev_calibration/robot_geometry.json"))
    args = p.parse_args()
    stage = Usd.Stage.Open(str(args.asset.resolve()))
    if not stage:
        raise RuntimeError("Cannot open robot asset")
    prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    bases = [q for q in prims if q.GetName() == "base_footprint"]
    rigid = [q for q in bases if q.HasAPI(UsdPhysics.RigidBodyAPI)]
    base = rigid[0] if len(rigid)==1 else bases[0] if len(bases)==1 else None
    if base is None:
        raise RuntimeError("Ambiguous base_footprint: "+str([str(q.GetPath()) for q in bases]))
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    base_from_world = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(base),float).T)
    units = float(UsdGeom.GetStageMetersPerUnit(stage))
    def summary(a):
        if not len(a): return None
        lo,hi=a.min(axis=0),a.max(axis=0)
        return dict(count=len(a),min_xyz_m=lo.tolist(),max_xyz_m=hi.tolist(),
                    size_xyz_m=(hi-lo).tolist(),max_radius_m=float(np.linalg.norm(a[:,:2],axis=1).max()))
    meshes=[]; clouds=[]; other=[]
    for q in prims:
        if not q.IsA(UsdGeom.Mesh):
            if q.IsA(UsdGeom.Gprim): other.append(str(q.GetPath()))
            continue
        mesh=UsdGeom.Mesh(q)
        pts=np.asarray(mesh.GetPointsAttr().Get(),float)
        if not pts.size: continue
        transform=base_from_world@np.asarray(cache.GetLocalToWorldTransform(q),float).T
        a=(pts@transform[:3,:3].T+transform[:3,3])*units
        if not np.isfinite(a).all(): raise RuntimeError("Nonfinite mesh: "+str(q.GetPath()))
        imageable=UsdGeom.Imageable(q)
        visible=str(imageable.ComputeVisibility())!="invisible"
        purpose=str(imageable.ComputePurpose())
        rad=np.linalg.norm(a[:,:2],axis=1)
        mask=((rad<.30)&(a[:,2]<.32))|((rad<.18)&(a[:,2]>=.32)&(a[:,2]<1.65))|((rad<=.24)&(a[:,2]>=1.48)&(a[:,2]<=1.65))
        meshes.append(dict(path=str(q.GetPath()),visible=visible,purpose=purpose,
                           bounds=summary(a),upper_vertices=summary(a[a[:,2]>=1.40]),
                           upper_outside_current_mask=summary(a[(a[:,2]>=1.40)&~mask])))
        if visible and purpose in ("default","render","proxy"): clouds.append(a)
    if not clouds: raise RuntimeError("No visible mesh geometry found")
    a=np.concatenate(clouds)
    rad=np.linalg.norm(a[:,:2],axis=1)
    head=(a[:,2]>=1.48)&(a[:,2]<=1.65)&(rad<=.24)
    column=(a[:,2]>=.32)&(a[:,2]<1.65)&(rad<.18)
    report=dict(source=str(args.asset.resolve()),base_prim=str(base.GetPath()),meters_per_unit=units,
                up_axis=str(UsdGeom.GetStageUpAxis(stage)),all_visible_meshes=summary(a),
                base_below_032=summary(a[a[:,2]<.32]),upper_above_140=summary(a[a[:,2]>=1.40]),
                upper_outside_current_head_and_column=summary(a[(a[:,2]>=1.40)&~(head|column)]),
                head_height_band=summary(a[(a[:,2]>=1.48)&(a[:,2]<=1.65)]),
                upper_meshes=[m for m in meshes if m["upper_vertices"] is not None],
                all_meshes=meshes,nonmesh_gprims_not_measured=other,
                limitation="Authored mesh vertex bounds only; includes render/proxy variants and default articulation pose. Inspect per-mesh paths to distinguish head, column and movable arm. Does not certify collision clearance.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="all_meshes"},indent=2),flush=True)
    print("Full report:",args.output,flush=True)

if __name__=="__main__":
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True})
    try:
        main()
    finally:
        app.close()
