#!/usr/bin/env python3
"""Human-only geometry feasibility report. NEVER import into policy/training.
Reads private scene geometry for manual engineering review only. No actions,
targets, labels, changes to physics or geometry, or policy-readable outputs.
"""
import argparse
import json
from pathlib import Path
import sys
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/PhyRC_Sim"))

def array(x):
    if hasattr(x, "detach"): x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float).reshape(-1, 3)

def bounds(p):
    if not len(p): return None
    lo, hi = p.min(axis=0), p.max(axis=0)
    return dict(count=len(p), min_xyz_m=lo.tolist(), max_xyz_m=hi.tolist(),
                size_xyz_m=(hi-lo).tolist())

def shape(p):
    if not len(p): return None
    q=p-p.mean(axis=0)
    _, _, axes=np.linalg.svd(q, full_matrices=False)
    return dict(world_bounds=bounds(p), pca_axes=axes.tolist(),
                pca_extents_m=np.ptp(q@axes.T, axis=0).tolist())

def boundary_report(points, faces):
    # Only actual topological boundary edges; do not guess holes on closed meshes.
    edges=Counter()
    for f in faces:
        for a,b in zip(f, np.roll(f,-1)):
            if a!=b: edges[tuple(sorted((int(a),int(b))))]+=1
    graph=defaultdict(set)
    for (a,b),n in edges.items():
        if n==1: graph[a].add(b); graph[b].add(a)
    seen=set(); out=[]
    for start in graph:
        if start in seen: continue
        stack=[start]; component=set()
        while stack:
            v=stack.pop()
            if v in component: continue
            component.add(v); stack.extend(graph[v]-component)
        seen.update(component)
        ids=sorted(component)
        es=[(a,b) for a in ids for b in graph[a] if a<b]
        length=sum(float(np.linalg.norm(points[a]-points[b])) for a,b in es)
        out.append(dict(vertex_count=len(ids), closed_loop=all(len(graph[a])==2 for a in ids),
                        perimeter_m=length, geometry=shape(points[ids])))
    return dict(components=sorted(out,key=lambda x:-x["perimeter_m"]),
                nonmanifold_edge_count=sum(n>2 for n in edges.values()),
                note="Components are not anatomically labeled; seams, duplicate vertices or closed topology may prevent identifying garment openings.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--slot",type=Path)
    g.add_argument("--seed",type=int)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): p.error("Output exists; use a new path")
    if args.slot and not args.slot.is_file(): p.error("Slot not found")
    from Policy.environment import DressingEnv
    env=DressingEnv(initial_slot=args.slot.resolve() if args.slot else None,max_episode_steps=10)
    try:
        from pxr import Usd, UsdGeom
        obs,_=env.reset(seed=args.seed if args.seed is not None else 0)
        stage=env.stage
        cache=UsdGeom.XformCache(Usd.TimeCode.Default())
        bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
        units=float(UsdGeom.GetStageMetersPerUnit(stage))
        def prim_bounds(path):
            prim=stage.GetPrimAtPath(path)
            if not prim: return dict(path=path,missing=True)
            r=bbox.ComputeWorldBound(prim).ComputeAlignedRange()
            if r.IsEmpty(): return dict(path=path,empty=True)
            return dict(path=path,world_bounds=bounds(np.array([r.GetMin(),r.GetMax()],float)*units))
        def meshes(path):
            root=stage.GetPrimAtPath(path)
            if not root: return
            for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Mesh): continue
                m=UsdGeom.Mesh(prim)
                raw=m.GetPointsAttr().Get()
                if raw is None or not len(raw): continue
                x=array(raw)
                t=np.asarray(cache.GetLocalToWorldTransform(prim),float).T
                world=(x@t[:3,:3].T+t[:3,3])*units
                counts=np.asarray(m.GetFaceVertexCountsAttr().Get(),int)
                inds=np.asarray(m.GetFaceVertexIndicesAttr().Get(),int)
                faces=np.split(inds,np.cumsum(counts)[:-1]) if len(counts) else []
                yield prim,world,faces
        human_path=str(env.backend.human.prim_path)
        human_meshes=[]; clouds=[]
        human_root=stage.GetPrimAtPath(human_path)
        inverse=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(human_root),float).T)
        for prim,world,_ in meshes(human_path):
            im=UsdGeom.Imageable(prim)
            visible=str(im.ComputeVisibility())!="invisible"
            purpose=str(im.ComputePurpose())
            human_meshes.append(dict(path=str(prim.GetPath()),visible=visible,purpose=purpose,geometry=shape(world)))
            if visible and purpose in ("default","render"): clouds.append(world)
        human=dict(**prim_bounds(human_path),meshes=human_meshes)
        if clouds:
            world=np.concatenate(clouds)
            # Preserve world metre lengths while undoing root rotation, not its scale.
            axes=np.linalg.inv(inverse)[:3,:3]
            axes=axes/np.linalg.norm(axes,axis=0)
            origin=np.linalg.inv(inverse)[:3,3]*units
            local=(world-origin)@axes
            human["visible_geometry"]=shape(world)
            human["root_oriented_bounds_m"]=bounds(local)
            lo,hi=local[:,2].min(),local[:,2].max()
            human["height_slices"]=[dict(z_range_m=[float(a),float(b)],bounds=bounds(local[(local[:,2]>=a)&(local[:,2]<b)]))
                for a,b in zip(np.linspace(lo,hi+1e-8,21)[:-1],np.linspace(lo,hi+1e-8,21)[1:])]
            human["slice_note"]="Whole-body horizontal sections, not isolated anatomical landmarks; seated arms may overlap torso."
        garment=[]
        for cloth in env.cloths:
            live=array(cloth.get_world_positions())
            path=str(cloth.prim_path)
            authored=[]
            for prim,world,faces in meshes(path):
                row=dict(path=str(prim.GetPath()),authored_geometry=shape(world),
                         authored_boundary=boundary_report(world,faces))
                if len(world)==len(live):
                    row["live_boundary_assuming_same_vertex_order"]=boundary_report(live,faces)
                    row["live_boundary_note"]="Matching count only; vertex ordering not independently verified."
                authored.append(row)
            garment.append(dict(path=path,live_geometry=shape(live),meshes=authored))
        report=dict(development_only=True,prohibited_policy_input=True,
                    source_slot=str(args.slot) if args.slot else None,seed=args.seed,
                    stage_meters_per_unit=units,garment=garment,human=human,
                    chair=prim_bounds("/World/Chair"),
                    tables=[prim_bounds("/World/garment_table_%d"%i) for i in range(len(env.backend.tables))],
                    limitations=["Snapshot after reset; garment shape depends on pose and deformation.",
                    "Authored USD mesh coordinates may differ from live cloth; no rest-shape claim.",
                    "Boundary perimeter is not effective aperture; folded fabric and topology can distort interpretation.",
                    "Human slices do not automatically identify head, shoulders or arms.",
                    "Bounds are not collision meshes or swept clearance certificates.",
                    "Human review only; never use this report to generate policy targets or training labels."])
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print("Human-only geometry report:",args.output,flush=True)
    finally:
        env.close()

if __name__=="__main__": main()
