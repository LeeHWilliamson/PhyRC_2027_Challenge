#!/usr/bin/env python3
"""Export moving component boxes and kinematic joint frames from STATIC robot USD.

Only the published robot asset is opened. No environment or simulation scene is
created. JSON is portable robot calibration, suitable for a NumPy-only policy.
"""
import argparse
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from robot_mask_model import JOINT_NAMES, ANCHORS, RobotMaskModel, rigid_inverse
from geometry import rotation_wxyz

def main():
    from pxr import Usd, UsdGeom, UsdPhysics
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset",type=Path,default=Path("../RCareWorld-2.0/assets/robots/stretch_4/stretch_4.usd"))
    p.add_argument("--output",type=Path,default=Path("/output/dev_calibration/robot_mask_model.json"))
    args=p.parse_args()
    stage=Usd.Stage.Open(str(args.asset.resolve()))
    if not stage: raise RuntimeError("Cannot open published robot asset")
    prims=list(Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()))
    bases=[q for q in prims if q.GetName()=="base_footprint"]
    rigid=[q for q in bases if q.HasAPI(UsdPhysics.RigidBodyAPI)]
    base=rigid[0] if len(rigid)==1 else bases[0] if len(bases)==1 else None
    if base is None: raise RuntimeError("Ambiguous base_footprint")
    root=base.GetPath().GetParentPath()
    root_path=str(base.GetPath())
    prims=[q for q in prims if q.GetPath().HasPrefix(root)]
    cache=UsdGeom.XformCache(Usd.TimeCode.Default())
    units=float(UsdGeom.GetStageMetersPerUnit(stage))
    def mat(prim):
        return np.asarray(cache.GetLocalToWorldTransform(prim),float).T
    def assert_rigid(t,name):
        if not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(t[:3,:3]),1,atol=1e-5):
            raise RuntimeError("Nonrigid link transform: "+name)
    def frame(pos,rot):
        a=np.eye(4)
        a[:3,3]=np.asarray(pos,float)*units
        a[:3,:3]=rotation_wxyz(np.r_[rot.GetReal(),np.asarray(rot.GetImaginary(),float)])
        return a
    graph=defaultdict(list)
    for q in prims:
        if not q.IsA(UsdPhysics.Joint): continue
        j=UsdPhysics.Joint(q)
        if j.GetJointEnabledAttr().Get() is False: continue
        b0=j.GetBody0Rel().GetTargets(); b1=j.GetBody1Rel().GetTargets()
        if not b0 or not b1: continue  # world attachment is not part of robot FK
        if len(b0)!=1 or len(b1)!=1: raise RuntimeError("Ambiguous joint bodies: "+str(q.GetPath()))
        if not (b0[0].HasPrefix(root) and b1[0].HasPrefix(root)): continue
        a,b=str(b0[0]),str(b1[0])
        if q.IsA(UsdPhysics.FixedJoint): kind,axis="fixed","X"
        elif q.IsA(UsdPhysics.RevoluteJoint): kind,axis="revolute",str(UsdPhysics.RevoluteJoint(q).GetAxisAttr().Get())
        elif q.IsA(UsdPhysics.PrismaticJoint): kind,axis="prismatic",str(UsdPhysics.PrismaticJoint(q).GetAxisAttr().Get())
        else: raise RuntimeError("Unsupported robot joint type: "+str(q.GetPath()))
        name=q.GetName()
        if kind!="fixed" and name not in JOINT_NAMES:
            raise RuntimeError("Joint missing from public manifest: "+name)
        f0=frame(j.GetLocalPos0Attr().Get(),j.GetLocalRot0Attr().Get())
        f1=frame(j.GetLocalPos1Attr().Get(),j.GetLocalRot1Attr().Get())
        e=dict(kind=kind,axis=axis,joint=name,frame0=f0.tolist(),
               frame1_inverse=rigid_inverse(f1).tolist())
        graph[a].append((b,e,False)); graph[b].append((a,e,True))
    tree=[]; visited={root_path}; queue=deque([root_path])
    while queue:
        a=queue.popleft()
        for b,e,reverse in graph[a]:
            if b in visited: continue
            visited.add(b); queue.append(b)
            tree.append(dict(parent=a,child=b,reverse=reverse,**e))
    # Non-rigid fixed child frames may be nested inside a connected body.
    # Do not infer attachments between disconnected sibling rigid links.
    def ensure_frame(path):
        path=str(path)
        if path in visited: return path
        prim=stage.GetPrimAtPath(path)
        parent=prim.GetParent()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError("Disconnected rigid body: "+path)
        while parent and parent.GetPath().HasPrefix(root):
            pp=str(parent.GetPath())
            if pp in visited:
                t=np.linalg.inv(mat(parent))@mat(prim)
                assert_rigid(t,path)
                t[:3,3]*=units
                tree.append(dict(parent=pp,child=path,kind="fixed",axis="X",
                    joint="nested_fixed_frame",frame0=t.tolist(),
                    frame1_inverse=np.eye(4).tolist(),reverse=False))
                visited.add(path)
                return path
            if parent.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError("Disconnected rigid ancestor: "+pp)
            parent=parent.GetParent()
        raise RuntimeError("No published kinematic attachment: "+path)
    anchors={}
    for name in ANCHORS:
        matches=[q for q in prims if q.GetName()==name and str(q.GetPath()) in visited]
        if not matches:
            matches=[q for q in prims if q.GetName()==name and q.IsA(UsdGeom.Xformable)]
        if len(matches)!=1: raise RuntimeError("Ambiguous public anchor "+name)
        anchors[name]=ensure_frame(matches[0].GetPath())
    boxes=[]; meshes=[]
    static={"base_footprint","base_link","mast_link","head_link",
            "wheel_0_link","wheel_1_link","wheel_2_link","camera_center_link"}
    for q in prims:
        if not q.IsA(UsdGeom.Mesh): continue
        im=UsdGeom.Imageable(q)
        visible=str(im.ComputeVisibility())!="invisible" and str(im.ComputePurpose()) in ("default","render","proxy")
        collision=q.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(q).GetCollisionEnabledAttr().Get() is not False
        if not visible and not collision: continue
        parts=str(q.GetPath()).split("/")
        owner=parts[len(str(root).split("/"))]
        if owner in static: continue
        owner_path=str(root)+"/"+owner
        # Link-local bounds remain tight under articulation.
        link=ensure_frame(owner_path)
        link_prim=stage.GetPrimAtPath(link)
        assert_rigid(mat(link_prim),link)
        t=np.linalg.inv(mat(link_prim))@mat(q)
        raw=UsdGeom.Mesh(q).GetPointsAttr().Get()
        if raw is None or not len(raw): continue
        xyz=np.asarray(raw,float)
        xyz=(xyz@t[:3,:3].T+t[:3,3])*units
        if not np.isfinite(xyz).all(): raise RuntimeError("Nonfinite mesh "+str(q.GetPath()))
        if visible:
            boxes.append(dict(link=link,component=owner,mesh=str(q.GetPath()),
                              lo=xyz.min(axis=0).tolist(),hi=xyz.max(axis=0).tolist()))
        approximation=None
        if collision and q.HasAPI(UsdPhysics.MeshCollisionAPI):
            approximation=str(UsdPhysics.MeshCollisionAPI(q).GetApproximationAttr().Get())
        mesh=UsdGeom.Mesh(q)
        counts=mesh.GetFaceVertexCountsAttr().Get()
        indices=mesh.GetFaceVertexIndicesAttr().Get()
        meshes.append(dict(link=link,component=owner,mesh=str(q.GetPath()),
            visible=visible,collision=collision,collision_approximation=approximation,
            vertices_m=xyz.tolist(),face_counts=list(map(int,counts if counts is not None else [])),
            face_indices=list(map(int,indices if indices is not None else []))))
    required={"lift_link","wrist_link","wrist_yaw_link","wrist_pitch_link",
              "wrist_roll_link","gripper_camera_link","gripper_finger_left_link",
              "gripper_finger_right_link","gripper_fingertip_left_link",
              "gripper_fingertip_right_link"}
    missing=required-{b["component"] for b in boxes}
    if missing: raise RuntimeError("Missing moving component geometry: "+str(sorted(missing)))
    active={e["joint"] for e in tree if e["kind"]!="fixed"}
    if not set(JOINT_NAMES[3:]).issubset(active):
        raise RuntimeError("Missing moving public joints: "+str(sorted(set(JOINT_NAMES[3:])-active)))
    data=dict(schema="stretch_mask_fk_v1",asset_sha256=hashlib.sha256(args.asset.read_bytes()).hexdigest(),
              source=str(args.asset),root=root_path,joint_names=list(JOINT_NAMES),
              tree=tree,anchors=anchors,boxes=boxes,meshes=meshes,meters_per_unit=units,
              note="Static robot-only link boxes and USD joint frames. Validate against public measured poses before use.")
    model=RobotMaskModel(data)
    model.transforms(np.zeros(len(JOINT_NAMES)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(f"Exported {len(tree)} links, {len(boxes)} moving mesh boxes: {args.output}",flush=True)
    print("Mesh inventory:", [(m["component"],len(m["vertices_m"]),m["visible"],m["collision"],m["collision_approximation"]) for m in meshes],flush=True)
    print("Components:",sorted({b["component"] for b in boxes}),flush=True)

if __name__=="__main__":
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True})
    try: main()
    finally: app.close()
