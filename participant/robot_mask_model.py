"""Robot-only forward kinematics and moving link-local mesh AABBs.

Runtime dependencies: NumPy, public joint/base/grasp/fingertip observations,
and a constant JSON exported from the published Stretch asset. No USD,
simulator, scene state, object geometry, or seed input at inference.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from geometry import rotation_wxyz

# Public DATA.md joint order; export records this exact order.
JOINT_NAMES = (
    "wheel_0_joint", "wheel_1_joint", "wheel_2_joint", "lift_joint",
    "arm_l1_joint", "arm_l2_joint", "arm_l3_joint", "arm_l4_joint",
    "wrist_yaw_joint", "wrist_pitch_joint", "wrist_roll_joint",
    "gripper_finger_left_joint", "gripper_finger_right_joint",
)
ANCHORS = ("grasp_center_link", "gripper_fingertip_left_link",
           "gripper_fingertip_right_link")

def joint_motion(kind, axis, q):
    m = np.eye(4)
    if kind == "fixed":
        return m
    a = np.eye(3)["XYZ".index(axis)]
    if kind == "prismatic":
        m[:3, 3] = a * q
    elif kind == "revolute":
        # Right-handed Rodrigues rotation, q in public radians.
        x,y,z = a
        k = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        m[:3,:3] += np.sin(q)*k + (1-np.cos(q))*(k@k)
    else:
        raise ValueError("Unsupported joint: "+str(kind))
    return m

def rigid_inverse(t):
    out = np.eye(4)
    out[:3,:3] = t[:3,:3].T
    out[:3,3] = -out[:3,:3] @ t[:3,3]
    return out

class RobotMaskValidationError(ValueError):
    """Static FK disagrees with measured public robot state."""

class RobotMaskModel:
    def __init__(self, data, padding=.025):
        if data.get("schema") != "stretch_mask_fk_v1":
            raise ValueError("Invalid static robot mask schema")
        if tuple(data["joint_names"]) != JOINT_NAMES:
            raise ValueError("Robot mask joint order differs from public DATA.md")
        self.root = data["root"]
        self.padding = float(padding)
        if not np.isfinite(self.padding) or not 0 <= self.padding <= .05:
            raise ValueError("Robot mask padding must be 0..0.05 m")
        self.source = data.get("asset_sha256")
        self.edges = []
        for e in data["tree"]:
            self.edges.append((e["parent"],e["child"],e["kind"],e["axis"],
                JOINT_NAMES.index(e["joint"]) if e["kind"]!="fixed" else None,
                np.asarray(e["frame0"],float),np.asarray(e["frame1_inverse"],float),
                bool(e["reverse"])))
        self.boxes = [(b["link"],b["component"],np.asarray(b["lo"],float)-self.padding,
                       np.asarray(b["hi"],float)+self.padding) for b in data["boxes"]]
        self.meshes = []
        for m in data.get("meshes", []):
            v=np.asarray(m["vertices_m"],float)
            if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all():
                raise ValueError("Invalid authored robot mesh vertices")
            self.meshes.append((m["link"],m["component"],v,bool(m["visible"]),bool(m["collision"])))
        self.anchors = dict(data["anchors"])
        if set(self.anchors)!=set(ANCHORS) or not self.boxes:
            raise ValueError("Missing public anchors or moving component boxes")
        for _,_,lo,hi in self.boxes:
            if lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite(np.r_[lo,hi]).all() or np.any(lo>hi):
                raise ValueError("Invalid moving link box")
        self.reset_monitor()

    def reset_monitor(self):
        self.last_validation = None
        self.bad_grasp_frames = [0,0]
        self.warning_frames = [0,0]
        self.runtime_hold = False
        self.runtime_frames = 0

    @classmethod
    def load(cls, path, padding=.025):
        raw = Path(path).read_bytes()
        model = cls(json.loads(raw), padding)
        model.model_sha256 = hashlib.sha256(raw).hexdigest()
        return model

    def transforms(self, q):
        q = np.asarray(q,float)
        if q.shape!=(len(JOINT_NAMES),) or not np.isfinite(q).all():
            raise ValueError("Expected 13 finite public measured joints per robot")
        out = {self.root:np.eye(4)}
        for parent,child,kind,axis,index,f0,f1i,reverse in self.edges:
            t = f0 @ joint_motion(kind,axis,0. if index is None else q[index]) @ f1i
            out[child] = out[parent] @ (rigid_inverse(t) if reverse else t)
        return out

    def validate(self, transforms, grasp, fingertips):
        actual = np.asarray(grasp,float)
        tips = np.asarray(fingertips,float)
        if actual.shape!=(7,) or tips.shape!=(2,3) or not np.isfinite(np.r_[actual,tips.ravel()]).all():
            raise ValueError("Expected public grasp pose and two fingertip origins")
        g = transforms[self.anchors[ANCHORS[0]]]
        r = rotation_wxyz(actual[3:])
        angle = float(np.degrees(np.arccos(np.clip((np.trace(g[:3,:3].T@r)-1)/2,-1,1))))
        return dict(grasp_error_m=float(np.linalg.norm(g[:3,3]-actual[:3])),
                    grasp_orientation_error_deg=angle,
                    fingertip_errors_m=[float(np.linalg.norm(transforms[self.anchors[name]][:3,3]-tip))
                                        for name,tip in zip(ANCHORS[1:],tips)])

    def prepare(self, obs, check=True, runtime=False):
        q = np.asarray(obs["joint_position"],float)
        if q.shape!=(2,len(JOINT_NAMES)):
            raise ValueError("Expected public joint_position shape (2,13)")
        transforms = [self.transforms(row) for row in q]
        self.last_validation = [self.validate(t,g,f) for t,g,f in
            zip(transforms,obs["grasp_pose_base"],obs["fingertip_position_base"])]
        if runtime:
            # A bad grasp anchor may indicate a bad wrist chain. Do not
            # widen the entire robot mask or extrapolate an unknown pose.
            self.runtime_frames += 1
            for i,v in enumerate(self.last_validation):
                bad = v["grasp_error_m"]>.025 or v["grasp_orientation_error_deg"]>5.
                self.bad_grasp_frames[i] = self.bad_grasp_frames[i]+1 if bad else 0
                if bad or max(v["fingertip_errors_m"])>.025:
                    self.warning_frames[i] += 1
                v["grasp_mismatch"] = bool(bad)
                v["finger_mismatch"] = [bool(e>.025) for e in v["fingertip_errors_m"]]
                # Only the affected fingertip link gets a measured-origin
                # correction; its orientation remains the FK approximation.
                # Do not shift a finger body or enlarge into nearby cloth.
                v["tip_translation_correction_m"] = [0.,0.]
                if not bad:
                    for j,name in enumerate(ANCHORS[1:]):
                        link=self.anchors[name]
                        delta=np.asarray(obs["fingertip_position_base"][i,j],float)-transforms[i][link][:3,3]
                        distance=float(np.linalg.norm(delta))
                        if .005 < distance <= .05:
                            transforms[i][link]=transforms[i][link].copy()
                            transforms[i][link][:3,3]+=delta
                            v["tip_translation_correction_m"][j]=distance
            self.runtime_hold = any(v["grasp_mismatch"] for v in self.last_validation)
        elif check:
            for i,v in enumerate(self.last_validation):
                if max(v["grasp_error_m"],*v["fingertip_errors_m"])>.025 or v["grasp_orientation_error_deg"]>5.:
                    raise RobotMaskValidationError(f"Robot {i} static FK inconsistent with public pose: {v}")
        return transforms

    def mesh_vertices(self, transforms, components=None, representation="visible"):
        """Yield exact authored vertices transformed into base coordinates.
        Collision meshes are authored inputs, not necessarily cooked colliders.
        """
        if representation not in ("visible","collision"):
            raise ValueError("Unknown mesh representation")
        for link,name,v,visible,collision in self.meshes:
            if components is not None and name not in components: continue
            if not (visible if representation=="visible" else collision): continue
            t=transforms[link]
            yield name,v@t[:3,:3].T+t[:3,3]

    def component_masks(self, local, transforms):
        """Yield per-component membership, in each moving link's own frame."""
        for link,name,lo,hi in self.boxes:
            t=transforms[link]
            xyz=(local-t[:3,3])@t[:3,:3]
            yield name, np.all((xyz>=lo)&(xyz<=hi),axis=1)

    def mask(self, local, transforms):
        result=np.zeros(len(local),bool)
        for _,inside in self.component_masks(local,transforms):
            result|=inside
        return result
