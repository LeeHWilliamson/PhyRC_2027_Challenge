"""Build a deterministic, offline-only zip and load it outside the checkout."""
import argparse
import ast
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1] / "participant"
MODULES = set("""
alignment_planner approach_mapping contact_advance controller dressing_alignment dual_tabletop_navigation
dual_tabletop_pregrasp formation_turn garment_contact garment_opening geometry
human_memory dressing_collision hand_localization hem_perception human_approach human_localization insertion_alignment
insertion_widen navigation_telemetry occupancy_nav opening_roll perception pickup_policy
policy robot_mask_model rolling_pickup tabletop_bilateral_lift tabletop_first_grasp
tabletop_second_grasp dressing_pipeline contact_tolerant_insertion clearance_insertion
simple_insertion manual_height_insertion manual_insertion_probe bilateral_insertion entry_geometry
operation_floof_alternating operation_floof_direct_strafe operation_floof_strafe
operation_floof_yaw operation_floof rear_navigation_only rear_collar_footprint
rear_collar_navigation rear_collar_lift rear_lower_center_grasp_only rear_lower_center_grasp
hem_regrasp_lift central_lift_probe central_hem_overarm central_hem_regrasp
""".split())
EXTERNAL = set("collections hashlib heapq json numpy pathlib sys time".split())


def files():
    pending = ["policy"]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen or name in EXTERNAL:
            continue
        if name not in MODULES:
            raise ValueError(f"Unreviewed dependency: {name}")
        seen.add(name)
        for node in ast.walk(ast.parse((ROOT / (name+".py")).read_text())):
            if isinstance(node, ast.Import):
                pending.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                pending.append(node.module)
    return sorted([n+".py" for n in seen] + ["stretch.json"])


SMOKE = """
import importlib.util
from pathlib import Path
import numpy as np
spec = importlib.util.spec_from_file_location("phyrc_submitted_policy", Path("policy.py").resolve())
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
p = module.load_policy(checkpoint=None, observation_space=None, action_space=None)
assert (p.stages[-1][0]=="contact") == Path("experimental_contact.flag").exists()
for name, factory, _ in p.stages:
    factory(dict(p.params, hand_reference={}))
from alignment_planner import search
for _ in range(2):
    p.reset()
    # Invalid reset posture should reject cleanly at the intended guard.
    obs = dict(base_pose_world=np.tile([0.,0.,0.,1.,0.,0.,0.],(2,1)),controller_target=np.zeros((2,9)),
               gripper_close_command=np.ones((2,1),bool))
    a = p(obs)
    assert p.events[-1]["reason"] == "Expected both grippers open", p.events
    assert a.shape == (2,9) and a.dtype == np.float32 and not np.any(a)
"""


def build(out, contact=False):
    entries = files()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)/"submission.zip"
        with zipfile.ZipFile(tmp, "w") as z:
            if contact:
                z.writestr(zipfile.ZipInfo("experimental_contact.flag"), b"")
            for name in entries:
                z.writestr(zipfile.ZipInfo(name), (ROOT/name).read_bytes(),
                           compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(tmp) as z:
            z.extractall(folder)
        subprocess.run([sys.executable,"-I","-c",SMOKE],cwd=folder,check=True)
        data = tmp.read_bytes()
        out.parent.mkdir(parents=True,exist_ok=True)
        with out.open("xb") as f:
            f.write(data)
        print(out,len(entries)+int(contact),"files",len(data),"bytes",hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--contact-probe",action="store_true")
    args = parser.parse_args()
    build(args.output, args.contact_probe)
