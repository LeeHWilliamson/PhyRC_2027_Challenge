"""Rebuild portable policy constants from only the pinned public robot USD.

Offline dependencies: usd-core, scipy, numpy. No task scene or Isaac required.
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from scipy.spatial import ConvexHull
import calibrate_head
import export_robot_mask_model
import export_wrist_roll_limits

ROOT = Path(__file__).resolve().parents[1]
ASSET = "assets/custom/robots/stretch_4/stretch_4.usd"


def export(module, path):
    with patch.object(sys, "argv", [module.__name__, "--asset", str(ROOT / ASSET),
                                    "--output", str(path)]), contextlib.redirect_stdout(io.StringIO()):
        module.main()
    return json.loads(path.read_text())


def main():
    lock = json.loads((ROOT / "config/assets.lock.json").read_text())
    expected = next(a["sha256"] for a in lock["assets"] if a["path"] == ASSET)
    if hashlib.sha256((ROOT / ASSET).read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected Stretch asset")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "export.json"
        model = export(export_robot_mask_model, path)
        head = export(calibrate_head, path)
        wrist = export(export_wrist_roll_limits, path)
    # Only G2/G3 use actual vertices, for extrema along rotated axes.
    # Linear extrema are attained on the convex hull. Keep original precision.
    meshes = []
    for mesh in model["meshes"]:
        if mesh["visible"] and "finger" in mesh["component"]:
            v = mesh["vertices_m"]
            hull = sorted(ConvexHull(v).vertices)
            meshes.append({k: mesh[k] for k in ("link","component","visible","collision")}
                          | {"vertices_m": [v[i] for i in hull]})
    model.update(meshes=meshes, source=ASSET, note="Visible finger hull vertices for extrema only")
    model.update(head_base_from_optical=head["head_base_from_optical"],
                 horizontal_fov_deg=head["horizontal_fov_deg"],
                 wrist_roll_limits_deg=wrist["wrist_roll_limits_deg"])
    out = ROOT / "participant/stretch.json"
    out.write_text(json.dumps(model, sort_keys=True, allow_nan=False, separators=(",",":"))+"\n")
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
