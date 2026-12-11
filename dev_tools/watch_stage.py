#!/usr/bin/env python3
"""Local human-only viewport for a normal stage-runner experiment.

Preload the maintained backend with a graphical SimulationApp before the
Gym adapter imports it. No viewport data is passed to a policy.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/PhyRC_Sim"))
os.environ["STRETCH4_HEADLESS"] = "0"
os.environ["STRETCH4_SHOW_COLLIDER"] = "0"
from Env_StandAlone import Teleop_TShirt_Stretch4_Env as backend
import stage_runner

# The existing RGB-D capture renders every observation, so the viewport
# updates during the normal policy loop without additional physics steps.
if __name__ == "__main__":
    stage_runner.main()
