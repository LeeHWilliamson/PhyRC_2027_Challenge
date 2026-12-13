# DEV_STATE.md — PhyRC Stage 1 sprint

**Snapshot:** 2026-12-13, early afternoon Central time, before the result of dual tabletop navigation v4.
**Active branch:** `dual-tabletop-pickup` (forked from main). Main preserves the earlier suspended-grasp strategy.
**Team:** Lee (local simulation, manual manipulation, physical insight) and Brobot (implementation, analysis, diagnostics).
**Read first:** [AGENTS.md](AGENTS.md), [competition rules](docs/competition/RULES.md), [policy guide](docs/competition/POLICY.md).

## 1. Objective and constraints

Achieve all 50 points by autonomously dressing a static person with a T-shirt using two Stretch 4 robots. Do not substitute a partial-score objective. Working deadline in our sprint plan: Dec 15, 2026 23:59 AoE (Dec 16 05:59 CST); confirm on Codabench before submission. Aim to submit earlier. Official policy guide specifies three hidden seeds, 900 seconds per episode including inference time, and a zip with top-level policy.py defining load_policy. Local practice seeds are not final judging seeds.

Public observations at 20 Hz; normalized (2,9) actions. Cameras in order: overview (0), robot 0 wrist (1), robot 1 wrist (2), robot 0 head (3), robot 1 head (4). Public base pose is XYZ + WXYZ quaternion. Use only legal inputs and published robot geometry in policy/training. Private geometry is only for human development inspection, not action target generation.

## 2. Architecture decision — dual tabletop pickup

**Current strategy:** detect shirt/hem; allocate two opposing grasp targets and inward-facing base poses; navigate both robots with retracted arms; grasp sequentially while shirt remains supported by table; lift together; expand and stabilize opening; transport/rotate to human; dress human.

**Manual demonstration (confirmed by Lee):** seed 47, two robots on opposite sides of table, facing each other. Roll both grippers vertical. Align each with a blue-fabric point a few centimeters inward from gold bottom hem. Lower until lower finger barely rests on table; extend and close the first gripper, retract a few centimeters to flatten fabric, repeat with second robot, lift. Produced an excellent-looking bilateral grip and opening. No screenshot or saved checkpoint from that particular demonstration was confirmed. It is a feasibility observation, not evidence of autonomous reliability. Reobserve second grasp target after first grasp/retraction.

Why switch: the former center/hem pickup -> suspended seam grasp -> release/regrasp architecture introduced avoidable floating fabric perception and manipulation problems. A table constrains the garment. Keep previous working controllers, but do not spend more time on suspended seam acquisition unless new evidence warrants reverting.

## 3. Established prior capabilities and reusable code

See source in participant/; inspect actual signatures before integrating. Not all successful stages are end-to-end autonomous or tested on varied scenes.

- Initial single-robot tabletop pickup succeeded across several tested seeds. Relevant modules: navigation_policy.py (visual approach), hem_perception.py, hem_alignment.py, pregrasp_probe.py, hover_policy.py, rolling_pickup.py, pickup_pipeline.py, grasp_retention.py, horizontal_retention.py. Prior pickup includes lifting/retention; adapt to close and retract while keeping shirt on table.
- Prior suspended secondary grasp achieved 10/10 parameter trials from a manually prepositioned scene, not 10 distinct starting layouts. Bilateral acquisition, handoff and grip retention were demonstrated from staged configurations. Suspended seam approach is retired for now.
- Coordinated leveling/expansion, active base tension control, translation ~2.4 m and 180-degree rotation worked from bilateral-grip checkpoints. Reuse these implementations where appropriate, rather than rebuilding coordinated motion. Checkpoint of completed rotation: output/experiments/transport_rotate_v3/trial_0000/slot_stage.npz.
- Dressing/threading onto the person and complete evaluation are NOT yet demonstrated.
- Public projection helpers: geometry.py, perception.py, hem_perception.py; low-level control: controller.py; grid: occupancy_nav.py.
- Earlier navigation checkpoint: output/experiments/seam_navigation_v4_case0/trial_0000/slot_stage.npz (old suspended strategy; not current grasp-ready state).
- Other old experiment output includes aligned_pipeline_batch_v1 and regression_v2. Local files are on Lee's machine; verify paths/existence rather than assuming availability through GitHub.

## 4. Current dual navigation controller

`participant/dual_tabletop_navigation.py` uses public RGB-D, a shared occupancy grid, and both base poses. Scan both head cameras, estimate planar gold hem, construct opposing targets along hem tangent with inward offset, compensate fingertip lateral offset, assess two assignments x two execution orders via weighted Dijkstra, move sequentially, actively stabilize stationary partner, orient and approach, verify both positions/speeds. No grasp/lift actions yet.

Current provisional geometry: 0.83 m base-to-target standoff; 0.045 m inset along hem endpoint and 0.045 m toward blue material; 0.25 m staging offset; 0.05 m grid; 0.26 m environment inflation; 0.52 m partner exclusion. Lee measured base diameter 0.43 m, so physical radius 0.215 m. 0.26 m is a conservative inherited estimate, not a verified swept footprint; possible 0.24 m inflation/0.48 m partner exclusion were discussed, NOT implemented. Do not reduce margins merely to hide perception errors. Retracted arms and upper assembly may extend beyond base. Final position tolerance 0.035 m, yaw 0.045 rad (~2.6 degrees); intermediate waypoint tolerance 0.015 m in v3 onward.

## 5. Navigation experiments: seed 47

| Run | Observed result | Key interpretation |
|---|---|---|
| v1 | 489 steps; no translation, no feasible assignment; 1161 hits | Offline inspection: fresh map 422 hits, 8/8 route checks feasible; reconstructed persistent map 1154 saved hits, 0/8 feasible. Both starting cells inflated-blocked, destinations/corridors clear. |
| v2 | 1059 steps, 52.95 sim s; robot 1 positioned (2.35 cm, 0.017 deg); robot 0 stopped 1.15 m from goal | Fresh allocation + expiring hits fixed initial allocation; later waypoint blocked, replan rejected 1 step later. |
| v3 | 1225 steps, 61.25 sim s; robot 1 positioned (2.52 cm, 0.021 deg); robot 0 stopped 0.645 m from goal | Supported depth filter and consistent segment checks improved travel. Fresh coherent head-height cluster remains. |
| v4 | Result unknown at this snapshot | Same seed, diagnostic-only changes, extra screenshots/failure checkpoint. Read output when available; no intentional navigation behavior change. |

V1 offline script dev_tools/inspect_dual_navigation.py reconstructs map from saved PPM and final.npz. Its original model reflects v1; do not assume it exactly reproduces later versions. PPM markers can obscure cells.

Changes through v3:
- ac580f0: fresh map at allocation, obstacle TTL 20 steps (~1 sim second), refresh every 10 steps, keep accumulated seen mask. Temporary unseen real obstacles can expire; don't equate unknown with safe.
- 622f131: reuse supported 3D depth filtering (3 samples in neighboring 5 cm voxels) and wrist mask, retain elevated obstacles for navigation, segment/corner checks and waypoint validation, detailed collision coordinates. Existing geometric mask approximates base radius 0.30 m below 0.32 m height, column radius 0.18 m from 0.32 to 1.65 m, arm/gripper capsules. This is imperfect and may not cover head.

## 6. Immediate blocker — likely robot self-observation

V3 robot 0 at [-1.788751, -0.661674] m, target waypoint [-1.802180, -0.687427] m. Robot 1 already parked facing robot 0's destination. Active robot yaw error ~95.6 degrees. Replan failed at step 1225, start raw=false, inflated=true, partner=false. Blocking raw cell centers [-1.652180, -0.537427], [-1.652180, -0.487427], age 0. Seven supporting world-space points:

    [-1.629674, -0.544176, 1.568286]
    [-1.631645, -0.522533, 1.568368]
    [-1.628775, -0.538039, 1.551260]
    [-1.633407, -0.514737, 1.551310]
    [-1.628644, -0.552224, 1.533903]
    [-1.628273, -0.531587, 1.533984]
    [-1.637063, -0.505741, 1.533917]

Head optical origin calibration height ~1.562 m. Cluster near robot 0 (~0.20 m horizontally) lies outside the approximate 0.18 m column mask, consistent with upper robot assembly. External screenshot showed no obvious corresponding freestanding obstacle. **Leading hypothesis, NOT confirmed:** robot 1's head sees robot 0's head/upper assembly; leaked depth enters shared grid, inflation makes robot 0 obstruct itself. Robot 0 could instead be detecting its own geometry; camera projection error is another possibility. Point coherence and age argue against merely stale/isolated noise. Do not claim camera identity until diagnostic confirms.

Next actions:
1. Read v4 report and annotated source images; inspect obstacle_source_counts_by_camera and obstacle_source_samples (camera index 3/4, original pixel/RGB, world coordinates, both robot-relative frames, age and observation step). Compare source pixels to the actual component. Check failure checkpoint manually if helpful. If v4 succeeds, save checkpoint and move on; do not keep tuning navigation unnecessarily.
2. If cross-observation confirmed, derive a specific upper assembly self-mask from published robot geometry + public poses, using robot-relative measurements to validate. Apply consistently to both cameras/robots. Retain explicit partner exclusion. Do not erase arbitrary nearby environmental points. If evidence instead indicates planner/executor mismatch, address that directly.
3. Use saved RGB-D for offline validation before another expensive run where feasible. Confirm the fix removes the offending points while retaining genuine tables/obstacles. Then rerun same seed, verify both poses, and test other seeds. Avoid multiple speculative changes at once.
4. Implement cooperative tabletop grasp from successful navigation checkpoint. First close at table height, retract slightly, update second target, close second, coordinated lift. Verify actual grip retention and opening, not merely commanded closure.
5. Integrate existing expansion/transport/rotation, develop dressing/threading, test end-to-end and package. Time-box stage investigations to preserve time for dressing.

## 7. Diagnostic improvements committed since v3 (not simulator-tested at snapshot)

- cda3499, 0efed29: added robot0_top, robot1_top, shirt_top, shirt_front45 screenshots and optional --save-failure. Original wrist-relative side/front/oblique views remain. Non-success terminal states saved without settling to slot_failure.npz; Python errors may not reach serializer.
- 9b95acc: robot markers now one grid cell (pure visualization).
- 3a731d1, 17eebc4: garment cameras use live simulator cloth vertices for human-only debug centering; approximate mesh/PCA direction, not guaranteed exact hem side. No dependence on policy detecting shirt. No privileged info passed to policy.
- 99e5fe1, 507b68b: preserve source camera/pixel through support filter, retain latest per-cell/per-camera source records for TTL, annotate magenta pixels in exact cached source RGB at replan. Report caps detailed rows at 300 per event, counts cover all. Latest collision frames exported alongside map snapshots. Does NOT yet fix the head mask.
- Be aware extra render products and logging may add overhead; check new harness actually works before interpreting controller failure.

## 8. Running experiments and reviewing artifacts

Lee uses Ubuntu desktop with local Docker/Isaac GPU; ordinary ChatGPT edits GitHub and receives outputs, cannot execute local simulator. Approx 10–12x wall time vs simulated time in recent trials (v3 ~673 wall seconds). Do not run GUI and GPU evaluation concurrently (official policy guide). Local Codex optional; if used, bound scope/trials/usage and stop conditions, do not assume unlimited credits.

Run from repository root:
```bash
git switch dual-tabletop-pickup
git pull origin dual-tabletop-pickup
PARAMS=$(python3 -c 'import json; d=json.load(open("output/dev_calibration/head_camera.json")); print(json.dumps(d,separators=(",",":")))')
./run.sh python /project/dev_tools/stage_runner.py \
  --controller /project/participant/dual_tabletop_navigation.py \
  --output /output/experiments/dual_tabletop_navigation_v4 \
  --params "$PARAMS" --seeds 47 --repeats 1 --steps 5000 \
  --settle-steps 20 --debug-views --debug-size 512 --log-every 20 \
  --save-success --save-failure
```
V4 may already be running/completed; use a new output directory for any repeat. Actual argparse flag is --seeds (plural); mutually exclusive with --slot. Restore for stage-specific tests by replacing --seeds 47 with --slot /output/experiments/<run>/trial_0000/slot_stage.npz (or slot_failure.npz for inspection/recovery experiments). Harness uses official serializer and passes only public obs to controller. Controller interface: make_controller(params), reset(), status(obs), __call__(obs), diagnostics(obs); optional save_debug_map(obs,path).

Artifacts: report.json, trace.jsonl, initial.npz/final.npz (public observations), per-camera PPMs, debug_views/ with phase transition/end images and occupancy maps; settled.npz/slot_stage.npz on validated success, slot_failure.npz on saved terminal failure. Source commit may appear null inside Docker; controller SHA256 is logged. Inspect exact files locally.

Fresh manual GUI:
```bash
STRETCH4_STATE_DIR=/output/manual_dual_pickup_47 HUMAN_SPAWN_SEED=47 ./run.sh gui
```
Prior working GUI restore pattern (manual F4 slot):
```bash
STRETCH4_STATE_DIR=/output/manual_dressing_47 STRETCH4_LOAD_SLOT=F4 HUMAN_SPAWN_SEED=47 ./run.sh gui
```
For a failure checkpoint, use trial folder as STATE_DIR and slot name failure if GUI loader accepts arbitrary names; verify actual loader source before promising this exact restore behavior. Do not overwrite manual slots. Developer inspection helper dev_tools/inspect_scene.py can restore checkpoint using DressingEnv(initial_slot=...) and read human-only scene bounds. Other offline helpers: inspect_local_occupancy.py, inspect_swept_envelope.py. Those target earlier suspended grasp reports; adapt to current data as needed.

## 9. Handoff checklist

Read AGENTS.md. Check the latest Git state and v4 outcome. Do not rehash old suspended seam debugging or invent a new mapping architecture. Identify the blocking sensor return, fix a verified cause, then get both robots to the table and grasp. Preserve useful checkpoints. Keep Lee informed of actual results, uncertainties and decisions; challenge each other's ideas when appropriate.

Update this file after meaningful experimental results, not every small edit.
