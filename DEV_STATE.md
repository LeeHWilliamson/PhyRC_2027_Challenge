# DEV_STATE.md — PhyRC Stage 1 sprint

**Snapshot:** 2026-12-13, early afternoon Central time, after reviewing dual tabletop navigation v4.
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
| v4 | 1226 steps, 61.30 sim s, 793.17 wall s; robot 1 positioned (2.42 cm, 0.0176 deg); robot 0 stopped 0.643 m from goal; failure checkpoint saved | Same failure reproduced. All 8 blocking depth samples from robot 1 head camera (4), fresh at step 1226; annotated pixels on robot 0 upper assembly. Cross-observation established. |

V1 offline script dev_tools/inspect_dual_navigation.py reconstructs map from saved PPM and final.npz. Its original model reflects v1; do not assume it exactly reproduces later versions. PPM markers can obscure cells.

Changes through v3:
- ac580f0: fresh map at allocation, obstacle TTL 20 steps (~1 sim second), refresh every 10 steps, keep accumulated seen mask. Temporary unseen real obstacles can expire; don't equate unknown with safe.
- 622f131: reuse supported 3D depth filtering (3 samples in neighboring 5 cm voxels) and wrist mask, retain elevated obstacles for navigation, segment/corner checks and waypoint validation, detailed collision coordinates. Existing geometric mask approximates base radius 0.30 m below 0.32 m height, column radius 0.18 m from 0.32 to 1.65 m, arm/gripper capsules. This is imperfect and may not cover head.

## 6. Immediate blocker — cross-observation of robot 0

V3 robot 0 at [-1.788751, -0.661674] m, target waypoint [-1.802180, -0.687427] m. Robot 1 already parked facing robot 0's destination. Active robot yaw error ~95.6 degrees. Replan failed at step 1225, start raw=false, inflated=true, partner=false. Blocking raw cell centers [-1.652180, -0.537427], [-1.652180, -0.487427], age 0. Seven supporting world-space points:

    [-1.629674, -0.544176, 1.568286]
    [-1.631645, -0.522533, 1.568368]
    [-1.628775, -0.538039, 1.551260]
    [-1.633407, -0.514737, 1.551310]
    [-1.628644, -0.552224, 1.533903]
    [-1.628273, -0.531587, 1.533984]
    [-1.637063, -0.505741, 1.533917]

Head optical origin calibration height ~1.562 m. V4 reproduces the failure essentially exactly and establishes the source:
- Active robot 0 at [-1.788625, -0.661658] m; same waypoint and raw contributor cells as v3. Start raw=false, inflated=true, partner=false.
- All 8 supported points came from camera 4 (robot 1 head), age 0 at step 1226. No contributions from camera 3. Pixels u=249–255, v=0–6. Annotated screenshot highlights visible robot 0 upper assembly at top-right of robot 1 image. This is cross-observation leaking past robot masking, not a stale hit or isolated pixel.
- Robot 0 base-frame XYZ range: x=-0.1615 to -0.1092 m, y=0.1306 to 0.1444 m, z=1.5388 to 1.5734 m. Horizontal radius ~0.1803–0.2076 m (all outside 0.18 m column mask). World z=1.5339–1.5684 m. The exact head/upper assembly component boundary still needs verification from published geometry.
- Report: output/experiments/dual_tabletop_navigation_v4/trial_0000/report.json, history replan at step 1226, obstacle_source_samples. Exact source frame overlay: debug_views/final_occupancy_obstacle_step1226_head1.ppm. Report confirms failure_checkpoint_saved=true; slot_failure.npz available for inspection.
- No policy correction has been committed after v4. The diagnostics worked. Do not spend another simulator run merely confirming the same source.

Next actions:
1. Inspect published robot upper assembly geometry and derive a targeted head self-mask in robot base coordinates. Use the measured ranges above to validate. Prefer a small height-limited geometric mask over increasing the entire column radius or ignoring all high obstacles. Verify actual geometry and projection; don't use privileged scene data to generate action targets.
2. Apply the mask consistently to both robots and both cameras, retain explicit partner exclusion, and do not erase unrelated environmental points. Consider stale robot-derived cells only if subsequent evidence warrants it. No navigation redesign or arbitrary inflation adjustment required for this specific failure.
3. Use saved RGB-D for offline validation before another expensive run where feasible. Confirm the fix removes the offending points while retaining genuine tables/obstacles. Then rerun same seed, verify both poses, and test other seeds. Avoid multiple speculative changes at once.
4. Implement cooperative tabletop grasp from successful navigation checkpoint. First close at table height, retract slightly, update second target, close second, coordinated lift. Verify actual grip retention and opening, not merely commanded closure.
5. Integrate existing expansion/transport/rotation, develop dressing/threading, test end-to-end and package. Time-box stage investigations to preserve time for dressing.

## 7. Diagnostic improvements committed since v3

- cda3499, 0efed29: added robot0_top, robot1_top, shirt_top, shirt_front45 screenshots and optional --save-failure. Original wrist-relative side/front/oblique views remain. Non-success terminal states saved without settling to slot_failure.npz; Python errors may not reach serializer.
- 9b95acc: robot markers now one grid cell (pure visualization).
- 3a731d1, 17eebc4: garment cameras use live simulator cloth vertices for human-only debug centering; approximate mesh/PCA direction, not guaranteed exact hem side. No dependence on policy detecting shirt. No privileged info passed to policy.
- 99e5fe1, 507b68b: preserve source camera/pixel through support filter, retain latest per-cell/per-camera source records for TTL, annotate magenta pixels in exact cached source RGB at replan. Report caps detailed rows at 300 per event, counts cover all. Latest collision frames exported alongside map snapshots. Does NOT yet fix the head mask.
- V4 completed with camera attribution, annotated source pixels and failure serialization working; report confirms failure_checkpoint_saved=true. Lee supplied annotated camera 4 screenshot. Not every added camera angle or GUI restoration has been independently checked. Wall time increased from ~673 s to ~793 s; extra diagnostics/rendering may contribute.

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
V4 is complete. For a repeat after a targeted fix, use a new output directory (e.g. dual_tabletop_navigation_v5). Actual argparse flag is --seeds (plural); mutually exclusive with --slot. Restore for stage-specific tests by replacing --seeds 47 with --slot /output/experiments/<run>/trial_0000/slot_stage.npz (or slot_failure.npz for inspection/recovery experiments). Harness uses official serializer and passes only public obs to controller. Controller interface: make_controller(params), reset(), status(obs), __call__(obs), diagnostics(obs); optional save_debug_map(obs,path).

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

Read AGENTS.md. Check the latest Git state and the confirmed v4 findings above. Do not rehash old suspended seam debugging or invent a new mapping architecture. Identify the blocking sensor return, fix a verified cause, then get both robots to the table and grasp. Preserve useful checkpoints. Keep Lee informed of actual results, uncertainties and decisions; challenge each other's ideas when appropriate.

Update this file after meaningful experimental results, not every small edit.


## 10. Update after v5 — current next action (supersedes v4-only next steps above)

- Head mask implemented and static mesh audit confirmed upper assembly coverage: head radius 0.211446 m, z=1.499225..1.599205 m. Mask remains radius .24, z=1.48..1.65. Base housing/wheels maximum radius ~.214785 m; tightened base mask radius .24, upper z .24, column lower z .24. Planner inflation .26 and partner exclusion .52 unchanged.
- V5 seed 47 failed at step 975 (48.75 sim s, 629.70 wall s), robot 1 final approach, ~.151 m from goal, no completed robots. All four fresh blocking points came from robot 0 head (camera 3), pixels u=0/3, v=177/180. Robot 1 local positions:
  [0.1852992,-0.0119628,0.2910976], [0.1988680,0.0004829,0.2750669],
  [0.1826840,-0.0253684,0.2678917], [0.1958028,-0.0125763,0.2509890].
  They fall outside tightened base and column masks. Screenshot suggests moving wrist assembly, exact component not verified. Do not simply raise base cylinder or reduce collision clearance. Saved final.npz and report.json in output/experiments/dual_tabletop_navigation_v5/trial_0000.
- Passive telemetry committed after v5 launch: trajectories, stall classes, approximate observed clearance history; not yet validated in Isaac. Telemetry arm/head clearance currently uses old approximate envelopes, NOT the new articulated link boxes.
- New architecture: participant/robot_mask_model.py computes link-local box transforms from public measured 13-joint positions using exported static USD joint frames, validates grasp and fingertip public observations (2.5 cm / 5 deg tolerance), applies boxes for both robots before depth obstacle support filtering. Static base/mast/head masks retained. Moving boxes use .025 m default padding. New mask enabled in dual tabletop navigation only; older stages remain legacy until validated. Partner exclusion remains base-only and local sweep checker still approximate; no claim of articulated robot-robot collision certification.
- Export dev_tools/export_robot_mask_model.py from published robot asset only; no live scene. Runtime model path mandatory for dual controller. Model SHA and public anchor errors in diagnostics. Export/actual FK not executed yet; static joint graph and actual runtime conventions must pass offline checks before v6. No privileged shirt/human/chair data in policy. Do not use report or snapshots as runtime inputs.
- Run offline synthetic and actual v5 regression first:
  ```bash
  git pull origin dual-tabletop-pickup
  python3 dev_tools/test_robot_mask_model.py
  ./run.sh python /project/dev_tools/export_robot_mask_model.py
  V5=output/experiments/dual_tabletop_navigation_v5/trial_0000
  python3 dev_tools/validate_robot_mask_model.py \
    --model output/dev_calibration/robot_mask_model.json \
    --snapshot "$V5/initial.npz" "$V5/final.npz" \
    --failure-report "$V5/report.json" --expect-all-filtered \
    --output output/dev_calibration/robot_mask_validation_v5.json
  ```
  Stop if exporter, anchor validation, or four-point regression fails. Share errors/model/validation report. If passes, fresh seed 47 v6:
  ```bash
  PARAMS=$(python3 -c 'import json; d=json.load(open("output/dev_calibration/head_camera.json")); d["robot_mask_model_path"]="/output/dev_calibration/robot_mask_model.json"; print(json.dumps(d,separators=(",",":")))')
  ./run.sh python /project/dev_tools/stage_runner.py \
    --controller /project/participant/dual_tabletop_navigation.py \
    --output /output/experiments/dual_tabletop_navigation_v6 \
    --params "$PARAMS" --seeds 47 --repeats 1 --steps 5000 \
    --settle-steps 20 --debug-views --debug-size 512 --log-every 20 \
    --save-success --save-failure
  ```
- Once bilateral navigation succeeds, validate on varied seeds, then cooperative tabletop acquisition. Include exported constant robot-only model and provenance in eventual submission packaging; no runtime USD dependency or development report dependency.

### Runtime validation refinement
Strict initial/offline anchor validation remains (2.5 cm, 5 deg). During dual navigation, FK is checked each policy tick and reused for any map refresh in that tick. Isolated fingertip deviations are warning-only; measured fingertip origin offsets >5 mm and <=5 cm translate only the corresponding fingertip link box when the grasp anchor is valid. Orientation and finger-body geometry remain FK approximations; larger offsets are logged, not corrected. A grasp anchor disagreement pauses both robots with zero commands, skips occupancy updates and phase progression, resumes with a fresh map when valid, and fails after 40 consecutive held ticks (2 simulated seconds). Existing guards remain. Report includes warning counts, latest component errors, hold events and duration. These thresholds are provisional, not validated under garment loading. Only dual navigation uses this runtime behavior; manipulation integration remains future work. Synthetic regression expanded; local execution still required. Existing exporter, offline v5 validator and v6 commands are unchanged.


## 11. V6 navigation success; G1 open pregrasp (current next action)

V5 offline regression passed: published model 22 moving boxes, 25 mm padding; all four wrist-associated obstacle points rejected (legacy 0/4). Initial/final public grasp/fingertip position errors <0.4 micrometre; orientation <0.00003 deg. Model SHA256 5aa0588c5b6d54c314a23d291b406676f049d321e4bc3a349aa10a6f63fa49b1.

Seed 47 v6 SUCCESS, both positioned and settled; 1664 ticks / 83.2 simulated seconds / 1076.17 wall seconds. Zero replans, stall events, runtime geometry warnings or holds. Final position errors r0 2.47 cm, r1 2.58 cm; yaw errors 0.031 and 0.023 deg. Success checkpoint output/experiments/dual_tabletop_navigation_v6/trial_0000/slot_stage.npz. Deliberate base lateral offset compensates for off-center grippers. Freeze navigation for now; Lee explicitly chose manipulation development rather than additional seed trials. Generalization remains untested.

New participant/dual_tabletop_pregrasp.py (G1 only): restore the v6 checkpoint in development; reestimate hem and nearby blue surface using both public head RGB-D cameras, assign closest opposing endpoints, sequentially raise/roll/align/extend/hover robot 1 then robot 0, both open. Uses measured fingertips for feedback, articulated unpadded finger mesh box lower bounds for approximate clearance, and supported nonfabric depth plus short predictive moving-box checks. Default hover is 9 cm above estimated cloth surface at lowest finger box bound; 4.5 cm hem inset/inward offset inherited from navigation. No grasp, descent to contact, or lift of fabric. Runtime FK discrepancy is warning-only here; no automatic pause/termination on mismatch alone. Physical clearance/travel guards and convergence limits remain. Sweep is approximate, not complete collision detection; partner guard base-only. Code committed but not executed locally. Do not use checkpoint contents, report, seed or privileged geometry as policy inputs. Next G2: first acquisition using vertical fingers, approach from near edge, close during insertion, slight retract while cloth remains table-supported; reobserve second target for G3, then G4 cooperative lift.

```bash
git pull origin dual-tabletop-pickup
PARAMS=$(python3 -c 'import json; d=json.load(open("output/dev_calibration/head_camera.json")); d["robot_mask_model_path"]="/output/dev_calibration/robot_mask_model.json"; print(json.dumps(d,separators=(",",":")))')
./run.sh python /project/dev_tools/stage_runner.py \
  --slot /output/experiments/dual_tabletop_navigation_v6/trial_0000/slot_stage.npz \
  --controller /project/participant/dual_tabletop_pregrasp.py \
  --output /output/experiments/dual_tabletop_pregrasp_v1 \
  --params "$PARAMS" --repeats 1 --steps 3200 \
  --settle-steps 20 --debug-views --debug-size 512 --log-every 20 \
  --save-success --save-failure
```


## 12. G1 success; G2 first supported grasp

G1 succeeded from v6 seed-47 checkpoint (runner report seed field 0 is restore default, not new layout): 563 ticks, 28.15 sim s, 371.94 wall s, settled success. Both grippers open and vertical, r0/r1 target XY errors 9.24/4.41 mm, estimated lower finger clearances 88.23/88.28 mm, commanded arm extension .3918/.4538 m. No FK warnings or sweep rejections. Local fabric height difference ~19.8 mm appears plausible from Lee's visual inspection. Cumulative navigation + G1 111.35 sim seconds. Checkpoint output/experiments/dual_tabletop_pregrasp_v1/trial_0000/slot_stage.npz. Offline overlay tool dev_tools/overlay_grasp_targets.py projects targets and measured tip midpoints into saved head images.

G2 controller participant/tabletop_first_grasp.py reestimates hem and insertion edge from public observations, retracts robot 1 to 25 mm before edge, descends with lower finger mesh clearance and compliance feedback, advances to roughly original hover extension while commanding closure after measured insertion, holds, raises 35 mm and retracts 35 mm to test local retention while shirt remains mostly supported. Robot 0 stays open and stationary. FK disagreements logged, not terminal on their own. Nonfinger predictive sweep checks retained; intended finger contact during descent/insertion exempt from that approximate check. Visual success proxy requires elevated blue points near gripper and remaining low fabric; not attachment or true support proof. Inspect screenshots, false-positive/negative possible. Thresholds provisional; no local execution yet. No changes to successful G1 or navigation.

```bash
git pull origin dual-tabletop-pickup
PARAMS=$(python3 -c 'import json; d=json.load(open("output/dev_calibration/head_camera.json")); d["robot_mask_model_path"]="/output/dev_calibration/robot_mask_model.json"; print(json.dumps(d,separators=(",",":")))')
./run.sh python /project/dev_tools/stage_runner.py \
  --slot /output/experiments/dual_tabletop_pregrasp_v1/trial_0000/slot_stage.npz \
  --controller /project/participant/tabletop_first_grasp.py \
  --output /output/experiments/tabletop_first_grasp_v1 \
  --params "$PARAMS" --repeats 1 --steps 2200 \
  --settle-steps 20 --debug-views --debug-size 512 --log-every 10 \
  --save-success --save-failure
```


### G2 v1–v4 development
Observed v1 failed visual retention after completing all motion (262 ticks). Lower mesh was 3.9 mm above estimated cloth at insertion; likely missed fabric. v2 independent support estimate 0.57254 m vs cloth 0.59067 m, 829/833 points supported plane. v2 failed before closure at 206 ticks: 12 mm seek allowance exhausted, near-table finger deflection ~4.5 mm but lift lag only ~0.8 mm. v3 accepts sustained 2 mm open-finger gap reduction within 2 mm of table as alternate probable contact; v3 outcome not supplied. v4 full lower-finger unpadded projected envelope retraction, expanded lateral cloth corridor, verified achieved clearance; closure travel compensated for added retraction to preserve edge-relative timing. Remove fixed incremental seek allowance, retain local lift/workspace and queued lag bounds, progress-based stall and bounded unloading/reobservation recovery (2), one extra 20 mm retention probe. Inconclusive retention labeled uncertain but runner terminal failure, not success. Hard stability and observed non-contact sweep guards retained. Recovery and envelope code untested locally; AABB projections conservative. No privileged inputs. Offline audit dev_tools/inspect_grasp_clearance.py uses initial/final public snapshots and recorded observed edge only for diagnosis, not policy. Exact old envelope clearance pending Lee's offline execution.

Run offline:
```bash
git pull origin dual-tabletop-pickup
python3 -m py_compile participant/tabletop_first_grasp.py dev_tools/inspect_grasp_clearance.py
python3 dev_tools/inspect_grasp_clearance.py output/experiments/tabletop_first_grasp_v2/trial_0000
```
Then use section 12 stage_runner command with output /output/experiments/tabletop_first_grasp_v4. Preserve earlier runs.


### G2 v5–v7: diagnose cup clearance and probable contact
v4 completed all motions but no visual retention (380 ticks/19 sim s). Retraction envelope predicted 23.3 mm edge clearance, contact declared at 2.9 mm gap reduction and 1.63 mm box clearance, but lower finger rose ~5.7 mm during insertion before closure. v5 synchronized public RGB-D diagnostic overlays via stage_runner --contact-diagnostics; v6 same policy with GUI via ./run.sh python-gui /project/dev_tools/watch_stage.py (not stage_runner directly). Lee observed lower tip barely cleared garment and protruding cup still overlapped it. Static geometry audit lists finger body, fingertip and aruco fingertip per side, no separately named cup. Prior precision envelope omitted aruco fingertip; now includes it, plus corresponding diagnostic overlay and intentional finger-contact sweep exemption. Full fingertip visual box was already included, but cannot independently certify cup identity/coverage from bounding-box metadata. V7 increases default edge gap from 25 to 55 mm and sustained open fingertip gap reduction from 2 to 15 mm. The 2 mm table proximity gate on finger-gap evidence is removed; slow seek still starts near estimated table, lift compliance alternative and penetration/recovery guards remain. Progress includes increasing gap reduction. Closure travel compensates for added retraction to preserve estimated edge-relative closure location; final extension unchanged. Finger joint angles and gripper target logged. All new thresholds provisional and untested. Run section 12 command using python-gui /project/dev_tools/watch_stage.py, output /output/experiments/tabletop_first_grasp_v7, and add --contact-diagnostics. Watch actual cup clearance, table contact, and insertion. Do not overwrite prior runs.


### G2 v8: hybrid box/mesh geometry, no safety threshold changes
V7 failed at 212 ticks (10.6 sim s), retraction achieved 53.22 mm estimated clearance and Lee reported good positioning. Three descents interrupted by the existing -12 mm box penetration guard; near-zero displacement at estimated table crossing, onset of displacement near guard. Do not relax termination settings yet. Exporter now retains existing visual AABBs and adds authored moving robot mesh vertices/topology with visibility and enabled mesh CollisionAPI flags/approximation tokens. These are authored mesh inputs, not cooked PhysX shapes; analytic primitives and runtime collision changes are not exported. G2 uses visible authored finger/fingertip/ArUco vertices for lowest world Z and forward/lateral extrema; old box model remains supported for navigation/G1 and broad-phase sweeps, but G2 requires new mesh-enabled export. No narrow-phase collision implementation yet. No change to 55 mm gap, 15 mm deflection, -12 mm descent guard, -15 mm insertion guard, lag/timeout/recovery settings. Mesh-derived retraction/closure distances can change because extrema are tighter; verify against GUI. Overlay records both box and mesh lowest points. Offline dev_tools/inspect_finger_mesh.py compares both representations on saved public snapshots and validates mesh extrema inside old visual envelopes. Export to NEW file with ./run.sh python /project/dev_tools/export_robot_mask_model.py --output /output/dev_calibration/robot_mesh_model.json ; use that file in G2 params. Audit v7 initial/final before running v8. Export/runtime not locally tested by assistant.


### G2 v8 confirmed success; G3 v1 next
V8 observed success at 316 ticks / 15.8 sim s, settled success and saved checkpoint output/experiments/tabletop_first_grasp_v8/trial_0000/slot_stage.npz. Mesh clearance at contact -1.674 mm, at closure -1.673 mm; gap reduction 15.97 mm, retracted clearance 53.23 mm, closure after 88.19 mm insertion, final 136.92 mm insertion. No recovery, FK warnings or sweep rejection. Lee visually confirmed grasp. Offline v7 audit showed ~10.34 mm downward and ~4.85 mm forward box overestimates; authored visual/collision fingertip lowest extrema differ ~0.12 mm at both snapshots. V8 G2 baseline controller SHA256 26855e1aec55abb4687fb130c3225199bd006c4cc037b20eda62ddb1622563d4. Lee suggested retracting farther after grip to remove bunching, but agreed to defer until G3 evidence; preserve 35 mm pull.
G3 participant/tabletop_second_grasp.py subclasses FirstGrasp. G2 factored acquisition initialization and partner-intent/target checks, retaining its default robot assignment and mechanics. G3 identifies exactly one closed holder from public intent and uses the other robot. Holds existing holder targets, estimates supported fabric height from lower quartile of visible blue cloud, chooses a confident freshly observed hem endpoint far from holder with local blue support, >=18 cm separation, <=75 mm lateral correction and predicted arm extension .10-.52 m. Raises/aligns/extends/hovers the already rolled open gripper, reobserves target (fail if >25 mm shift), then reuses G2 mesh-based contact acquisition unchanged. First holder checked for target/pose drift and local elevated cloth; abort after 20 consecutive missing proxy frames. Final success requires both local visual proxies and both closure intents. Adds conservative partner moving-link world AABB overlap checks at current/half/full short horizon, because grid removes both robots; 5 mm margin, not exact collision or full swept volume. No G4 coordinated lift yet. All G3 target and holder thresholds provisional; no local simulation or offline execution yet. Confident planar hem estimate may fail with displaced/folded cloth, holder visual proxy may be occluded, fixed facing direction/local workspace may not suffice, conservative overlap may reject feasible motion. Diagnose rather than weaken safeguards blindly.
Run from v8 slot using python-gui /project/dev_tools/watch_stage.py, controller /project/participant/tabletop_second_grasp.py, output /output/experiments/tabletop_second_grasp_v1, same robot_mesh_model.json params, repeats 1, steps 2200, settle-steps 20, debug views/contact diagnostics, save success and failure. No re-export needed.


### G3 v1 observed success; G4 v1 implemented
G3 v1 succeeded first try (358 ticks / 17.9 sim s, settled success), checkpoint output/experiments/tabletop_second_grasp_v1/trial_0000/slot_stage.npz. Realignment 87 ticks / 4.35 s; 53.32 mm estimated retraction clearance, 37.29 mm gap reduction, +11.79 mm estimated table clearance at contact and +14.91 mm at closure. No geometry warnings or environmental sweep rejection. Final grasp span ~43.55 cm, vertical difference ~10.1 mm. Lee observed cup still slightly overlapping rounded/folded garment boundary during descent; probable fabric contact rather than confirmed table contact. Manual GUI stress test confirmed useful strong bilateral grasp and visible bottom aperture after suspension. Deferred improvements: separate conservative swept-footprint descent boundary from insertion/closure edge, and longer G2 post-grasp retract. Preserve G2/G3 working controllers.
New participant/tabletop_bilateral_lift.py: G4a lift both by shared ramp at 25 mm/s preserving initial XY and relative height. Infer tabletop from supported nonfabric public depth near initial cloth footprint. Default .42 m lift, additional .04 m increments if clearance unconfirmed, bounded .55 m. Visible clearance proxy: >=100 blue depth points, 2nd percentile >=40 mm above estimated support, <=2% low points, visible hanging depth >=150 mm, local >=8 near-gripper points on each side. Not proof of whole garment clearance. G4b raise lower gripper only at 15 mm/s, equalize heights, preserve initial XY. G4c optional small symmetric base translations along measured grasp axis, fixed arms/wrists, +30 mm TOTAL span at 8 mm/s; g4_expand_enabled=false skips it, g4_expand_m sets increment. Final 3 s stable hold, actual span error <8 mm, height difference <20 mm, visual retention and clearance. Monitor closure, gap changes, lift tracking, differential height, base travel/tilt/yaw/separation, arm/wrist target drift. Public supported obstacle points with source camera/pixels, articulated short-horizon box sweeps for environment and partner. No direct force measurement; lag/gap/visual signals are proxies. No cloth swept-volume or exact aperture analysis. Conservative guards, visibility, tabletop estimation and workspace remain provisional; not executed locally by assistant. No changes to earlier acquisition parameters. Run from G3 original checkpoint, not manually manipulated state, using python-gui /project/dev_tools/watch_stage.py --controller /project/participant/tabletop_bilateral_lift.py --output /output/experiments/tabletop_bilateral_lift_v1 --repeats 1 --steps 1800 --settle-steps 20 --debug-views --debug-size 512 --log-every 10 --save-success --save-failure, same mesh model/camera params. No --contact-diagnostics needed for G4. Once successful, implement bounded multi-seed sequential navigation/G1/G2/G3/G4 experiment.


### G4 v1 success; v2 removes inappropriate span convergence gate during leveling
Observed G4 v1 settled success, 868 ticks/43.4 sim s, 623.97 wall s. Lift 345 ticks/17.25 s; level 371 ticks/18.55 s; expand 92 ticks/4.6 s; hold 60 ticks/3 s. At step 380 height difference already 0.70 mm, but precise 8 mm span convergence gate was inappropriate because XY commands are disabled during leveling. Final span .46478 m vs initial .43425 m, height difference .524 mm, visible clearance .07064 m, zero FK warnings or sweep rejections. Lee visually confirmed successful suspension. V2 commit c325f4570d03d957eb82e81d7e56662de667e832: strict 8 mm span check applies only to expansion and subsequent hold/settled success when expansion enabled. Individual 25 mm XY tolerance, independent hard span guard, retention/clearance, height, base stability, collision and tracking checks unchanged. No expansion means final hold also uses non-strict span criterion because no XY control is active. Log measured leveled span and height difference. Same lift and expansion commands/parameters; no G1-G3 changes. V2 untested in Isaac; run one headless trial from original G3 checkpoint with stage_runner.py, output tabletop_bilateral_lift_v2, otherwise v1 flags/params unchanged. Compare level phase duration before multi-seed batch.


## 13. G5/G6 autonomous withdrawal and turnaround (v1, untested)
Lee chose to prioritize dressing feasibility before overnight acquisition generalization. No formation compaction or arm retraction; allow garment/table overlap (Lee's direct simulator observations suggest negligible snag risk). Preserve G1–G4 and prior transport controllers. New participant/formation_turn.py adapts the measured-grasp and simultaneous base-yaw feedback from RotateGarment/TranslateGarment. Plans a fixed-height, fixed-arm/wrist bilateral formation using supported public head RGB-D nonfabric points, static published robot FK boxes, conservative static base/column/head envelopes. 5 cm center grid, Dijkstra fixed-orientation translation with no diagonal corner cutting, unknown base-track coverage penalized, search radius 2.5 m. Rasterize forbidden center cells for each robot component against depth at overlapping heights; test both rotation signs at <=5-degree angular samples with interpolation padding. Default task is 180-degree formation turn, not perception-derived shirt-front orientation. Select reachable feasible turnaround minimizing weighted travel cost plus optional distance toward a coarse head RGB-D skin-colour cluster if coherent (unverified heuristic, may be absent/wrong; not used for contact targets or hard constraints). No compaction, no mandatory human-side restriction, no human approach or garment aperture estimation. No cloth collision envelope; target fabric may cross tables, robots may not. Initial blocked conservative envelope causes explicit failure, no clearing occupied starting cell. Rotation map conservative axis-aligned boxes may reject feasible maneuvers; unseen obstacles remain unknown, not proven clear. Persist supported obstacle samples by 25 mm voxel/camera during rollout; live checks measured robot envelopes against observed points and partner boxes at current/half/full 150 ms horizon, provenance recorded; stop on obstruction, no automatic replanning yet. Static scene assumption; stale self-mask errors can persist. Hold both grasps, track shared reference only while both robots keep up, monitor vision, gap, lift lag, span, base stability, tracking. Nominal translation .07 m/s and rotation 3.75 deg/s. Final 3 s hold. Configuration map: red = forbidden translation center, green = rotation feasible in either direction before reachability/radius filtering, cyan = planned route, yellow = turn center, white = actual/start center, pink = optional human hint. These are formation-center cells, not ordinary occupancy. New dev_tools/test_formation_turn.py synthetic rasterization/height/rotation/connectivity tests, not executed by assistant. Run tests and py_compile locally before simulator. Run GUI watch_stage.py from confirmed G4 v1 slot (or v2 only if settled success is verified), controller /project/participant/formation_turn.py, output /output/experiments/formation_turn_v1, same mesh/camera params plus turn_angle_deg=180, repeats 1, steps 3600, settle-steps 20, debug-views, debug-size 512, log-every 20, save-success and failure. First question: can we plan and execute a collision-free withdrawal/turn on seed 47? Actual shirt-facing direction and multi-seed performance remain unverified.

### G4 v2 confirmed by Lee
Lee reports G4 v2 succeeded and saved 18 simulation seconds relative to v1 (approximately 25.4 s total, 41.5% reduction; exact report not yet reviewed). Prefer output/experiments/tabletop_bilateral_lift_v2/trial_0000/slot_stage.npz for G5/G6 v1.

### Formation turn v1 initial failure; v2 targeted fabric boundary correction
Five original synthetic tests passed on Lee's machine. V1 failed at step 0 on G4 v2 checkpoint: conservative initial envelope, reported robot 1 grasp_center_link, camera 4 pixel (138,105), point (-.950488,-1.289846,1.111972), zero FK warnings. Lee's marked RGB image shows likely blue/gold cloth boundary near gripper; RGB/depth values not yet checked. V2 opts into transport-only full-resolution fabric mask expansion within Euclidean 2 pixels of original confident blue/gold valid-depth seeds, optical depth difference <=25 mm, no chained expansion, no image wrap, invalid depth not expanded. Grid optional callback defaults to original behavior for all prior stages; no collision margin, planner, or action changes. Added per-camera counts of newly excluded sampled boundary pixels and four synthetic tests. Offline audit original failed initial.npz before fresh simulation: compare confident and expanded masks at camera 4 pixel (138,105), then run controller.status on same public snapshot if usable. V2 untested by assistant; depth-consistent neighboring nonfabric could also be excluded, and genuine obstacles or additional misclassified pixels can remain. No starting collision exemption. Retry same G4 v2 slot, output formation_turn_v2 only if offline diagnosis supports correction.

### Formation turn v2 partial success; v3 temporal obstacle memory
V2 completed all six autonomous translation waypoints (702 ticks/35.1 s, net 1.60 m), then failed at tick 1082 (54.1 sim s), measured rotation 66.63 deg vs reference 71.25 deg, center error ~0.97 mm, span .45664 vs initial .46513 m, zero FK warnings. Single wrist_roll_link sweep hit robot 0, camera 3 pixel (132,111), world (-1.698333,-.268620,1.072312), last seen step 525 (27.85 s old). Likely stale carried garment/robot artifact, not proven. V3 introduces ObstacleMemory keyed by 25 mm world voxel and camera: unconfirmed samples expire after 20 ticks, promote only >=4 distinct observation steps spanning >=20 ticks and camera displacement >=8 cm or yaw change >=8 deg; duplicate same-step refresh does not increment support. Confirmed points remain persistent (static environment assumption), initial planning still uses all fresh supported points. On live sweep obstruction refresh current frame; confirmed/current/partner collisions remain hard stops, only wholly unconfirmed non-current evidence may wait with zero actions and frozen reference for bounded expiry (25 ticks). No color threshold or motion parameter changes. Diagnostics retain source RGB, first/last step, count, age, persistence and recheck events. Potential false promotion, voxel-boundary fragmentation and unobserved obstacle expiry remain limitations; no full free-space ray clearing or replanning. Five new synthetic memory tests, 14 total; assistant has not executed tests or sim. Run headless stage_runner.py same G4 v2 checkpoint/params/flags as formation v2, output formation_turn_v3. Compare turnaround location, rotation, memory counts and collision provenance.

### G5/G6 v3 success; G7a offline localization
Lee confirmed successful settled formation_turn_v3, 1743 ticks/87.15 sim s, 1117.29 wall s, 6 waypoints, final rotation 179.679 deg, span .465472 m, final center error ~.31 mm, no collision rechecks/FK warnings. Preserve this working controller and /output/experiments/formation_turn_v3/trial_0000/slot_stage.npz. Only one layout validated. G7a: Lee supplied head/wrist views, human visible side-on in one robot's cameras, partially occluded by partner and garment; striped clothing visible. Added participant/human_localization.py and dev_tools/inspect_human_localization.py for offline public head RGB-D only, using existing depth-aware fabric mask and robot FK exclusion, warm-color seed voxel clusters and nearby upper-body candidate neighborhoods. No action commands or hidden human geometry. Thresholds provisional; warm chair/background may produce candidates, nearby regions not true segmentation, no anatomy or orientation inferred. Use formation_turn_v3/trial_0000/final.npz, public calibration and robot model, output output/experiments/human_localization_v1. Inspect report.json and head_3_candidates.png/head_4_candidates.png before approach implementation. PLY for optional visualization. Code not executed by assistant.

### G7 localization v2 and observation approach v1
On G6 v3 final public snapshot, single human candidate in camera 4 (18 skin seeds, 528 nearby points), provisional head (-.04992,.37410,1.07737), estimated forward yaw -90.979 deg. Visually coherent but one view only, not confirmed anatomy. Separate earlier snapshot with human head out of view had 1 skin seed, no candidate; known detector limitation. G7 approach implemented in participant/human_approach.py, reuses FormationTurn translation/hold and collision memory without changing G6. Requires unique provisional orientation, caches static head/forward, chooses reachable observation waypoint ~1.15 m forward of estimated head (increased if observed blue cloth radius requires it), protects cloth center from entering .70 m + max(.25, observed radius) disk plus grid/control margins. Fixed initial span orientation and height; no rotation or contact targets. Rechecks localization every 40 steps, stops on conflicting unique provisional estimates (>25 cm or >35 deg); missing estimates retained as diagnostic. Provisional buffers are not collision guarantees, especially with occlusions; no automatic replan. Stage_runner new optional --snapshot-every 40 writes public NPZs under observations/ every 2 sim s, defaults off. New synthetic test_human_approach.py, not executed by assistant. First offline initialize on G6 v3 settled.npz then headless/GUI same G6 v3 slot, --controller /project/participant/human_approach.py --output /output/experiments/human_approach_v1 --steps 2400 --snapshot-every 40 --settle-steps 20 --debug-views --debug-size 512 --log-every 40 --save-success --save-failure. Review route and no-contact observation goal, final report and snapshots before threading.

### G7 v1 offline failure; v2 grasp-anchored garment extent
G6 settled public snapshot localized human provisionally at yaw -95.461 deg, head XY (-.04562,.37440), but G7 v1 failed before planning due to raw blue radius 1.5788 m. Robot 0 P98 .4022/P99 .4392/max 1.521 m; robot 1 P98 .5125/P99 1.5405/max 1.5788 m. V2 uses multi-source flood fill from existing measured grasp neighborhoods (.12 m XY, .10 m Z), exact 3D Euclidean edges <=45 mm across spatial hash buckets, both head blue clouds fused. Requires >=100 retained points and >=8 near each grasp; logs raw radius, retained radius and counts. No change to clearance, motion or previous stages. Disconnected visible garment fragments may be excluded under occlusion and connected false blue points can survive; observed extent is not full physical extent. Three new synthetic tests (five total in test_human_approach.py); unexecuted by assistant. Retry offline initialize on same settled.npz; if running, inspect route then run G7 as before with fresh output human_approach_v2 and snapshot-every 40.

### G7 v2 partial success; v3 shaded fabric and depth contradiction clearing
V2 passed offline initialization (1408/1903 blue points retained, radius .294 m). Actual run stopped tick 792 / 39.6 s, 551.93 wall s, seven of ten waypoints completed, ~.217 m from goal, grasp separation drift .13 mm. Single persistent obstacle robot 1 column, camera 3 (135,117), world (-1.22658,-.59601,.90545), first 440 last 485, RGB (1,0,8), age 307 ticks. Step 480 public snapshot inspection identified deeply shaded shirt at nearby projected pixel; exact step 485 not available. Human estimate provisional 19/20 checks; no localization conflict stop. V3 adds participant/approach_mapping.py only enabled by HumanApproach: preserve existing 2px boundary mask, grow dark blue-biased valid pixels up to 8 four-connected steps from confident blue/gold, <=18 mm neighbor optical depth difference and <=40 mm original-seed depth difference. Persistent map rows may be removed after three distinct consecutive refreshes with a valid full 3x3 depth patch >75 mm behind reprojected point in either public head; current supported occupancy in adjacent 25 mm voxels vetoes removal, occlusion/invalid/out-of-view resets evidence. No age-only deletion or changes to motion/clearance/G6. Log depth_cleared_obstacles and first 100 depth_clear_events. These thresholds are provisional; dark neutral fabric may remain, nearby blue-biased nonfabric may be excluded, and depth clearing is not proof of entire voxel free space. Five synthetic mapping tests added, not executed by assistant. Run py_compile and test_approach_mapping.py plus existing test_human_approach.py; offline initialize same G6 settled snapshot, then same G6 v3 slot with fresh output human_approach_v3. Keep periodic public snapshots. Compare failure provenance and clearing events before further changes.

### G7 v3 confirmed success; G8a offline hand localization
G7 v3 success and settled success, checkpoint saved at /output/experiments/human_approach_v3/trial_0000/slot_stage.npz. 967 ticks / 48.35 sim s / 629.72 wall s, 10 waypoints, final center error .081 mm, span .466860 m vs .466476 initial, tracking 1.409/1.534 mm, no collision rechecks or FK warnings. Depth clearing removed 42 persistent entries including camera 3 pixel (135,117) last seen 485, world (-1.22854,-.59621,.90950) at step 655, within 4.5 mm of prior failure point. Human detection provisional for steps 0..720, absent from 760 onward; cached static reference used. Lee supplied all five final public camera images plus debug overhead: hands near opposite head image edges, garment opening partially collapsed, ~19 deg transverse misalignment. Agreed to keep seam grasps and empirically attempt insertion after hand localization/alignment; no elaborate aperture model before first attempt. G8a added participant/hand_localization.py and dev_tools/inspect_hands.py, offline same-episode public head RGB-D. Recompute coarse reference from G7 initial.npz, search raised forward bilateral regions in full nonrobot/nonfabric cloud, pale warm skin clusters with proximal arm support, fuse by side/world proximity across distinct snapshot IDs; require >=3 frames, <=55 mm spread, reject competing clusters and implausible span/height differences. Surface proxies not verified fingertips/joints; thresholds provisional; near-edge or pale skin may be missed. Four synthetic tests in dev_tools/test_hand_localization.py, not executed by assistant. Run inspector --trial output/experiments/human_approach_v3/trial_0000 --calibration output/dev_calibration/head_camera.json --model output/dev_calibration/robot_mesh_model.json --output output/experiments/hand_localization_v1. Inspect compact stdout and annotated camera images before designing alignment controller. No new motion or simulator run, no private geometry or evaluator input.
