# Operation Floof · selected dressing strategy

**Carry the shirt to the person, align the gold hem around the hands, advance each side in turn, then transfer support to a robot in front.** The working hypothesis from manual trials is that the hands can spread pliable fabric if the seam extends above and below each hand center. Some stagger may be acceptable. Measure actual entry on both sides.

[Current results and next test](DEV_STATE.md) · [Controller index](EXPERIMENTS.md) · [Historical experiments](DEV_HISTORY.md)

## Which path runs?

| Entry point | After alignment and wrist roll | Endpoint |
|---|---|---|
| [Default policy](participant/policy.py) via [cloud.sh](dev_tools/cloud.sh) or the policy loader | [Floof](participant/dressing_pipeline.py) runs on live observations from insertion through partner regrasp | `unverified` after the overarm closure and hold. Pulling and finishing remain open. |
| [Dressing batch](dev_tools/dressing_batch.py) | Restores between individual stages for comparisons | Stops after central lift. |
| Diagnostic alternatives | `widen_only: true` selects the former [widen](participant/insertion_widen.py) endpoint. `contact_probe: true` adds the [straight contact probe](participant/contact_advance.py) there. | Neither variant runs Floof. |

**After roll, insertion handles its own lateral clearance.** No separate widening step runs on the default path. The controller uses the hand report collected during this approach.

### Normal run and resume

From the checkout on an idle simulator host, run `bash dev_tools/cloud.sh run 52` for a fresh trial. To start at insertion, set `slot` to the existing `checkpoints/roll/slot_roll.npz` path under `output/` and run `bash dev_tools/cloud.sh resume "$slot"`. Keep the adjacent `state.json`. Older standard milestones through roll can resume if the remaining stages match the former path ending in widen. A final widened snapshot cannot be used as a roll milestone.

The cloud helper saves additional milestones after `insertion`, `inchworm`, `front`, `regrasp` and `central_lift`. The released robot ID travels with the checkpoint starting at inchworm. The runner saves the final unverified state as `slot_unverified.npz`. Look for `motion_complete` events with release, measured lift and closure evidence. A rejected handoff stops the run with a reason. Hand threading and garment retention still need visual review.

## Shared stages

The integrated policy runs stages in order, waits 20 neutral ticks after each shared success and rechecks the measured state. Front staging also settles for 20 ticks. The other Floof stages handle their own holds and transfer control on the observation that passes their motion checks. The dressing batch can replay the last two shared stages from saved states.

| Stage and implementation | What allows progress | What to inspect next |
|---|---|---|
| [Navigation](participant/dual_tabletop_navigation.py) | Both robots reach their assigned sides of the tabletop hem. | Check that remembered obstacles prevent the repeated table stall on 55. |
| [Pregrasp](participant/dual_tabletop_pregrasp.py) | Bring rolled grippers to hover. Bounded alignment warnings can permit an attempt. | Compare final hover error with the observed grasp. |
| [First grasp](participant/tabletop_first_grasp.py) | Acquire one side and check raised fabric after a small probe. | Inspect retention while the other robot moves. |
| [Second grasp](participant/tabletop_second_grasp.py) | Close on the opposite side. With both closed, uncertain retention can pass with a warning. | Look for slipping during lift on 51 and 57. |
| [Lift](participant/tabletop_bilateral_lift.py) | Raise, level and stabilize the shirt. After 20 frames of lost clearance during expansion or hold, pause horizontal motion and raise both grips in up to 4 cm increments within the lift limit. | After 6 cm rise, 20 consecutive misses on one side stop the trial. Distinguish slipping from occlusion. |
| [Turn](participant/formation_turn.py) | Move both robots into the transport orientation while monitoring the formation. | Inspect rejected sweeps and proximity to the human. |
| [Approach](participant/human_approach.py) | Start with the head-based route. Once near the person, target 42.5 cm in front of the measured hand midpoint if there is room. Stop and replan up to twice on predicted external obstructions. | Inspect observation_reference, planned_forward_distance_m, approach_replans and blocked_arrival. Check both hands against the views. |
| [Alignment](participant/dressing_alignment.py) | Orient the visible rim parallel to the hand line, centered at mean hand height and 22 cm outward. Final center error must be below 10 cm. | On rejection inspect planned yaw, height and translation against 30°, 10 cm and 65 cm limits. |
| [Roll](participant/opening_roll.py) | Rotate both wrists toward the person in 15° increments up to the shared available rotation, then hold. | Reobserve fabric at each hand. Wrist rotation alone cannot establish an open passage. |

## Selected dressing stages

1. **[Insert past the hands](participant/contact_tolerant_insertion.py).** Check the visible seam at both hand centers, adjust height and allow bounded outward corrections. The [height controller](participant/manual_height_insertion.py) requires four consecutive centered, settled checks. Advance by the measured gap plus 8 cm, bounded to 5–40 cm. Inspect which hand entered first and whether the other caught on fabric.
2. **[Alternate and release](participant/operation_floof_alternating.py) — Floof V9.** One robot strafes for a second while the other stays neutral. Measure each gripper's advance. When both latest turns gain less than 2.5 cm each, release the side with less progress. The other pulls for two seconds, then settles. Verify the release trigger and inspect sleeve progress. A traversal timeout alone cannot authorize the next stage.
3. **[Stage in front](participant/rear_navigation_only.py).** The released robot becomes the helper. Reposition, face the person and prepare the wrist. Stop before selecting fabric. Check the helper's reach and the remaining grip.
4. **[Regrasp lower central fabric](participant/rear_lower_center_grasp_only.py).** The helper closes near the lower center of the visible panel and lifts about 18 cm. The handoff requires closed intent and more than 5 cm lift. Confirm that the shirt follows the helper.
5. **[Relieve tension](participant/central_lift_probe.py).** The helper lifts an additional 30 cm by default. The partner stays neutral. The handoff requires more than 5 cm measured lift. Inspect fabric relaxation and hand retention. This simulator probe lacks a software collision veto.
6. **[Regrasp over the forearm](participant/central_hem_overarm.py). The robot that released first now holds the central fabric aloft. Its partner releases, retracts and approaches central gold fabric from above. The requested crossing height is 15 cm above the highest of the initial grasp, target and hand midpoint. Check achieved height, final target error and retention for both release orders. The standalone probe defaults to robot 0 as support unless `lift_robot` is supplied.
7. **Finish dressing — open work.** Verify sleeve placement, guide the garment over the head, lower and release. No integrated controller or verified score for these steps is recorded here.

## Running the dressing batch

Use a prepared simulator checkout. Put only equivalent simulator slots in one directory under `output/`. The runner scans every top-level `.npz`. Keep observation snapshots such as `final.npz` elsewhere.

| Saved after | First stage to execute |
|---|---|
| Approach | `--start alignment` |
| Alignment | `--start roll` |
| Roll | `--start insertion` |

For `case.npz`, supply an optional `case.hands.json` containing the same episode's provisional hand report. Without one, the [stationary probe](participant/dressing_hand_probe.py) tries to recover both hands. Occlusion may prevent a reliable estimate. Use the prepared head calibration and robot mesh model under `output/dev_calibration/`.

Preview one approach slot from the repository root, using an unused output directory.

```bash
python3 dev_tools/dressing_batch.py --input output/floof_inputs \
  --output output/experiments/floof_check_01 --start alignment --dry-run
```

Review the printed slots and stages. Removing `--dry-run` runs the simulator and requires an idle project. The default budget is seven wall hours with a 30-minute per-stage limit. Use `--hours` to bound a shorter experiment.

Inspect `summary.json`, the case logs and each stage's `trial_0000/report.json`. Alignment, roll and front staging require settled success and `slot_stage.npz`. Insertion, inchworm, regrasp and lift expect `slot_unverified.npz` plus the applicable checks above. A completed batch can contain rejected handoffs. A restored motion, an uninterrupted run and an evaluator score answer different questions. Keep private cloth diagnostics strictly for human review.

## Optional fabric depth experiment

From a roll milestone run `python3 dev_tools/run_fabric_entry.py "$slot"` for one insertion only. The launcher reads the adjacent hand reference. Three fresh pre-entry observations compare the lower and upper visible gold bands at each hand along the common insertion axis. Both bands must consistently differ by more than 1 cm in the same direction. When both hands are straddled and the measured gaps are at least 8 cm, the farther side may advance up to 2 cm per adjustment, twice at most, with no reversal. These experimental limits bound the test. Normal sweep, height and clearance checks run again. See `diagnostics.fabric_depth_checks` for signed side 0 minus side 1 differences, selected robot and measured travel. A skipped correction falls back to ordinary insertion. Inspect both hands visually at hold. Integrated policy unchanged.

## Left-first insertion probe

Use `python3 dev_tools/run_fabric_entry.py --left-first "$slot"` with a roll milestone. This alternative uses the original preparation without the common-axis correction. Both robots approach to about 6 cm short of the estimated hand plane using grasp midpoint travel. The person's left side leads by up to 10 cm. Inspect the inspect_right view for actual engagement. Three stable right rim center estimates can command up to 2 cm vertical correction on that side. The right side catches up and both finish the remaining 4 cm together. Travel triggers the pause even if threading failed. Inspect diagnostics.sequential, entry_history and the debug views. No release or traversal.

## Wrist retention replay

Run `python3 dev_tools/run_fabric_entry.py --wrist-test "$slot"` with a roll milestone. Normal two-robot preparation ends at advance. Only the person's left-side robot receives commands thereafter. It advances its grasp toward a plane 14 cm past the estimated hand center (rough experimental proxy), settles, releases and waits one second after open intent. It then uses RearNecklineGrasp for front staging, visible collar candidate selection and a requested 18 cm lift, ending after the existing hold. A failed approach to the wrist or rejected release prevents the handoff. No visible collar candidate ends the probe without a lift.

Compare before_release, after_release, collar_nav_retract, collar_lift and final debug views. Check diagnostics.wrist_test, achieved_lift_m and closure_error_m. A reached grasp position, a visible opening candidate and a commanded lift cannot certify wrist retention or a collar grasp. The final checkpoint is for development only.

### Forearm retention comparison

Add `--forearm` to `--wrist-test` from roll or run `python3 dev_tools/run_fabric_entry.py --resume-wrist --forearm "$slot"` from the original pre-release wrist travel stall with its adjacent report. The target is 30 cm of gripper depth from the public hand midpoint along the hand-frame forward axis. The same 1 cm approach tolerance applies. Record actual depth at release. Observe for 60 ticks after open intent with neutral commands. Inspect the half-second after_release views, diagnostics.wrist_test.release_samples and collar_nav_retract at three seconds. Compare the one-second view with the shallow trial before attributing differences to depth. The partner, collision checks and 18 cm collar lift are unchanged.

### Partner relief replay

Use `--partner-relief` with `--resume-wrist` or `--wrist-test` instead of `--forearm`. After the original 14 cm approach, both grips remain closed. Track the left grasp at its settled position. Move the right grasp forward by up to 35 cm aiming for 1.5 cm behind the left, then inward by 2 cm. Actual motion depends on measured position, settling and collision checks. On normal inward completion require reduced grasp span before releasing the left side. A blocked inward command triggers the stationary fallback below. Wait three seconds before front repositioning and the 18 cm collar lift. Compare the before_release, partner_forward, partner_inward, release and half-second observation views. See diagnostics.wrist_test.spacing_log and events for separation and travel. Reduced separation is a proxy for slack. It cannot establish tension or threading. The stationary drift statistic covers the initial left-only motion in this mode.

### Partner forward veto recovery

Use `--resume-partner --hand-coverage` with the pre-release partner forward failure slot and adjacent report. It restores the same episode's hand reference and recomputes goals from live grasps. Both grips stay closed. After three settled and clear checks, screen the remaining forward sweep straight and then at 2, 4 and 5 cm outward offsets relative to the starting lane. Move outward first if needed, then advance at up to 4 cm/s and return to the original lane plus 2 cm inward before release. Live motion checks remain active. The recovery stops after 20 blocked ticks or 300 ticks per slowed phase. Inspect diagnostics.wrist_test.recovery_log for vetoes and lane decisions. Span change on restart is relative to the restored position.

### Blocked inward motion

If a commanded inward move fails its sweep after catch-up, brake both bases and skip further translation. The same --resume-partner option accepts a pre-release inward veto checkpoint with a matching final command veto in its report. It starts directly at partner_settle. Require both closed grips, positive left depth, clear measured and stationary sweeps and five consecutive settled ticks within 40 ticks. Release only the left grip even if span increased. Inspect the release event for fallback=inward_veto and signed span_reduction_m relative to the start of catch-up. Keep the three-second observation and collar sequence unchanged.

### Right entry after collar lift

Use `--right-entry --hand-coverage` with the wrist probe's slot_unverified.npz and adjacent report. Both grips stay closed. Raise the front grip up to 22 cm in increments of at most 5 cm at 8 cm/s. Aim for 1 cm above the higher estimated hand top using the coarse 3.5 cm vertical radius. This targets the fingertip midpoint. Fabric clearance can differ. Hold the front robot stationary, then move the right grip toward the seated person in 2 cm increments at up to 3 cm/s. Stop at 14 cm past the hand plane or 6 cm of additional advance, whichever comes first. Check the incremental views, coverage and final hold for left retention and right entry. A lift command veto pauses both robots. Refresh the map each tick and require three consecutive settled frames with clear stationary and half-speed command sweeps. Allow 30 paused ticks per lift increment. Keep the remainder of the lift at half speed after recovery. Measured motion and right advance vetoes still terminate the probe. Completion reports unverified. This probe is separate from the continuous policy.

### Paired traversal and other seeds

[Probe launcher](dev_tools/run_dressing_probes.py) runs two separate development experiments. The default policy and dressing_batch.py remain unchanged.

* Use --traverse with a completed right-entry slot or the late V8 advance slot in DEV_STATE.md. Hold both grips and existing lift targets. Advance each grip toward the person along the observed hand frame continuously for 15 cm at up to 3 cm/s. Slow the leader. Trigger views as the trailing grip crosses 3, 6, 9 and 12 cm without stopping. Once both grips reach 15 cm within 1 mm, stop and observe without chasing recoil. Report partial motion if a base travels 18 cm before the grips reach the goal. The 550-tick total budget remains active. No automatic release or head maneuver.
* Use --list for roll slots under output with matching digests and hand references. --others selects the newest valid roll per seed except 172. --seeds 193 9750 selects explicit seeds if present. Add --dry-run to preview. Each run uses its own reference. The sequence runs continuously from roll through left insertion, partner catch-up, release, collar regrasp and lift, then right entry. It stops before paired traversal. Two consecutive matching stops end the batch. Check results.json in the printed output directory and view each trial separately.

Stop review: live collision sweeps, grip intent, FK and measurement checks stay active. In continuous entry, use observed approach and catch-up distances instead of clipping the left approach and right catch-up to the former fixed travel budgets. Record grip separation even when it increases. Retain the settled release checks. In right entry record front base drift, and end a moving base's 7 cm excursion as partial motion with observation. A stalled controller, loss of collar height or unsafe motion still stops the experiment. Motion completion remains unverified. Inspect both wrists and yellow hem progression in the saved views. Camera occlusion alone cannot establish retention.

### Simulation probe contact handling

For live left advance and partner relief in sequential_entry, and lift, right advance and traversal in right_entry, log predicted scene hits on the four finger and fingertip links in the local dressing region. Use the estimated hand span plus 15 cm per side, forward range −15 to 35 cm, vertical range −27 to 13 cm relative to the hand midpoint. These are experimental bounds. Preserve the existing rules for prospective planning, preparation, collar navigation and regrasp. Inter-robot geometry, rigid links outside the fingers and out-of-region scene evidence remain checked. After a prediction, compare net commanded travel with measured grip displacement over 20 consecutive control ticks. Stop both robots if a grip makes under 2 mm projected progress for at least 10 mm commanded. This stall heuristic cannot measure interaction force. Inspect distal_samples, distal_sample_count, insertion_contact and blocked_motion. The submission controller is unchanged.

### Side regrasp

Use `dev_tools/run_dressing_probes.py --overarm` on a completed paired slot and adjacent report. The isolated side_regrasp probe attempts up to 6 cm additional coordinated travel, bounded by estimated hand and head geometry. A blocked forward command can transition to settling only if measured motion and the stationary pose pass checks. Keep the front grip. Release the side grip, observe three seconds, retract 16 cm when available, raise, level the wrist and reach across. Keep the side heading and limit commanded inward base repositioning to 18 cm from release. Check the underside against estimated hand height during crossing and retain live obstacle sweeps. The contact monitor includes extension motion.

Rank observed upper blue or gold RGB-D patches using centrality, local surface orientation, height, reach and separation. Reject overlapping gripper geometry before descent. Reobserve near the target, close and hold. No pull. Inspect target camera pixels, min_overhead_margin_m, side_offset_m, closure_error_m and the saved views. An unverified endpoint records closure intent, never a confirmed fabric grasp.

### Coordinated shoulder feed

Use --feed with the completed side regrasp slot and matching report. Both robots translate along the same observed hand-frame direction with unchanged grip, lift and wrist targets. Match incremental progress so neither grasp is deliberately pulled past the other. Stop on reversal of their measured longitudinal order. Advance at up to 2 cm/s through 5 cm and hold for one second for visual comparison. Once settled, automatically continue at up to 3 cm/s through 10 cm and stop near 15 cm total, capped 18 cm short of the estimated head plane. This buffer is a geometric estimate. The controller cannot certify retained fabric. No head pass, release, or independent side pull.

### Left wrist recovery

V14 applies only to sequential_entry from roll. Run `python3 dev_tools/run_dressing_probes.py --seeds 49 52`. Freeze the public hand fit at startup. Independently sample the same public RGB-D sectors as the passive logger. Before opening, require three consistent votes among the last five without a contradictory vote. Top and bottom fabric in the same hand or 5 cm wrist section permits release but does not prove threading. A directional miss requires sampled free space in the missing central sector at both sections, no fabric on that side and fabric on the opposite side.

Keep both grips closed. Once per run, ambiguous evidence allows a 1 cm left lift and fresh observations. For a directional miss translate both grips back until the left grip is approximately 8 cm ahead of the hand plane, adjust the left lift by 4 cm toward the missing side and return both to the measured release XY positions. These are experimental offsets. Reassess from fresh samples. Unresolved cases end at wrist_hold_unverified with partial_motion, excluded from traversal. Inspect entry_checks, hand_coverage.jsonl and views. No change to submission policy.
