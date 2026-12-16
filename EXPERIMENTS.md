# Controller index · Operation Floof

Use [PIPELINE.md](PIPELINE.md) for stage order and [DEV_STATE.md](DEV_STATE.md) for the next test. This inventory covers the Python modules under `participant/`. Follow the links to inspect or reuse code.

**Active** identifies selected entry points, including experimental stages. **Supporting** modules provide inherited behavior or utilities. **Alternative** identifies comparison paths. **Superseded** identifies historical routes kept for reproduction. These labels describe each file’s role in the selected strategy. They do not authorize deletion or certify performance.

## Where to start

- For an uninterrupted run, inspect `STAGES` in [policy.py](participant/policy.py).
- For a checkpoint comparison, inspect `STAGES` in [dressing_batch.py](dev_tools/dressing_batch.py). Its `lift` raises central fabric after regrasp. Cloud `lift` picks the shirt up from the table and `central_lift` relieves tension.
- For close approach and obstruction replanning, see [HumanApproach](participant/human_approach.py) and the [offline arrival tests](dev_tools/test_blocked_arrival.py). Resume from the turn milestone.
- For the final partner regrasp, start with [central_hem_overarm.py](participant/central_hem_overarm.py). The direct approach remains its parent class.
- For older trial results and commands, search [the archive](DEV_HISTORY.md) for “Floof V9”, “Additional central lift probe” or “Central hem overarm V2”.

## Inventory

| Role | Purpose | Modules |
|---|---|---|
| Active | Shared cloud stages | [dual_tabletop_navigation.py](participant/dual_tabletop_navigation.py) · [dual_tabletop_pregrasp.py](participant/dual_tabletop_pregrasp.py) · [tabletop_first_grasp.py](participant/tabletop_first_grasp.py) · [tabletop_second_grasp.py](participant/tabletop_second_grasp.py) · [tabletop_bilateral_lift.py](participant/tabletop_bilateral_lift.py) · [formation_turn.py](participant/formation_turn.py) · [human_approach.py](participant/human_approach.py) · [dressing_alignment.py](participant/dressing_alignment.py) · [opening_roll.py](participant/opening_roll.py) |
| Active | Cloud entry and dressing sequence | [policy.py](participant/policy.py) · [dressing_pipeline.py](participant/dressing_pipeline.py) |
| Alternative | Former widening endpoint and parent of insertion | [insertion_widen.py](participant/insertion_widen.py) |
| Active | Shared dressing controllers after roll | [contact_tolerant_insertion.py](participant/contact_tolerant_insertion.py) · [operation_floof_alternating.py](participant/operation_floof_alternating.py) · [rear_navigation_only.py](participant/rear_navigation_only.py) · [rear_lower_center_grasp_only.py](participant/rear_lower_center_grasp_only.py) · [central_lift_probe.py](participant/central_lift_probe.py) |
| Active | Integrated final partner regrasp awaiting simulation | [central_hem_overarm.py](participant/central_hem_overarm.py) |
| Supporting | Same-episode localization and recovery of hand references | [dressing_hand_probe.py](participant/dressing_hand_probe.py) · [human_localization.py](participant/human_localization.py) · [human_memory.py](participant/human_memory.py) · [hand_localization.py](participant/hand_localization.py) |
| Supporting | Mapping, alignment and collision checks | [alignment_planner.py](participant/alignment_planner.py) · [approach_mapping.py](participant/approach_mapping.py) · [dressing_collision.py](participant/dressing_collision.py) · [navigation_telemetry.py](participant/navigation_telemetry.py) · [occupancy_nav.py](participant/occupancy_nav.py) · [robot_mask_model.py](participant/robot_mask_model.py) |
| Supporting | Hem perception, contact and insertion geometry | [entry_geometry.py](participant/entry_geometry.py) · [garment_contact.py](participant/garment_contact.py) · [garment_opening.py](participant/garment_opening.py) · [hem_perception.py](participant/hem_perception.py) · [insertion_alignment.py](participant/insertion_alignment.py) · [perception.py](participant/perception.py) |
| Supporting | Insertion inheritance and height control | [clearance_insertion.py](participant/clearance_insertion.py) · [simple_insertion.py](participant/simple_insertion.py) · [manual_height_insertion.py](participant/manual_height_insertion.py) · [manual_insertion_probe.py](participant/manual_insertion_probe.py) · [bilateral_insertion.py](participant/bilateral_insertion.py) |
| Supporting | Floof V9 ancestors | [operation_floof_direct_strafe.py](participant/operation_floof_direct_strafe.py) · [operation_floof_strafe.py](participant/operation_floof_strafe.py) · [operation_floof_yaw.py](participant/operation_floof_yaw.py) · [operation_floof.py](participant/operation_floof.py) |
| Supporting | Front staging and regrasp ancestors | [rear_collar_footprint.py](participant/rear_collar_footprint.py) · [rear_collar_navigation.py](participant/rear_collar_navigation.py) · [rear_collar_lift.py](participant/rear_collar_lift.py) · [rear_lower_center_grasp.py](participant/rear_lower_center_grasp.py) · [hem_regrasp_lift.py](participant/hem_regrasp_lift.py) · [central_hem_regrasp.py](participant/central_hem_regrasp.py) |
| Supporting | Shared control, geometry and pickup routines | [controller.py](participant/controller.py) · [geometry.py](participant/geometry.py) · [pickup_policy.py](participant/pickup_policy.py) · [rolling_pickup.py](participant/rolling_pickup.py) |
| Alternative | Optional contact after cloud widening | [contact_advance.py](participant/contact_advance.py) |
| Alternative | Other traversal and insertion trials | [operation_floof_scoop.py](participant/operation_floof_scoop.py) · [operation_floof_separation.py](participant/operation_floof_separation.py) · [operation_floof_timed_strafe.py](participant/operation_floof_timed_strafe.py) · [retract_roll_advance.py](participant/retract_roll_advance.py) |
| Alternative | Diagnostic and earlier placement probes | [diagnostic_policy.py](participant/diagnostic_policy.py) · [pregrasp_probe.py](participant/pregrasp_probe.py) · [rear_neckline_grasp.py](participant/rear_neckline_grasp.py) |
| Superseded | Forward pulling and retry trials | [elevated_forward_probe.py](participant/elevated_forward_probe.py) · [forward_lower_retry.py](participant/forward_lower_retry.py) · [forward_lower_retry_v2.py](participant/forward_lower_retry_v2.py) |
| Superseded | Earlier navigation and pickup routes | [navigation_policy.py](participant/navigation_policy.py) · [seam_navigation.py](participant/seam_navigation.py) · [seam_pregrasp.py](participant/seam_pregrasp.py) · [hover_policy.py](participant/hover_policy.py) · [pickup_pipeline.py](participant/pickup_pipeline.py) · [bilateral_grasp.py](participant/bilateral_grasp.py) · [grasp_retention.py](participant/grasp_retention.py) · [horizontal_pickup.py](participant/horizontal_pickup.py) · [horizontal_retention.py](participant/horizontal_retention.py) · [suspended_grasp.py](participant/suspended_grasp.py) |
| Superseded | Earlier garment handling and transport | [hem_alignment.py](participant/hem_alignment.py) · [level_expand.py](participant/level_expand.py) · [prepare_garment.py](participant/prepare_garment.py) · [rotate_garment.py](participant/rotate_garment.py) · [translate_garment.py](participant/translate_garment.py) · [transport_rotate.py](participant/transport_rotate.py) |

### One-shot fabric alignment test

[FabricEntry](dev_tools/fabric_entry.py) extends ContactTolerantInsertion for a [roll checkpoint replay](dev_tools/run_fabric_entry.py) only. See [protocol](PIPELINE.md#optional-fabric-depth-experiment). Offline checks run with `python3 dev_tools/test_fabric_entry.py`.

[Left-first probe](dev_tools/left_first.py) is an optional [roll replay](PIPELINE.md#left-first-insertion-probe) only. Run `python3 dev_tools/test_left_first.py` for offline kinematic checks.

[Wrist retention test](dev_tools/wrist_retention.py) reuses ContactTolerantInsertion and RearNecklineGrasp in an isolated [roll replay](PIPELINE.md#wrist-retention-replay). Offline checks run with `python3 dev_tools/test_wrist_retention.py`.

The [forearm comparison](PIPELINE.md#forearm-retention-comparison) uses the same launcher with `--forearm`. Omitting it preserves the 14 cm wrist target and one-second observation.

[Partner relief replay](PIPELINE.md#partner-relief-replay) adds right-side catch-up and inward motion before release. The wrist and forearm baselines remain selectable.

[Partner recovery](PIPELINE.md#partner-forward-veto-recovery) resumes the wrist probe directly from a partner forward veto or a blocked inward command. It does not rerun left insertion or apply to post-release checkpoints.

Seed 172 V5 (`0b9e6fc`) resumed the forward veto at step 38 of V4. Catch-up completed at replay step 125. The inward command was vetoed at step 203 with both grips closed. Span grew from 52.3 to 53.0 cm. V6 produced a left-only open command on the sixth call with the final V5 observation held constant. Physical release and retention remain unverified.

[Right entry after collar lift](PIPELINE.md#right-entry-after-collar-lift) uses [right_entry.py](dev_tools/right_entry.py) with the completed wrist experiment. V6 seed 172 (79dfb86) showed opposing fabric at the left hand center across all 72 open-gripper observations and a 17.65 cm collar lift. Coverage weakened at the end. Threading remains unverified. Run offline tests with `cd dev_tools && python3 -m unittest test_right_entry test_wrist_retention`.

V7 seed 172 (dcfaa94) stopped on a predicted front fingertip collision at step 17. Camera 4 had observed one nonpersistent point at step 13. V8 logs lift_recovery and retries from the same V6 slot. An offline kinematic test injected this veto through step 33, resumed at 36 and completed motion. The test assumed no further sightings and omitted scene and fabric dynamics. Isaac replay pending.

V8 seed 172 (56f8df9) raised the grip 20.95 cm, moved the right grip 5.06 cm forward and stopped on front drift. No veto or lift recovery. Left-hand center coverage became unknown. [V9 probes](PIPELINE.md#paired-traversal-and-other-seeds) use [sequential_entry.py](dev_tools/sequential_entry.py) from roll and [right_entry.py](dev_tools/right_entry.py) for paired traversal. Run `cd dev_tools && python3 -m unittest test_dressing_probes test_right_entry test_wrist_retention`. A kinematic test from final V8 poses reached 5.75 cm per grip with no scene points or cloth dynamics. Isaac pending.

V10 (01eae98) paired traversal from V8 stopped at step 115 with 36.94 and 37.14 mm of grip advance. V11 removes intermediate settling requirements. The offline motion check from V8 poses reached 149.2 mm per grip with no scene obstacles or simulated cloth. Run the same --traverse command in DEV_STATE.md and inspect both arms at each 3 cm view. Isaac pending.

V11 (680ab38) completed the paired probe in 266 steps without a collision veto. At step 140 both grips had advanced over 147 mm. The 149 mm endpoint fired at 256. Subsequent [probe contact handling](dev_tools/probe_contact.py) is covered by test_probe_contact.py. Run `cd dev_tools && python3 -m unittest test_probe_contact test_dressing_probes test_right_entry test_wrist_retention`.

[V12 side regrasp](dev_tools/side_regrasp.py) runs from a paired traversal checkpoint via [--overarm](PIPELINE.md#side-regrasp). With V11 joint poses and synthetic upper fabric, a fingertip overlap on descent exposed the need to screen target geometry. The revised offline replay reached closure with 17.4 cm inward shift. No scene observations or cloth physics in that check. Run `cd dev_tools && python3 -m unittest test_side_regrasp test_probe_contact test_dressing_probes test_right_entry test_wrist_retention`. Isaac pending.

V12 (6a7b4db) completed closure in 421 steps. V13 [shoulder_feed.py](dev_tools/shoulder_feed.py) uses [--feed](PIPELINE.md#coordinated-shoulder-feed). Offline V12 pose replay with empty scene geometry reached 14.75 cm per grip, retaining the 6.32 cm longitudinal offset. Run `python3 dev_tools/test_shoulder_feed.py`. Inspect the feed subfolder after Isaac replay.

V14 · [sequential_entry.py](dev_tools/sequential_entry.py) adds [left wrist recovery](PIPELINE.md#left-wrist-recovery) from roll before the first release. Run `python3 dev_tools/run_dressing_probes.py --seeds 49 52`. Compare entry_checks and pre/post views. Offline evidence only pending Isaac.
