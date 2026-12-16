# Current handoff · 15 December 2026

**Use [Operation Floof](PIPELINE.md) for dressing.** Work on `dual-tabletop-pickup`. The last pre-integration revision was `1d00933`. [Controller index](EXPERIMENTS.md) · [Archived development notes](DEV_HISTORY.md)

## Current priorities · final sprint

Single-hand aperture entry (dev only): seed 52 aperture sweep V2 completed 428 ticks, final visible quarter-width heights 5.13/11.17 cm, grip span 40.48 cm. Images suggest useful relaxation but not proven free aperture. Run `python3 dev_tools/run_aperture_entry.py output/experiments/aperture_probe_1797407501706560359/trial_0000/slot_unverified.npz` with adjacent report. Reobserve target +1 quarter-width pocket, translate both bases/lifts together, stage 6 cm distal, advance in 5 cm segments at 3 cm/s toward 8 cm proximal to hand center, hold 2 s. No release; formation drift, wrist, retention and existing collision guards binding. Saves sample checkpoints and views, report aperture_entry_samples and passive coverage. Quarter-section center is a heuristic not verified free space; no integrated change, syntax and Isaac pending.

Aperture shape sweep V2 (development only): `python3 dev_tools/run_aperture_probe.py "$slot"` from roll and adjacent state.json; seed 52 V1 stopped at baseline because visible rim missed +1 hand by 3.92 cm. V2 ranks visible envelope heights at 25% and 75% of current hem width, independent of hand alignment. Hand-relative metrics and coverage remain diagnostic only; missing measurements are skipped in ranking, not a sweep stop. No insertion or release. Existing grip, collision, settling and motion limits retained. Restore best slack, stagger by opposite-side withdrawal, test weaker-side wrist offsets. `report.json`, `probe_samples/`, `debug_views/`. No certified aperture or threading; syntax/Isaac validation pending; integrated policy unchanged.

VM V4: V3 patch selection rejected all candidates on prospective partner overlap. Resume its failed open-side endpoint with `python3 dev_tools/run_lower_side_pull.py --reposition "$slot"`. Advance only side base up to 8 cm at 2 cm/s, within original release-relative travel limits, settle and retry fresh patch selection. Preserve collar hold and existing overlap margins. Report overlap_components and overlap_examples (first conflicting side component and partner boxes), reposition_progress_m and patch_selection. Isaac and syntax validation pending; no integrated policy change.

VM V3: V2 released and retracted side robot but found no patch at tick 151. Lower patch selector now allows local Z down to −16 cm, normal vertical component >.15, and soft preference for 5 cm drop. Existing reach/occlusion/overlap checks remain. From original V2 failure slot with adjacent report and public initial/final snapshots: `python3 dev_tools/run_lower_side_pull.py --resume "$slot"`. Requires collar closed, side open, supported collar, level wrist and clear restored pose. Alternatively rerun from feed endpoint without --resume. Inspect patch_selection counts and closure before pull. Isaac pending.

VM late-stage experiment (separate from insertion work): seed 172 shoulder feed V1 advanced grips 14.57/14.83 cm with no collision rejections. Visual fabric advancement, threading still unverified. From its completed feed endpoint run `python3 dev_tools/run_lower_side_pull.py "$slot"` to keep collar support and select a visible reachable patch at least 2.5 cm below the previous side grip, preferring 5 cm drop and proximity to visible gold. Existing transfer checks retained. Inspect closure and retention before `python3 dev_tools/run_lower_side_pull.py --pull "$slot"` from the new regrasp endpoint. Side grip leads 5 cm, pauses for inspection, then both move toward the person up to another 5 cm at 2 cm/s, with head buffer and base travel bounds. Gold proximity is not hem identification; no verified grip or threading. New isolated controllers, no integrated policy changes; Isaac pending.

V14 next test (dev only) · `python3 dev_tools/run_dressing_probes.py --seeds 49 52` from roll. [Left wrist recovery](PIPELINE.md#left-wrist-recovery) uses public camera coverage before release. Archived samples flag 49 and 52 low and allow 48 and 53 through. These are replay decisions only. Inspect entry_checks and views before and after retry. Isaac pending.

Separate entry-verification probe (development only): `python3 dev_tools/run_raise_probe.py "$slot"` from a bilateral-grip insertion milestone or standalone saved endpoint with a same-episode hand reference. Optional 2 cm inward per robot, 0.5 s minimum settle, slow 5 cm bilateral lift, 2 s hold. A veto or timeout on the inward command skips slack; existing measured-motion and lift sweeps remain binding. Both grasps must remain closed. Outputs `report.json` (raise_samples, pre-lift baseline, actual inward/lift displacement, per-camera local blue-fabric height quantiles) and `hand_coverage.jsonl`. Quantile shifts compare visible populations, not tracked material points; no automatic threading verdict. Isaac validation pending. The integrated policy is unchanged.

Optional passive hand coverage diagnostic: `COVERAGE=1 VIEWS=1 bash dev_tools/cloud.sh resume "$slot"` or add `--hand-coverage` to `run_fabric_entry.py`. Inspect `hand_coverage.jsonl` for per-camera blue fabric sector counts and sampled free space at the hand and two proximal sections. No controller feedback or threading certification; Isaac validation pending.

V12 seed 172 completed side closure. Fabric capture is unverified. Next is [coordinated shoulder feed](PIPELINE.md#coordinated-shoulder-feed) from the V12 endpoint. Inspect both arms and the fabric at the new grasp after 5 cm. Isaac pending.

```bash
python3 dev_tools/run_dressing_probes.py --feed output/experiments/dressing_1797398940890042953/overarm/trial_0000/slot_unverified.npz
python3 dev_tools/run_dressing_probes.py --overarm output/experiments/dressing_1797397400679971686/paired/trial_0000/slot_unverified.npz
python3 dev_tools/run_dressing_probes.py --traverse output/experiments/right_entry_1797395719568235126/trial_0000/slot_failure.npz
python3 dev_tools/run_dressing_probes.py --list
python3 dev_tools/run_dressing_probes.py --others
```

First priority is bilateral insertion. Lee observed right-hand misses on 9750 and 172. Test the [optional fabric depth experiment](PIPELINE.md#optional-fabric-depth-experiment) on 9750 from roll first. Offline checks passed. Isaac validation pending. Compare before/after gaps and actual hand entry before trying 172. Prioritize the first consequential failure in each run, not another broad redesign. Lee is separately debugging navigation on the VM; check his current results before duplicating work.

```bash
git status --short
git pull --ff-only origin dual-tabletop-pickup
ls -td output/experiments/cloud_seed_* | head -3
```

Each directory contains trial_0000/report.json, trace and milestone checkpoints when saved. Inspect sequence events and actual images where available. Fresh runs have no intermediate resets; the separate dressing batch restores stages and ends at central lift.

## Latest dressing changes (15 December)

Best-effort alignment/roll/height preparation retains live rigid-motion vetoes and essential state checks. Do not confuse geometric preparation targets with demonstrated task prerequisites. The final pre-entry check takes three fresh observations; persistent non-straddling triggers one corrective preparation pass, then stops if still observed. Missing or contradictory evidence is not failure. Insertion cap is 1600 actions.

**Latest wrist-search revision: `431fc2a`.** Best-effort insertion tests at most two alternative wrist configurations (40 ticks each), restores the best observed posture within 40 ticks, and detects stagnation after 15 ticks without meaningful angular progress. The original orientation remains eligible. Six simulated seconds per search, with a separate bounded corrective retry possible. Not yet independently validated in Isaac; check actual restoration and opening quality.

hand_entry.py measures longitudinal gold-rim passage along frozen public pre-insertion hand axes. Persistent clearly distal evidence can stop insertion; uncertain evidence permits handoff. This is not a threading certificate. Two watched runs of the preceding revision:

| Run (under output/experiments) | Observation | Result |
|---|---|---|
| hand_entry_v1_gui (47, opening_roll_v3 checkpoint) | Lee reported visually favorable entry; local opening heights 5.10/7.01 cm; final proximal extent roughly 8–9 cm | 260 ticks, 13 s, both hands uncertain, unverified |
| hand_entry_seed48_v1_gui (slot_stage48) | Lee confirmed missed entry; opening heights 2.57/2.95 cm, width 51.74 cm; final proximal extent 0.26/4.80 cm, hand 0 lost vertical support | 957 ticks, 47.85 s; both hands uncertain, unverified; **miss was NOT rejected** |

The seed 48 search/restoration consumed 33.3 simulated seconds. Narrow opening despite excessive width is a plausible failure mechanism, not established causality. Consider bounded inward relaxation if needed; it is not implemented. Do not tune a hard passage classifier solely on these two examples. Shortened wrist search addresses time, not proven threading. Seed 48 checkpoint preparation provenance is uncertain. Synthetic test command: `python3 dev_tools/test_hand_entry.py`; test execution not independently confirmed.

## Where to resume

The default [policy](participant/policy.py) runs navigation, pregrasp, first/second grasp, bilateral lift, turn, approach, alignment, roll, insertion, inchworm, front repositioning, central regrasp, central lift and overarm closure. Final outcome remains unverified; no final pull/lowering controller or verified uninterrupted competition score is established. Preserve the full 50-point objective. Selective release can still follow an uncertain insertion or stalled/vetoed traversal; actual fabric retention is not established by closed grip intent alone.

Fresh headless run: `bash dev_tools/cloud.sh run 52`. Three random trials: `for seed in $(shuf -i 100-9999 -n 3); do bash dev_tools/cloud.sh run "$seed"; done`. For development-only resume use `bash dev_tools/cloud.sh resume "$slot"` with a milestone NPZ and its adjacent state.json. Do not restore during submission evaluation.

Local Isaac script startup has intermittently segfaulted; the GUI workaround imports Env_StandAlone and stage_runner with sanitized sys.argv before restoring stage arguments inside a python-gui -c invocation. No permanent launcher fix. Check terminal logs for missing reports. Validate packaging and legal clean-clone execution before submission.

## Cloud trials to review

- **55** — Repeated stalls beside the table. Confirmed obstacle persistence defaults on at `c1bc5f7`. Stall recovery is deliberately unchanged. Reproduce from reset with `bash dev_tools/cloud.sh run 55` on an idle, updated checkout.
- **51 and 57** — At `3ad0394` both saved observations produced initial lift commands offline. Check `grasp_warning`, per-side loss and actual lift clearance in simulation. Resume from the first grasp using `bash dev_tools/cloud.sh resume "$slot"` with the original milestone NPZ and adjacent `state.json`.
- **50 and 56** — Resume from turn. The approach tries one hand-relative refinement within 1.7 m of the head proxy when both hand estimates are provisional. The 42.5 cm target uses the grasp midpoint. The estimated shirt radius plus 35 cm protects the head region. The projected shirt extent within 15 cm of hand height plus an 8 cm buffer limits forward travel toward the nearer hand. These are experimental margins. The original head route remains the fallback. Up to two predicted external obstructions can trigger replanning from rest. Compare achieved clearance and alignment against the old approach. Both seed 50 failure frames yielded routes offline using visible and reported points only. Isaac validation remains pending.
- **54** — Inspect the planned rotation, height and translation against the [alignment limits](PIPELINE.md#shared-stages) before changing any limit.

These are review targets. Check current reports before commissioning another run.
