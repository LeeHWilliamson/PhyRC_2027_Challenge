# Current handoff · 15 December 2026

**Use [Operation Floof](PIPELINE.md) for dressing.** Work on `dual-tabletop-pickup`. The last pre-integration revision was `1d00933`. [Controller index](EXPERIMENTS.md) · [Archived development notes](DEV_HISTORY.md)

## Latest dressing changes (15 December)

The selected controller now treats experimental alignment/roll/height tolerances as advisory, retains live motion vetoes, and uses public RGB-D hem evidence before and during insertion. `contact_tolerant_insertion.py` takes three fresh vertical observations before advance, repeats height preparation (up to four wrist candidates when narrow) once on persistent observed non-straddling, and stops on persistent non-straddling after retry. `hand_entry.py` tracks the visible gold hem along frozen pre-insertion hand axes, reporting probable passage, probable nonpassage, or uncertain per hand. Persistent distal evidence with a fitted axis blocks the insertion handoff; missing evidence does not. The estimator is not proof of threading. Integrated and batch insertion caps are now 1600 actions. No simulator validation yet; run `python3 dev_tools/test_hand_entry.py` and compare successful and missed insertion checkpoints/runs before relying on the classification. GUI startup workaround remains local; no launcher fix included.

## Where to resume

The default [policy](participant/policy.py) now continues from roll into [the dressing sequence](participant/dressing_pipeline.py). It ends after partner overarm closure with `unverified`. The last verified evidence is offline testing of stage transitions and both role assignments. No uninterrupted simulator result or score is established.

1. **First integration test** — Use `bash dev_tools/cloud.sh resume "$slot"` with a standard roll milestone from a successful trial such as 52. Keep its matching `state.json`. Inspect both hand entries, the selective release and measured lift. Check the partner’s approach over the forearm for a missed grasp.
2. **Fresh trial** — Run `bash dev_tools/cloud.sh run 52` from reset. Compare the first divergence against the resumed path. Inspect time remaining, both release orders and the final images. See [the pipeline guide](PIPELINE.md#normal-run-and-resume) for milestone names.
3. **Next development** — Validate retention and actual sleeve passage before designing the final pull, lowering and release.

## Cloud trials to review

- **55** — Repeated stalls beside the table. Confirmed obstacle persistence defaults on at `c1bc5f7`. Stall recovery is deliberately unchanged. Reproduce from reset with `bash dev_tools/cloud.sh run 55` on an idle, updated checkout.
- **51 and 57** — At `3ad0394` both saved observations produced initial lift commands offline. Check `grasp_warning`, per-side loss and actual lift clearance in simulation. Resume from the first grasp using `bash dev_tools/cloud.sh resume "$slot"` with the original milestone NPZ and adjacent `state.json`.
- **50 and 56** — Resume from turn. The approach tries one hand-relative refinement within 1.7 m of the head proxy when both hand estimates are provisional. The 42.5 cm target uses the grasp midpoint. The estimated shirt radius plus 35 cm protects the head region. The projected shirt extent within 15 cm of hand height plus an 8 cm buffer limits forward travel toward the nearer hand. These are experimental margins. The original head route remains the fallback. Up to two predicted external obstructions can trigger replanning from rest. Compare achieved clearance and alignment against the old approach. Both seed 50 failure frames yielded routes offline using visible and reported points only. Isaac validation remains pending.
- **54** — Inspect the planned rotation, height and translation against the [alignment limits](PIPELINE.md#shared-stages) before changing any limit.

These are review targets. Check current reports before commissioning another run.
