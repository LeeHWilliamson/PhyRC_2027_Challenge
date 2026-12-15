# Current handoff · 15 December 2026

**Use [Operation Floof](PIPELINE.md) for dressing.** Work on `dual-tabletop-pickup`. The reference code revision is `c1bc5f7`. [Controller index](EXPERIMENTS.md) · [Archived development notes](DEV_HISTORY.md)

## Where to resume

The cloud policy reaches **widen**. Its success means preparation finished. The dressing batch branches after **roll**, performs its own clearance adjustment and runs through the extra central lift. The partner regrasp is a separate experiment. No verified end-to-end dressing result or score has been recorded here.

1. **Next dressing test** — Check the saved `central_lift_probe_v1_gui` result for a raised robot 0 supporting the shirt and robot 1 still holding the other side. Use its same-episode hand estimate. Compare [the overarm approach](participant/central_hem_overarm.py) against the direct approach from that same state. Inspect overhead clearance, final target error and whether the fingers retain the gold seam. V2 is unverified.
2. **Check repeatability** — [Preview the batch](PIPELINE.md#running-the-dressing-batch) on one approach checkpoint. Record the first rejected handoff, which robot released and how far each hand entered. Keep a separate record of any manual interventions.
3. **Before integration** — Resolve the fixed robot roles in the final regrasp. Validate the opposite release order. Check each handoff without a simulator restore before promoting the chain to the competition policy.

## Evidence from individual trials

| Observation | Implication |
|---|---|
| Contact-tolerant insertion took 11.1 simulated seconds. Both hands appeared to enter. | Check each side visually. Sleeve passage remains unverified. |
| The front helper grasped lower central fabric and lifted 17.65 cm. An additional 29.79 cm lift visibly relaxed the shirt. | Preserve these checkpoints. The subsequent 60 cm forward probe pulled the shirt off. |
| Direct partner regrasp stopped about 21 cm short despite a centered target. | A forearm may have blocked the approach. V2 raises before crossing. |

## Cloud trials to review

- **55** — Repeated stalls beside the table. Confirmed obstacle persistence defaults on at `c1bc5f7`. Stall recovery is deliberately unchanged. Reproduce from reset with `bash dev_tools/cloud.sh run 55` on an idle, updated checkout.
- **51 and 57** — At `3ad0394` both saved observations produced initial lift commands offline. Check `grasp_warning`, per-side loss and actual lift clearance in simulation. Resume from the first grasp using `bash dev_tools/cloud.sh resume "$slot"` with the original milestone NPZ and adjacent `state.json`.
- **50 and 56** — Check the wider approach search introduced at `1774226` when the primary search finds no endpoint.
- **54** — Inspect the planned rotation, height and translation against the [alignment limits](PIPELINE.md#shared-stages) before changing any limit.

These are review targets. Check current reports before commissioning another run.
