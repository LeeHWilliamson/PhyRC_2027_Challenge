#!/usr/bin/env bash
# One seed 47 development replay. Preserve existing results.
set -eu
cd "$(dirname "$0")/.."
slot=output/experiments/cloud_continuous_47_v2/trial_0000/slot_failure.npz
out=output/experiments/cloud_47_turn_memory_v1
[[ -f $slot ]] || { echo "Missing pre-turn checkpoint $slot" >&2; exit 1; }
[[ ! -e $out ]] || { echo "Output already exists at $out" >&2; exit 1; }
exec ./run.sh python /project/dev_tools/stage_runner.py \
    --slot "/$slot" --controller /project/dev_tools/turn_to_widen.py \
    --output "/$out" --steps 13000 --repeats 1 --settle-steps 0 \
    --log-every 40 --debug-views --debug-size 512 --save-success --save-failure
