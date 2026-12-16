#!/usr/bin/env bash
# Host helper. All runs are headless, use unique outputs, and leave policy sensors intact.
set -euo pipefail
cd "$(dirname "$0")/.."
tag=$(date -u +%Y%m%dT%H%M%SZ)_$$
common=(python /project/dev_tools/stage_runner.py --controller /project/participant/policy.py
        --log-every 40 --settle-steps 0)
case "${1:-}" in
run|resume)
    if [[ $1 == run ]]; then
        seed=${2:-47}
        [[ $seed =~ ^[0-9]+$ ]] || exit 2
        src=(--seeds "$seed")
        label=seed_$seed
    else
        file=$(realpath -e "${2:?Supply a milestone slot under output/}")
        [[ $file == "$PWD"/output/* ]] || { echo 'Expected slot under output/'; exit 2; }
        src=(--slot "${file#"$PWD"}" --resume-milestone)
        label=resume
    fi
    out=output/experiments/cloud_${label}_$tag
    echo "Trial folder: $out/trial_0000"
    extra=()
    if [[ ${COVERAGE:-0} == 1 ]]; then extra+=(--hand-coverage); fi
    if [[ ${VIEWS:-0} == 1 ]]; then extra+=(--debug-views --debug-size 512); fi
    exec ./run.sh "${common[@]}" "${src[@]}" --output "/$out" --steps 24000 \
        --save-milestones --save-success --save-failure "${extra[@]}"
    ;;
benchmark)
    # Preserve the repository lock. The second process uses an independent local
    # checkout, writable runtime, cache and output root. No fetch or GPU changes.
    [[ -f .runtime/PhyRC_Sim/Assets/Garment/Tops/Modelink/t_shirt_short.usd ]] ||
        { echo 'Run from the prepared VM checkout.'; exit 2; }
    git diff --quiet HEAD -- run.sh participant dev_tools scripts src ||
        { echo 'Tracked runtime or policy edits would make the workers different.'; exit 2; }
    out=output/experiments/bench_$tag
    # run.sh uses UID 1234 and the host primary GID. Only this new
    # directory needs to be writable by both the host and the simulator.
    mkdir -p output/experiments
    mkdir "$out"
    chgrp "$(id -g)" "$out"
    chmod g+rwx "$out"
    echo "Results and logs: $out"
    bench=(--seeds 47 --steps 140 --measure-loop)
    trial() {
        local root=$1 name=$2
        shift 2
        echo "Starting $name"
        (cd "$root" && ./run.sh "${common[@]}" "${bench[@]}" --output "/$out/$name" "$@") \
            >"$out/$name.log" 2>&1 || { tail -12 "$out/$name.log"; return 1; }
    }
    trial . views --debug-views --debug-size 512
    trial . lean
    python3 dev_tools/bench_result.py "$out"
    worker="$PWD/../phyrc_bench_$tag"
    echo "Second checkout: $worker"
    (
        flock -n 9 || { echo 'Wait for the active simulation to finish.'; exit 2; }
        need=$(du -sk .runtime cache .git | awk '{n+=$1}END{print n+5242880}')
        free=$(df -Pk .. | awk 'END{print $4}')
        (( free > need )) || { echo 'Insufficient space for a separate worker and 5 GiB reserve.'; exit 2; }
        git clone -q --local --no-hardlinks . "$worker"
        [[ $(git rev-parse HEAD) == $(git -C "$worker" rev-parse HEAD) ]]
        cp -a --reflink=auto .runtime cache "$worker/"
    ) 9>cache/runtime.lock
    trial "$worker" pair_b & second=$!
    rc=0
    trial . pair_a || rc=1
    wait "$second" || rc=1
    (( rc == 0 )) || { echo 'Paired run failed. See both logs.'; exit 1; }
    cp "$worker/$out/pair_b/trial_0000/report.json" "$out/pair_b.json"
    python3 dev_tools/bench_result.py "$out" --paired
    ;;
*) echo 'Usage: bash dev_tools/cloud.sh benchmark | run SEED | resume output/.../slot_STAGE.npz'; exit 2;;
esac
