#!/usr/bin/env bash
# Run from the M4 workspace. Start this script in tmux and redirect its output.
set -euo pipefail

m3=${M3_WORKSPACE:-../cis5300-m3}
m4=${M4_OUTPUT:-results}
python=${PYTHON:-"$m3/.venv/bin/python"}
code=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
small=${SMALL_MODEL:-"$m3/gemma-mirror"}
large=${LARGE_MODEL:-gemma-4b}
log_dir=${M4_LOGS:-logs}
mkdir -p "$log_dir"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

run() {
    "$python" -u "$code/run.py" "$@" --m3 "$m3" --output "$m4" --small "$small" --large "$large"
}

wait_for_jobs() {
    local failed=0 pid
    for pid in "$@"; do
        wait "$pid" || failed=1
    done
    return "$failed"
}

require_free() {
    local device
    for device in "$@"; do
        if [[ -n $(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader) ]]; then
            echo "GPU $device is in use. Resume when the requested devices are free." >&2
            return 1
        fi
    done
}

if [[ ! -f "$m4/routing-lock.json" ]]; then
    [[ -f "$m4/pilot-1b.json" ]]
    require_free 0 1 2 3
    pids=()
    for shard in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$shard run generate --split dev --model 1b --shards 4 --shard "$shard" \
            >> "$log_dir/dev-1b-$shard.log" 2>&1 &
        pids+=("$!")
    done
    wait_for_jobs "${pids[@]}"
    [[ -f "$m4/pilot-4b.json" ]]
    CUDA_VISIBLE_DEVICES=0 run lock >> "$log_dir/lock.log" 2>&1
fi

if [[ ! -f "$m4/test-generation.complete" ]]; then
    require_free 0 1 2 3 4
    pids=()
    for shard in 0 1; do
        CUDA_VISIBLE_DEVICES=$shard run generate --split test --model 1b --shards 2 --shard "$shard" \
            >> "$log_dir/test-1b-$shard.log" 2>&1 &
        pids+=("$!")
    done
    for shard in 0 1 2; do
        CUDA_VISIBLE_DEVICES=$((shard + 2)) run generate --split test --model 4b --shards 3 --shard "$shard" \
            >> "$log_dir/test-4b-$shard.log" 2>&1 &
        pids+=("$!")
    done
    wait_for_jobs "${pids[@]}"
    touch "$m4/test-generation.complete"
fi

require_free 0
nvidia-smi > "$log_dir/timing-gpus-start.log"
CUDA_VISIBLE_DEVICES=0 run benchmark >> "$log_dir/timing.log" 2>&1
nvidia-smi > "$log_dir/timing-gpus-end.log"
touch "$m4/online-timing.complete"
