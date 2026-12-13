#!/usr/bin/env bash
# Run from the isolated transfer-svamp directory, using five explicitly chosen GPUs.
set -euo pipefail
if [[ $# != 5 ]]; then
    echo "Expected two 1B GPUs and three 4B GPUs" >&2
    exit 2
fi
if [[ $(printf '%s\n' "$@" | sort -u | wc -l) != 5 ]]; then
    echo "Expected five distinct GPUs" >&2
    exit 2
fi
for device in "$@"; do
    compute=$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader)
    used=$(nvidia-smi -i "$device" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ -n "$compute" || "$used" -gt 64 ]]; then
        echo "GPU $device is occupied. No workers started." >&2
        exit 1
    fi
done
[[ -f svamp-lock.json ]]
m3=$(realpath ../../cis5300-m3)
script=code/milestones/milestone4/routing_transfer/generate.py
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
device=("$@")
pids=()
date -Is > logs/generation-start.txt
for index in 0 1 2 3 4; do
    model=1b
    shard=$index
    if (( index >= 2 )); then
        model=4b
        shard=$((index - 2))
    fi
    gpu=$(nvidia-smi -i "${device[$index]}" --query-gpu=uuid --format=csv,noheader)
    CUDA_VISIBLE_DEVICES="$gpu" "$m3/.venv/bin/python" -u "$script" . generate \
        --m3 "$m3" --small "$m3/gemma-mirror" --large ../gemma-4b \
        --model "$model" --shard "$shard" >> "logs/$model-$shard.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    echo "At least one worker failed. See the shard logs." >&2
    exit 1
fi
date -Is > generation.complete
