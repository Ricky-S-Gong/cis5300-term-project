#!/usr/bin/env bash
# Run the dev matrix and freeze its ranking before producing any new test scores.
set -euo pipefail
workspace=${1:?Provide the M3 workspace}
devices=${2:?Provide available GPU indices}
shift 2
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python_bin=${M3_PYTHON:-python}
export OMP_NUM_THREADS=2

"$python_bin" -u "$here/results.py" "$workspace" recover > "$workspace/m2-recovery.log" 2>&1 &
baseline_pid=$!
"$python_bin" -u "$here/matrix.py" "$workspace" --gpus "$devices" --stage all "$@"
wait "$baseline_pid"
"$python_bin" -u "$here/results.py" "$workspace" dev
"$python_bin" -u "$here/matrix.py" "$workspace" --gpus "$devices" --stage test
"$python_bin" -u "$here/results.py" "$workspace" test
