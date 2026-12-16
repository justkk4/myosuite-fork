#!/usr/bin/env bash
# The elbow checks behind the design questions of MyoHub/myosuite#946: how often the clip is active, a tanh bound, and
# the kernel density's capacity against PPO's rollout of 24 steps (1, 4, 24 and 96 steps of 1024 envs).
# Usage: PYTHON=python bash scripts/distribution_matching_matrix.sh [parallel runs]; finished runs are skipped.
set -u
cd "$(dirname "$0")/.."
export OUT=logs/distribution_matching_elbow PY="${PYTHON:-python}"
mkdir -p "$OUT"
jobs() {
  for b in "clip 4096" "tanh 4096" "clip 1024" "clip 24576" "clip 98304"; do
    for target in gaussian bimodal; do
      for seed in 0 1 2; do echo "$target $seed $b"; done
    done
  done
}
run() {
  set -- $1
  local name="$1_seed$2_$3_cap$4"
  [ -f "$OUT/$name.json" ] && return 0
  "$PY" scripts/distribution_matching_elbow.py --target "$1" --seed "$2" --bound "$3" --capacity "$4" \
    --json "$OUT/$name.json" > "$OUT/$name.log" 2>&1 || echo "FAILED $name"
}
export -f run
jobs | xargs -P "${1:-3}" -I{} bash -c 'run "{}"'
