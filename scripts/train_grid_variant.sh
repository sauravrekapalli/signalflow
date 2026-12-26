#!/usr/bin/env bash
# Train one trainer variant on the balanced and rush demand of one layout, two
# trainings at a time. Finished seeds are skipped, so a rerun resumes.
# Usage: train_grid_variant.sh NAME LAYOUT "SEEDS" signalflow-train-options...
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/.."
name="$1" layout="$2" seeds="$3"
shift 3
mkdir -p results/work_variants

train() {
  scenario="$1"
  shift
  for seed in ${seeds}; do
    out="checkpoints/${name}/${scenario}"
    if [[ -f "${out}/seed-${seed}.curve.json" ]]; then
      continue
    fi
    uv run --no-sync signalflow-train --scenario "${scenario}" --seed "${seed}" \
      --reward time_loss --n-envs 5 --out-dir "${out}" "$@"
  done
}

start=$(date +%s)
train "${layout}-balanced" "$@" > "results/work_variants/${name}-${layout}-balanced.log" 2>&1 &
first=$!
sleep 2
train "${layout}-rush_ew" "$@" > "results/work_variants/${name}-${layout}-rush_ew.log" 2>&1 &
second=$!
fail=0
wait "${first}" || fail=1
wait "${second}" || fail=1
echo "${name} ${layout} fail=${fail} wall_seconds=$(($(date +%s) - start))"
exit "${fail}"
