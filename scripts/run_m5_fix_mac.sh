#!/usr/bin/env bash
# Waiting-reward retrain. The time-loss retrain is scripts/run_m5_reward_mac.sh.
# This script passes --reward delta, which the grid trainer no longer accepts.
#
# Milestone 5 fix-up on an Apple M2 Pro (10 cores, 32 GB). macOS bash 3.2.
#
# SUMO comes from the eclipse-sumo wheel that `uv sync` installs. The training
# code points SUMO_HOME at that wheel. Homebrew is not used.
#
# Six trainings: two grid scenarios, three arms (independent, shared,
# neighbors). Two run at a time. Each one uses 5 environments, so the wave is
# 10 SUMO processes. Seeds 0 through 4 run one after another inside a training.
# A seed that already has a checkpoint, a sidecar, and a curve for this
# 153600-step budget is skipped, so a crash keeps the finished seeds.
#
# Every arm uses 153600 steps (30 rollouts of 5 x 1024), the local delta
# reward, and the Milestone 4 hyperparameters other than the environment
# count. Held-out eval then runs eight processes. The report rewrites
# results/heldout_grid.md and the two learning curves. It does not touch
# results/heldout.md. It does not commit. It writes results/m5_fix.done
# after the report.
#
# Timing, measured on a 4-core Linux machine, not on the Mac. One 4096-step
# rollout with four environments took 16.4 s shared and 18.2 s independent,
# including process start and one update. A rollout here is 1024 steps on
# each of five environments. At that per-step rate a rollout is about 20 s
# and a seed is about 10 minutes. Five seeds is about 50 minutes per
# training. Three waves of two trainings is about 2.5 hours, plus a few
# minutes of held-out episodes. About 2.5 to 3 hours.
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/.."

if [[ -f results/m5_fix.done ]]; then
  echo "results/m5_fix.done exists. Delete it to run again."
  exit 0
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # shellcheck disable=SC1091
  source "${HOME}/.local/bin/env"
fi

uv sync
uv run sumo --version

mkdir -p results/records results/figures \
  checkpoints/ppo_independent checkpoints/ppo_shared checkpoints/ppo_neighbors

start=$(date +%s)

wait_pids() {
  fail=0
  for pid in "$@"; do
    wait "${pid}" || fail=1
  done
  if [[ "${fail}" -ne 0 ]]; then
    echo "A job failed." >&2
    exit 1
  fi
}

seed_done() {
  kind="$1"
  scenario="$2"
  seed="$3"
  dir="checkpoints/${kind}/${scenario}"
  sidecar="${dir}/seed-${seed}.json"
  if [[ ! -f "${sidecar}" || ! -f "${dir}/seed-${seed}.pt" || ! -f "${dir}/seed-${seed}.curve.json" ]]; then
    return 1
  fi
  grep -q '"requested_timesteps": 153600' "${sidecar}"
}

train_arm() {
  algorithm="$1"
  scenario="$2"
  case "${algorithm}" in
    independent) kind="ppo_independent" ;;
    shared) kind="ppo_shared" ;;
    neighbors) kind="ppo_neighbors" ;;
    *)
      echo "unknown arm ${algorithm}" >&2
      exit 1
      ;;
  esac
  seed=0
  while [[ "${seed}" -le 4 ]]; do
    if seed_done "${kind}" "${scenario}" "${seed}"; then
      echo "skip ${kind} ${scenario} seed ${seed}"
    else
      uv run signalflow-train \
        --algorithm "${algorithm}" \
        --scenario "${scenario}" \
        --timesteps 153600 \
        --reward delta \
        --n-envs 5 \
        --n-steps 1024 \
        --batch-size 256 \
        --seed "${seed}" \
        --out-dir "checkpoints/${kind}/${scenario}"
    fi
    seed=$((seed + 1))
  done
}

train_arm independent grid_2x2-balanced &
wave_a=$!
train_arm independent grid_2x2-rush_ew &
wave_b=$!
wait_pids "${wave_a}" "${wave_b}"

train_arm shared grid_2x2-balanced &
wave_a=$!
train_arm shared grid_2x2-rush_ew &
wave_b=$!
wait_pids "${wave_a}" "${wave_b}"

train_arm neighbors grid_2x2-balanced &
wave_a=$!
train_arm neighbors grid_2x2-rush_ew &
wave_b=$!
wait_pids "${wave_a}" "${wave_b}"

eval_one() {
  uv run signalflow-eval \
    --scenario "$1" \
    --out-dir results/records \
    "${@:2}"
}

eval_pids=""
for scenario in grid_2x2-balanced grid_2x2-rush_ew; do
  eval_one "${scenario}" --baselines &
  eval_pids="${eval_pids} ${!}"
  eval_one "${scenario}" --controller ppo_independent &
  eval_pids="${eval_pids} ${!}"
  eval_one "${scenario}" --controller ppo_shared &
  eval_pids="${eval_pids} ${!}"
  eval_one "${scenario}" --controller ppo_neighbors &
  eval_pids="${eval_pids} ${!}"
done

# shellcheck disable=SC2086
wait_pids ${eval_pids}

uv run signalflow-report \
  --records results/records \
  --scenario-prefix grid_2x2 \
  --arm independent=checkpoints/ppo_independent \
  --arm shared=checkpoints/ppo_shared \
  --arm neighbors=checkpoints/ppo_neighbors \
  --write-figures \
  --figures results/figures | tee results/heldout_grid.md

end=$(date +%s)
wall=$((end - start))
echo "wall_seconds=${wall}"
printf 'wall_seconds=%s\n' "${wall}" > results/m5_fix.done
echo
echo "Commit these paths. Do not retype the table. Do not edit results/heldout.md."
echo "  checkpoints/ppo_independent/grid_2x2-balanced/seed-{0,1,2,3,4}.{pt,json,curve.json}"
echo "  checkpoints/ppo_independent/grid_2x2-rush_ew/seed-{0,1,2,3,4}.{pt,json,curve.json}"
echo "  checkpoints/ppo_shared/grid_2x2-balanced/seed-{0,1,2,3,4}.{pt,json,curve.json}"
echo "  checkpoints/ppo_shared/grid_2x2-rush_ew/seed-{0,1,2,3,4}.{pt,json,curve.json}"
echo "  checkpoints/ppo_neighbors/grid_2x2-balanced/seed-{0,1,2,3,4}.{pt,json,curve.json}"
echo "  checkpoints/ppo_neighbors/grid_2x2-rush_ew/seed-{0,1,2,3,4}.{pt,json,curve.json}"
echo "  results/records/grid_2x2-balanced/{fixed_time,fixed_tuned,max_pressure,random,ppo_independent,ppo_shared,ppo_neighbors}.json"
echo "  results/records/grid_2x2-rush_ew/{fixed_time,fixed_tuned,max_pressure,random,ppo_independent,ppo_shared,ppo_neighbors}.json"
echo "  results/heldout_grid.md"
echo "  results/figures/learning-grid_2x2-balanced.png"
echo "  results/figures/learning-grid_2x2-rush_ew.png"
echo "  results/m5_fix.done"
