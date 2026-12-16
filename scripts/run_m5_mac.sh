#!/usr/bin/env bash
# First Milestone 5 run (3 seeds, 49152 steps). The fix-up retrain is
# scripts/run_m5_fix_mac.sh.
#
# Milestone 5 on an Apple M2 Pro (10 cores, 32 GB). macOS bash 3.2.
#
# SUMO comes from the eclipse-sumo wheel that `uv sync` installs. The training
# code points SUMO_HOME at that wheel. Homebrew is not used.
#
# Six trainings: two grid scenarios, three arms (independent, shared,
# neighbors). Two run at a time, so 2 x 4 environments = 8 SUMO processes.
# Seeds 0, 1, and 2 run one after another inside each training. Every arm
# uses 49152 steps, the local delta reward, and the Milestone 4 hyperparameters.
#
# Held-out eval then runs eight processes (two scenarios, baselines plus the
# three policies). The report writes results/heldout_grid.md and one learning
# curve per grid scenario. It does not touch results/heldout.md. It does not
# commit.
#
# Timing, measured on a 4-core Linux machine, not on the Mac: one rush hour
# of the grid was 4.3 s, and one 4096-step rollout with four environments was
# 16.4 s shared and 18.2 s independent. Twelve rollouts is 49152 steps, about
# 3.5 minutes per seed if that rate holds. Three seeds in one process is about
# 11 minutes. Three waves of two processes is about 33 minutes of training.
# The eval long pole is the baseline job, 20 episodes at about 4.3 s, so a
# couple of minutes. Total about 35 minutes if the Mac matches that per-process
# rate. Under the 45 minute aim.
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/.."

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

train_one() {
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
  uv run signalflow-train \
    --algorithm "${algorithm}" \
    --scenario "${scenario}" \
    --timesteps 49152 \
    --reward delta \
    --n-envs 4 \
    --n-steps 1024 \
    --batch-size 256 \
    --seed 0 \
    --seed 1 \
    --seed 2 \
    --out-dir "checkpoints/${kind}/${scenario}"
}

train_one independent grid_2x2-balanced &
wave_a=$!
train_one independent grid_2x2-rush_ew &
wave_b=$!
wait_pids "${wave_a}" "${wave_b}"

train_one shared grid_2x2-balanced &
wave_a=$!
train_one shared grid_2x2-rush_ew &
wave_b=$!
wait_pids "${wave_a}" "${wave_b}"

train_one neighbors grid_2x2-balanced &
wave_a=$!
train_one neighbors grid_2x2-rush_ew &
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
echo "wall_seconds=$((end - start))"
echo
echo "Commit these paths. Do not retype the table. Do not edit results/heldout.md."
echo "  checkpoints/ppo_independent/grid_2x2-balanced/seed-{0,1,2}.pt"
echo "  checkpoints/ppo_independent/grid_2x2-balanced/seed-{0,1,2}.json"
echo "  checkpoints/ppo_independent/grid_2x2-balanced/seed-{0,1,2}.curve.json"
echo "  checkpoints/ppo_independent/grid_2x2-rush_ew/seed-{0,1,2}.pt"
echo "  checkpoints/ppo_independent/grid_2x2-rush_ew/seed-{0,1,2}.json"
echo "  checkpoints/ppo_independent/grid_2x2-rush_ew/seed-{0,1,2}.curve.json"
echo "  checkpoints/ppo_shared/grid_2x2-balanced/seed-{0,1,2}.pt"
echo "  checkpoints/ppo_shared/grid_2x2-balanced/seed-{0,1,2}.json"
echo "  checkpoints/ppo_shared/grid_2x2-balanced/seed-{0,1,2}.curve.json"
echo "  checkpoints/ppo_shared/grid_2x2-rush_ew/seed-{0,1,2}.pt"
echo "  checkpoints/ppo_shared/grid_2x2-rush_ew/seed-{0,1,2}.json"
echo "  checkpoints/ppo_shared/grid_2x2-rush_ew/seed-{0,1,2}.curve.json"
echo "  checkpoints/ppo_neighbors/grid_2x2-balanced/seed-{0,1,2}.pt"
echo "  checkpoints/ppo_neighbors/grid_2x2-balanced/seed-{0,1,2}.json"
echo "  checkpoints/ppo_neighbors/grid_2x2-balanced/seed-{0,1,2}.curve.json"
echo "  checkpoints/ppo_neighbors/grid_2x2-rush_ew/seed-{0,1,2}.pt"
echo "  checkpoints/ppo_neighbors/grid_2x2-rush_ew/seed-{0,1,2}.json"
echo "  checkpoints/ppo_neighbors/grid_2x2-rush_ew/seed-{0,1,2}.curve.json"
echo "  results/records/grid_2x2-balanced/fixed_time.json"
echo "  results/records/grid_2x2-balanced/fixed_tuned.json"
echo "  results/records/grid_2x2-balanced/max_pressure.json"
echo "  results/records/grid_2x2-balanced/random.json"
echo "  results/records/grid_2x2-balanced/ppo_independent.json"
echo "  results/records/grid_2x2-balanced/ppo_shared.json"
echo "  results/records/grid_2x2-balanced/ppo_neighbors.json"
echo "  results/records/grid_2x2-rush_ew/fixed_time.json"
echo "  results/records/grid_2x2-rush_ew/fixed_tuned.json"
echo "  results/records/grid_2x2-rush_ew/max_pressure.json"
echo "  results/records/grid_2x2-rush_ew/random.json"
echo "  results/records/grid_2x2-rush_ew/ppo_independent.json"
echo "  results/records/grid_2x2-rush_ew/ppo_shared.json"
echo "  results/records/grid_2x2-rush_ew/ppo_neighbors.json"
echo "  results/heldout_grid.md"
echo "  results/figures/learning-grid_2x2-balanced.png"
echo "  results/figures/learning-grid_2x2-rush_ew.png"
