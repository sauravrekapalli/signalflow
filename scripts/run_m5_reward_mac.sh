#!/usr/bin/env bash
# Time-loss reward retrain on an Apple M2 Pro (10 cores, 32 GB). macOS bash 3.2.
#
# SUMO comes from the eclipse-sumo wheel that `uv sync` installs. The training
# code points SUMO_HOME at that wheel. Homebrew is not used.
#
# Six trainings: two grid scenarios, three arms (independent, shared,
# neighbors). Two run at a time. Each one uses 5 environments, so the wave is
# 10 SUMO processes. Seeds 0 through 4 run one after another inside a training.
# A seed whose sidecar already records this 153600-step time-loss run is
# skipped, so a crash keeps the finished seeds.
#
# Every arm uses 153600 steps, the local time-loss reward, and the Milestone 4
# hyperparameters other than the environment count. Held-out eval writes
# results/records_timeloss and results/heldout_grid_timeloss.md. It does not
# touch results/heldout_grid.md, results/records, or results/heldout.md.
# Those stay the waiting-time comparison. Figures go to results/figures/timeloss.
#
# After the report the script force-adds the new checkpoints and commits them
# on the current branch, then pushes that branch. It refuses to run on main.
# It writes results/m5_reward.done after the push.
#
# The waiting-time retrain on this machine took 5964 s. One controlled hour
# with this reward took about 5.2 s here, close to a plain grid hour, because
# the speeds ride back inside the simulation step. Expect about 1 hour 40
# minutes to 2 hours.
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/.."

branch=$(git branch --show-current)
if [[ "${branch}" == "main" ]]; then
  echo "Refusing to train or commit on main." >&2
  exit 1
fi

if [[ -f results/m5_reward.done ]]; then
  echo "results/m5_reward.done exists. Delete it to run again."
  git push -u origin "${branch}"
  exit 0
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # shellcheck disable=SC1091
  source "${HOME}/.local/bin/env"
fi

uv sync
uv run sumo --version

mkdir -p results/records_timeloss results/figures/timeloss \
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
  grep -q '"requested_timesteps": 153600' "${sidecar}" \
    && grep -q '"reward": "time_loss"' "${sidecar}"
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
        --reward time_loss \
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
    --out-dir results/records_timeloss \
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
  --records results/records_timeloss \
  --scenario-prefix grid_2x2 \
  --arm independent=checkpoints/ppo_independent \
  --arm shared=checkpoints/ppo_shared \
  --arm neighbors=checkpoints/ppo_neighbors \
  --write-figures \
  --figures results/figures/timeloss | tee results/heldout_grid_timeloss.md

git add -f \
  checkpoints/ppo_independent/grid_2x2-balanced \
  checkpoints/ppo_independent/grid_2x2-rush_ew \
  checkpoints/ppo_shared/grid_2x2-balanced \
  checkpoints/ppo_shared/grid_2x2-rush_ew \
  checkpoints/ppo_neighbors/grid_2x2-balanced \
  checkpoints/ppo_neighbors/grid_2x2-rush_ew \
  results/records_timeloss \
  results/heldout_grid_timeloss.md \
  results/figures/timeloss
if ! git diff --cached --quiet; then
  git commit -m "Add the time-loss grid checkpoints and held-out table."
fi
git push -u origin "${branch}"

end=$(date +%s)
wall=$((end - start))
echo "wall_seconds=${wall}"
printf 'wall_seconds=%s\n' "${wall}" > results/m5_reward.done
git add results/m5_reward.done
git commit -m "Record the time-loss retrain wall time."
git push -u origin "${branch}"
