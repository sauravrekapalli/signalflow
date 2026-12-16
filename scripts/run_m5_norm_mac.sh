#!/usr/bin/env bash
# Normalized time-loss retrain on an Apple M2 Pro (10 cores, 32 GB). macOS bash 3.2.
#
# SUMO comes from the eclipse-sumo wheel that `uv sync` installs. The training
# code points SUMO_HOME at that wheel. Homebrew is not used.
#
# Six trainings: two grid scenarios, three arms (independent, shared,
# neighbors). A wave runs one training per scenario, two at a time. Each
# training uses 5 environments, so the wave is 10 SUMO processes. Seeds 0
# through 4 run one after another inside a training. A seed is skipped only
# when its sidecar records this 153600-step time-loss run AND the return-std
# normalizer. The unnormalized time-loss checkpoints do not match, so they
# are trained again. When one scenario in a wave is already finished, that
# scenario's partner runs its remaining seeds two at a time.
#
# The trainer divides each reward by the running std of the discounted return
# (clip 10, no mean subtraction) before the update. The env reward is still
# seconds of time loss. Held-out eval writes results/records_timeloss_norm
# and results/heldout_grid_timeloss_norm.md. It does not touch
# results/heldout_grid.md, results/heldout_grid_timeloss.md, results/records,
# results/records_timeloss, or results/heldout.md. Figures go to
# results/figures/timeloss_norm.
#
# After the report the script force-adds the new checkpoints and commits them
# on the current branch, then pushes that branch. It refuses to run on main.
# It writes results/m5_norm.done after the push.
#
# The unnormalized time-loss retrain took 8289 s. The normalizer is a few
# floats per decision. Expect about 2 hours to 2 hours 30 minutes.
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/.."

branch=$(git branch --show-current)
if [[ "${branch}" == "main" ]]; then
  echo "Refusing to train or commit on main." >&2
  exit 1
fi

if [[ -f results/m5_norm.done ]]; then
  echo "results/m5_norm.done exists. Delete it to run again."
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

mkdir -p results/records_timeloss_norm results/figures/timeloss_norm \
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
    && grep -q '"reward": "time_loss"' "${sidecar}" \
    && grep -q '"reward_norm": "return_std"' "${sidecar}"
}

kind_for() {
  case "$1" in
    independent) echo ppo_independent ;;
    shared) echo ppo_shared ;;
    neighbors) echo ppo_neighbors ;;
    *)
      echo "unknown arm $1" >&2
      exit 1
      ;;
  esac
}

train_one() {
  algorithm="$1"
  scenario="$2"
  kind="$3"
  seed="$4"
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
}

# Prints the unfinished seeds on stdout. Skip lines go to stderr.
unfinished_seeds() {
  kind="$1"
  scenario="$2"
  seed=0
  found=""
  while [[ "${seed}" -le 4 ]]; do
    if seed_done "${kind}" "${scenario}" "${seed}"; then
      echo "skip ${kind} ${scenario} seed ${seed}" >&2
    else
      found="${found} ${seed}"
    fi
    seed=$((seed + 1))
  done
  echo "${found# }"
}

train_seeds() {
  algorithm="$1"
  scenario="$2"
  kind="$3"
  shift 3
  for seed in "$@"; do
    train_one "${algorithm}" "${scenario}" "${kind}" "${seed}"
  done
}

# Two seeds at a time. Used when the other scenario in the wave is done,
# so one remaining scenario still fills 10 cores.
pair_seeds() {
  algorithm="$1"
  scenario="$2"
  kind="$3"
  shift 3
  while [[ "$#" -ge 2 ]]; do
    train_one "${algorithm}" "${scenario}" "${kind}" "$1" &
    first=$!
    train_one "${algorithm}" "${scenario}" "${kind}" "$2" &
    second=$!
    wait_pids "${first}" "${second}"
    shift 2
  done
  if [[ "$#" -eq 1 ]]; then
    train_one "${algorithm}" "${scenario}" "${kind}" "$1"
  fi
}

run_wave() {
  algorithm="$1"
  kind=$(kind_for "${algorithm}")
  balanced=$(unfinished_seeds "${kind}" grid_2x2-balanced)
  rush=$(unfinished_seeds "${kind}" grid_2x2-rush_ew)
  if [[ -n "${balanced}" && -n "${rush}" ]]; then
    # shellcheck disable=SC2086
    train_seeds "${algorithm}" grid_2x2-balanced "${kind}" ${balanced} &
    first=$!
    # shellcheck disable=SC2086
    train_seeds "${algorithm}" grid_2x2-rush_ew "${kind}" ${rush} &
    second=$!
    wait_pids "${first}" "${second}"
  elif [[ -n "${balanced}" ]]; then
    # shellcheck disable=SC2086
    pair_seeds "${algorithm}" grid_2x2-balanced "${kind}" ${balanced}
  elif [[ -n "${rush}" ]]; then
    # shellcheck disable=SC2086
    pair_seeds "${algorithm}" grid_2x2-rush_ew "${kind}" ${rush}
  fi
}

run_wave independent
run_wave shared
run_wave neighbors

eval_one() {
  uv run signalflow-eval \
    --scenario "$1" \
    --out-dir results/records_timeloss_norm \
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
  --records results/records_timeloss_norm \
  --scenario-prefix grid_2x2 \
  --arm independent=checkpoints/ppo_independent \
  --arm shared=checkpoints/ppo_shared \
  --arm neighbors=checkpoints/ppo_neighbors \
  --write-figures \
  --figures results/figures/timeloss_norm | tee results/heldout_grid_timeloss_norm.md

git add -f \
  checkpoints/ppo_independent/grid_2x2-balanced \
  checkpoints/ppo_independent/grid_2x2-rush_ew \
  checkpoints/ppo_shared/grid_2x2-balanced \
  checkpoints/ppo_shared/grid_2x2-rush_ew \
  checkpoints/ppo_neighbors/grid_2x2-balanced \
  checkpoints/ppo_neighbors/grid_2x2-rush_ew \
  results/records_timeloss_norm \
  results/heldout_grid_timeloss_norm.md \
  results/figures/timeloss_norm
if ! git diff --cached --quiet; then
  git commit -m "Add the normalized time-loss grid checkpoints and held-out table."
fi
git push -u origin "${branch}"

end=$(date +%s)
wall=$((end - start))
echo "wall_seconds=${wall}"
printf 'wall_seconds=%s\n' "${wall}" > results/m5_norm.done
git add results/m5_norm.done
git commit -m "Record the normalized time-loss retrain wall time."
git push -u origin "${branch}"
