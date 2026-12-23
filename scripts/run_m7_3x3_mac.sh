#!/usr/bin/env bash
# Milestone 7: 3x3 baselines, zero-shot 2x2 transfer, train, held-out eval.
# Sized for an Apple M2 Pro (10 cores). macOS /bin/bash 3.2 only:
# no associative arrays, no mapfile, no wait -n.
#
# SUMO comes from the eclipse-sumo wheel that `uv sync` installs. The training
# code points SUMO_HOME at that wheel. Homebrew is not used.
#
# Timing (Linux smoke, 2026-04-23 cloud VM, rush_ew 600 s horizon proxy):
#   2x2 decision step ~11.7 ms, 3x3 ~20.4 ms, ratio ~1.84x.
#   Short balanced warmup steps gave ~2.38x. Use 2.0x as a planning floor.
# Milestone 5's normalized 2x2 retrain was ~2.0–2.5 h for six trainings
# (2 scenarios x 3 arms, 5 seeds, 153600 steps, two jobs at a time).
# At ~2x step cost, the same budget would overrun a 3 h window, so this
# script uses 102400 steps and seeds 0–2 (three seeds). Rough wall:
#   train  ~90–110 min (2 scenarios in parallel per arm, three arms)
#   baselines + zero-shot + held-out eval  ~30–45 min (3–4 jobs at a time)
#   total  ~2.0–2.5 h on an M2 Pro. Leave headroom; do not raise seeds
#   or timesteps without a fresh timing pass.
#
# Order:
#   1. Baselines on grid_3x3-balanced and grid_3x3-rush_ew (fixed_time,
#      fixed_tuned with the provisional 3x3 plans, max_pressure, random).
#   2. Zero-shot eval of existing 2x2 ppo_shared and ppo_neighbors
#      checkpoints remounted onto both 3x3 scenarios.
#   3. Train ppo_independent / ppo_shared / ppo_neighbors on both 3x3
#      scenarios (local time-loss reward, return-std normalization).
#   4. Held-out eval of the new 3x3 checkpoints, then the report table.
#
# Results land in results/records_3x3 and results/heldout_grid_3x3.md.
# Shared / neighbor policies already treat the grid as repeated local
# junctions (fixed OBS_DIM / GRID_OBS_DIM); remounting is the zero-shot
# path. Isolated work dirs avoid TraCI port races. Writes results/m7_3x3.done
# when finished. Refuses to run on main.
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)/.."

branch=$(git branch --show-current)
if [[ "${branch}" == "main" ]]; then
  echo "Refusing to train or commit on main." >&2
  exit 1
fi

if [[ -f results/m7_3x3.done ]]; then
  echo "results/m7_3x3.done exists. Delete it to run again."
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

mkdir -p results/records_3x3 results/figures/m7_3x3 \
  checkpoints/ppo_independent checkpoints/ppo_shared checkpoints/ppo_neighbors

TIMESTEPS=102400
N_ENVS=5
N_STEPS=1024
BATCH=256
MAX_JOBS=3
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

# Run up to MAX_JOBS background commands; wait when the pool is full.
# Usage: queue_job <command...>   then  flush_jobs
_job_pids=""
_job_count=0

queue_job() {
  "$@" &
  _job_pids="${_job_pids} $!"
  _job_count=$((_job_count + 1))
  if [[ "${_job_count}" -ge "${MAX_JOBS}" ]]; then
    # shellcheck disable=SC2086
    wait_pids ${_job_pids}
    _job_pids=""
    _job_count=0
  fi
}

flush_jobs() {
  if [[ -n "${_job_pids}" ]]; then
    # shellcheck disable=SC2086
    wait_pids ${_job_pids}
  fi
  _job_pids=""
  _job_count=0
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
  grep -q "\"requested_timesteps\": ${TIMESTEPS}" "${sidecar}" \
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
  work="results/work_m7/${kind}/${scenario}/seed-${seed}"
  mkdir -p "${work}"
  uv run signalflow-train \
    --algorithm "${algorithm}" \
    --scenario "${scenario}" \
    --timesteps "${TIMESTEPS}" \
    --reward time_loss \
    --n-envs "${N_ENVS}" \
    --n-steps "${N_STEPS}" \
    --batch-size "${BATCH}" \
    --seed "${seed}" \
    --out-dir "checkpoints/${kind}/${scenario}"
}

unfinished_seeds() {
  kind="$1"
  scenario="$2"
  seed=0
  found=""
  while [[ "${seed}" -le 2 ]]; do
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

pair_seeds() {
  algorithm="$1"
  scenario="$2"
  kind="$3"
  shift 3
  while [[ "$#" -ge 2 ]]; do
    train_one "${algorithm}" "${scenario}" "${kind}" "$1" &
    first=$!
    sleep 2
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
  balanced=$(unfinished_seeds "${kind}" grid_3x3-balanced)
  rush=$(unfinished_seeds "${kind}" grid_3x3-rush_ew)
  if [[ -n "${balanced}" && -n "${rush}" ]]; then
    # shellcheck disable=SC2086
    train_seeds "${algorithm}" grid_3x3-balanced "${kind}" ${balanced} &
    first=$!
    sleep 2
    # shellcheck disable=SC2086
    train_seeds "${algorithm}" grid_3x3-rush_ew "${kind}" ${rush} &
    second=$!
    wait_pids "${first}" "${second}"
  elif [[ -n "${balanced}" ]]; then
    # shellcheck disable=SC2086
    pair_seeds "${algorithm}" grid_3x3-balanced "${kind}" ${balanced}
  elif [[ -n "${rush}" ]]; then
    # shellcheck disable=SC2086
    pair_seeds "${algorithm}" grid_3x3-rush_ew "${kind}" ${rush}
  fi
}

echo "=== baselines ==="
for scenario in grid_3x3-balanced grid_3x3-rush_ew; do
  queue_job uv run signalflow-eval \
    --scenario "${scenario}" \
    --baselines \
    --out-dir results/records_3x3 \
    --work-dir "results/work_m7/baselines/${scenario}"
done
flush_jobs

echo "=== zero-shot 2x2 -> 3x3 ==="
for scenario in grid_3x3-balanced grid_3x3-rush_ew; do
  demand="${scenario#grid_3x3-}"
  source="grid_2x2-${demand}"
  for kind in ppo_shared ppo_neighbors; do
    ckpts=""
    seed=0
    while [[ "${seed}" -le 4 ]]; do
      pt="checkpoints/${kind}/${source}/seed-${seed}.pt"
      if [[ -f "${pt}" ]]; then
        ckpts="${ckpts} --checkpoint ${pt}"
      fi
      seed=$((seed + 1))
    done
    if [[ -z "${ckpts}" ]]; then
      echo "missing 2x2 checkpoints for ${kind} ${source}" >&2
      exit 1
    fi
    # shellcheck disable=SC2086
    queue_job uv run signalflow-eval \
      --scenario "${scenario}" \
      --controller "${kind}" \
      --allow-transfer \
      ${ckpts} \
      --out-dir results/records_3x3 \
      --work-dir "results/work_m7/zeroshot/${kind}/${scenario}"
  done
done
flush_jobs

echo "=== train 3x3 arms ==="
run_wave independent
run_wave shared
run_wave neighbors

echo "=== held-out 3x3-trained policies ==="
for scenario in grid_3x3-balanced grid_3x3-rush_ew; do
  for kind in ppo_independent ppo_shared ppo_neighbors; do
    queue_job uv run signalflow-eval \
      --scenario "${scenario}" \
      --controller "${kind}" \
      --out-dir results/records_3x3 \
      --work-dir "results/work_m7/eval/${kind}/${scenario}"
  done
done
flush_jobs

uv run signalflow-report \
  --records results/records_3x3 \
  --scenario-prefix grid_3x3 \
  --arm independent=checkpoints/ppo_independent \
  --arm shared=checkpoints/ppo_shared \
  --arm neighbors=checkpoints/ppo_neighbors \
  --write-figures \
  --figures results/figures/m7_3x3 | tee results/heldout_grid_3x3.md

git add results/records_3x3 results/heldout_grid_3x3.md results/figures/m7_3x3
for kind in ppo_independent ppo_shared ppo_neighbors; do
  for scenario in grid_3x3-balanced grid_3x3-rush_ew; do
    dir="checkpoints/${kind}/${scenario}"
    if [[ -d "${dir}" ]]; then
      git add -f "${dir}"
    fi
  done
done
if ! git diff --cached --quiet; then
  git commit -m "Add Milestone 7 3x3 checkpoints and held-out table."
fi
git push -u origin "${branch}"

end=$(date +%s)
wall=$((end - start))
echo "wall_seconds=${wall}"
printf 'wall_seconds=%s\ntimesteps=%s\nseeds=0,1,2\nratio_note=linux_smoke_3x3_over_2x2_approx_1.84_to_2.38\n' \
  "${wall}" "${TIMESTEPS}" > results/m7_3x3.done
git add results/m7_3x3.done
git commit -m "Record the Milestone 7 3x3 Mac wall time."
git push -u origin "${branch}"
