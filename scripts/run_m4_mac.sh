#!/usr/bin/env bash
# Train from-scratch PPO on an Apple M2 Pro (10 cores, 32 GB). macOS bash 3.2.
#
# SUMO comes from the eclipse-sumo wheel that `uv sync` installs. The training
# code points SUMO_HOME at that wheel. Homebrew is not used.
#
# The script trains ppo_scratch on both single-intersection scenarios at the
# same time, four environments each (8 SUMO processes). Algorithm seeds 0, 1,
# and 2 run one after another inside each scenario. It then scores the four
# baselines, the existing Stable-Baselines3 checkpoints in checkpoints/ppo, and
# the new checkpoints. It writes results/heldout.md and overlay figures. It
# does not commit.
#
# On a 4-core Linux box, one 150000-step Stable-Baselines3 seed took 164 to 187
# seconds, and SUMO was the cost. This is the same step budget and the same
# parallelism, so wall time is about three seeds long if the Mac keeps that
# pace, on the order of 10 minutes, plus a few minutes for the held-out
# episodes. Those are Linux measurements, not a timed Mac run.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # shellcheck disable=SC1091
  source "${HOME}/.local/bin/env"
fi

uv sync
uv run sumo --version

mkdir -p results/records results/figures checkpoints/ppo_scratch

uv run signalflow-train \
  --algorithm scratch \
  --scenario single-balanced \
  --timesteps 150000 \
  --reward delta \
  --n-envs 4 \
  --out-dir checkpoints/ppo_scratch/single-balanced &
pid_balanced=$!

uv run signalflow-train \
  --algorithm scratch \
  --scenario single-rush_ew \
  --timesteps 150000 \
  --reward delta \
  --n-envs 4 \
  --out-dir checkpoints/ppo_scratch/single-rush_ew &
pid_rush=$!

fail=0
wait "${pid_balanced}" || fail=1
wait "${pid_rush}" || fail=1
if [[ "${fail}" -ne 0 ]]; then
  echo "Training failed." >&2
  exit 1
fi

for scenario in single-balanced single-rush_ew; do
  uv run signalflow-eval \
    --scenario "${scenario}" \
    --baselines \
    --out-dir results/records
  uv run signalflow-eval \
    --scenario "${scenario}" \
    --controller ppo \
    --out-dir results/records
  uv run signalflow-eval \
    --scenario "${scenario}" \
    --controller ppo_scratch \
    --out-dir results/records
done

uv run signalflow-report \
  --write-figures \
  --checkpoints checkpoints/ppo \
  --scratch-checkpoints checkpoints/ppo_scratch | tee results/heldout.md

echo "Scratch checkpoints: checkpoints/ppo_scratch/<scenario>/seed-{0,1,2}.pt"
echo "Curves:              checkpoints/ppo_scratch/<scenario>/seed-{0,1,2}.curve.json"
echo "Records:             results/records/<scenario>/{fixed_time,fixed_tuned,max_pressure,random,ppo,ppo_scratch}.json"
echo "Table:               results/heldout.md"
echo "Overlay figures:     results/figures/learning-<scenario>.png"
echo "Commit those paths. Do not retype the table."
