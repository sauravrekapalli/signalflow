#!/usr/bin/env bash
# Retrain Milestone 3.5 on an Apple M2 Pro (10 cores, 32 GB). macOS bash 3.2.
#
# The observation now includes elapsed green. The Milestone 3 zips do not, and
# signalflow-eval refuses them. This script overwrites those checkpoints and
# rewrites results/heldout.md. It does not commit.
#
# SignalFlow scores SUMO 1.29.0 from the eclipse-sumo wheel. Training overwrites
# SUMO_HOME to that wheel, so a Homebrew SUMO does not change the trips.
# Homebrew is installed so a system sumo exists for inspection.
#
# Reward, 150000 steps, and 4 environments are unchanged. On a 4-core Linux
# box, one 150000-step seed took 164 to 187 seconds. This script trains the
# two scenarios at the same time (8 SUMO processes). Wall time is about three
# seeds long if the Mac holds that pace, on the order of 10 minutes, plus a
# few minutes for 50 held-out episodes. Those are Linux measurements.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v brew >/dev/null 2>&1; then
  echo "Install Homebrew first: https://brew.sh" >&2
  exit 1
fi

brew tap dlr-ts/sumo
brew install sumo
SUMO_PREFIX="$(brew --prefix sumo)"
export SUMO_HOME="${SUMO_PREFIX}/share/sumo"
if [[ ! -x "${SUMO_HOME}/bin/sumo" && ! -x "${SUMO_PREFIX}/bin/sumo" ]]; then
  echo "SUMO_HOME=${SUMO_HOME} has no sumo binary. Check the brew caveats." >&2
  exit 1
fi
echo "Shell SUMO_HOME=${SUMO_HOME}"
echo "Python will replace SUMO_HOME with the eclipse-sumo 1.29.0 wheel."

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # shellcheck disable=SC1091
  source "${HOME}/.local/bin/env"
fi

uv sync
uv run sumo --version

mkdir -p results/records results/figures checkpoints/ppo

uv run signalflow-train \
  --scenario single-balanced \
  --timesteps 150000 \
  --reward delta \
  --n-envs 4 \
  --out-dir checkpoints/ppo/single-balanced &
pid_balanced=$!

uv run signalflow-train \
  --scenario single-rush_ew \
  --timesteps 150000 \
  --reward delta \
  --n-envs 4 \
  --out-dir checkpoints/ppo/single-rush_ew &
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
done

uv run signalflow-report --write-figures | tee results/heldout.md

echo "Checkpoints: checkpoints/ppo/<scenario>/seed-{0,1,2}.zip"
echo "Curves:      checkpoints/ppo/<scenario>/seed-{0,1,2}.curve.json"
echo "Records:     results/records/<scenario>/{fixed_time,fixed_tuned,max_pressure,random,ppo}.json"
echo "Table:       results/heldout.md"
echo "Figures:     results/figures/learning-<scenario>.png"
echo "Commit those paths. Do not retype the table."
