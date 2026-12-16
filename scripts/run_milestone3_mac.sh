#!/usr/bin/env bash
# Full Milestone 3 run for an Apple M2 Pro (10 cores, 32 GB).
#
# SignalFlow scores SUMO 1.29.0 from the eclipse-sumo wheel. The training code
# overwrites SUMO_HOME to that wheel, so a Homebrew SUMO does not change the
# trips. Homebrew is installed below because a system `sumo` is useful for
# inspection, and so SUMO_HOME is set in the shell before Python starts.
#
# On a 4-core Linux box, one 150,000-step seed with 4 environments took
# 164 to 187 seconds. This script trains the two scenarios at the same time,
# each with 4 environments (8 SUMO processes on 10 cores). Wall time is about
# three seeds long if the Mac holds a similar pace, on the order of 10 minutes,
# plus held-out evaluation. Evaluation there was a few seconds per simulated
# hour. Fifty episodes (2 scenarios, 5 controllers, 5 seeds) is a few minutes.
# Those are Linux measurements, not a timed Mac run.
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
# The venv is .venv. Activate it if you want a bare `python`; the commands
# below use `uv run`, which uses that environment and the lockfile.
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
