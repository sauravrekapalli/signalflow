#!/usr/bin/env bash
# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
# One training run of the networks in checkpoints/comparisons/turning, on 4 cores: about 2 h 30 min.
#   uv run bash simulator/turning/train.sh SEED
# Run again, it skips finished stages and goes on after the last finished round.
set -euo pipefail
seed="$1"; export OMP_WAIT_POLICY=PASSIVE
cd "$(dirname "$0")"; mkdir -p logs runs
sh build.sh
# the C network against torch, and the simulator against SUMO trip by trip. Stops here if they differ
python check.py; python pipcheck.py 6
grep -qs "^DONE" "logs/ppo-${seed}.log" || python ppo.py --name "ppo-${seed}" --seed "${seed}" --threads 4 --iters "${PPO_ITERS:-80}" --evals 7 --resume 1 >>"logs/ppo-${seed}.log" 2>&1
grep -qs "^DONE" "logs/any-${seed}.log" || python cmp.py --name "any-${seed}" --seed "${seed}" --init "runs/ppo-${seed}.pt" --resume 1 --iters "${ROUNDS:-44}" --n "${EXAMPLES:-60e3}" >>"logs/any-${seed}.log" 2>&1
python export_repo.py "runs/any-${seed}.pt" "runs/repo-${seed}.pt"
