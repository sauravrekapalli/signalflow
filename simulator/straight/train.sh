#!/usr/bin/env bash
# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
# One training run of the networks in checkpoints/comparisons/green10 (or green7 with GREEN=7), on 4 cores: about 2 h.
#   uv run bash simulator/straight/train.sh SEED
# Finished stages are skipped when it runs again. Do not run both values of GREEN at once in one checkout: they share the built files.
set -euo pipefail
seed="$1"; export GREEN="${GREEN:-10}"; run="${GREEN}-${seed}"; export OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
cd "$(dirname "$0")"; mkdir -p logs runs
sh build.sh
python check.py   # inputs, network and rewards against the project's environment in SUMO. Stops here if they differ
finished() { grep -qs "^DONE" "logs/$1.log"; }
demands=balanced,rush_ew,shifting
# 1. PPO on 2x2 with perfect drivers, 512 simulated hours
finished "ppo-${run}" || VECLIB=obs3.so python ppo2.py --name "ppo-${run}" --seed "${seed}" --demand "${demands}" \
  --net repo --mode 5 --relative 0 --all 0 --hidden 64 128 --act tanh --envs 32 --steps 3600 --batch 4096 --epochs 4 \
  --lr 1e-3 --lr_end 1e-4 --ent .01 --ent_end .001 --gamma .995 --lam .975 --nbr .5 --pool 0 --total "${PPO_SECONDS:-1843200}" --evals 4 --dev 24 \
  >"logs/ppo-${run}.log" 2>&1
# 2. Simulated comparisons on 2x2 (60 s ahead) and 3x3 (90 s ahead), half of the hours with imperfect drivers
compare() { python exact2.py --speeds 1 --N 2,3 --share 0.4 1.0 --H 60 90 --n "${EXAMPLES:-100e3}" --p 0.15 --keep 10 --passes 2 --lr_end 4e-5 --ema 0.998 --threads 4 "$@"; }
export DRV=0.5,0.1 MIX=0.5
finished "both-${run}" || compare --name "both-${run}" --init "runs/ppo-${run}.pt" --seed "${seed}" --iters "${ROUNDS:-40}" --lr 6e-4 >"logs/both-${run}.log" 2>&1
# 3. The same with more weight on cars that have already lost much time
finished "slow-${run}" || FAIR=0.05 compare --name "slow-${run}" --init "runs/both-${run}.pt" --seed "$((50 + seed))" --iters "${SLOW_ROUNDS:-16}" --lr 4e-4 --warm 0 >"logs/slow-${run}.log" 2>&1
python to_repo.py "runs/slow-${run}.pt" "runs/green${GREEN}" "${seed}"
