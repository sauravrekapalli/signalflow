#!/usr/bin/env bash
# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
# One training run of the networks in checkpoints/comparisons/streets, on 4 cores: about 75 minutes.
#   uv run --with libsumo==1.29.0 bash simulator/streets/train.sh SEED
# It starts from the network that ../straight/train.sh writes for the same seed. Run again, it goes on after the last finished round.
set -euo pipefail
seed="$1"; export OMP_WAIT_POLICY=PASSIVE
cd "$(dirname "$0")"; mkdir -p logs runs
start="${START_NET:-../straight/runs/slow-10-${seed}.pt}"
[[ -f "${start}" ]] || { echo "missing ${start}: run ../straight/train.sh ${seed} first" >&2; exit 2; }
sh build.sh
# inputs and network against a second implementation, and the simulator against SUMO car by car. Stops here if they differ
python check_inputs.py
python replay.py 8 4 600 | tee logs/replay.txt | tail -1
python -c "n = open('logs/replay.txt').read().split('TOTAL')[1].split(); assert int(n[0]) > 5e5 and int(n[6]) <= 1e-5 * int(n[0]), 'the simulator does not match SUMO'"
grep -qs "^DONE" "logs/streets-${seed}.log" || python train.py --name "streets-${seed}" --seed "${seed}" --init "${start}" --ref "${start}" --resume 1 \
  --blocks split,dist,bins,outfar,sig2,flow,habit --wide 128 128 --library "libs/library-1.json,libs/long-1.json,libs/long-2.json,libs/long-3.json" --rhythm 9 22 --fair 0.05 --iters "${ROUNDS:-36}" --n "${EXAMPLES:-100e3}" >>"logs/streets-${seed}.log" 2>&1
python export_repo.py "runs/streets-${seed}.pt" "runs/repo-${seed}.pt"
