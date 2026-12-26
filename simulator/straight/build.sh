#!/bin/sh
# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
# GREEN is the shortest green in seconds: 10 (default) or 7.
set -e
cd "$(dirname "$0")"
for f in net3 net4 net6; do gcc -Ofast -march=native -fPIC -c $f.c -o $f.o; done
gcc -O3 -march=native -ffp-contract=off -fPIC -DMIN_GREEN="${GREEN:-10}" -c roll9.c -o roll9.o; gcc -shared -o roll9.so roll9.o net3.o net4.o net6.o -lmvec -lm
gcc -O3 -march=native -ffp-contract=off -fPIC -DMIN_GREEN="${GREEN:-10}" -shared -o obs3.so obs3.c -lm; gcc -O3 -march=native -ffp-contract=off -fPIC -DMIN_GREEN="${GREEN:-10}" -shared -o fastsim.so fastsim2.c -lm
