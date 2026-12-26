#!/bin/sh
# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
# Builds any.so. No fast math in anything that moves cars. (Tried: a build guided by a recorded run. Same results, not faster.)
set -e
cd "$(dirname "$0")"; W=$(mktemp -d)
gcc -Ofast -march=native -fPIC -c net6.c -o "$W/net6.o"
gcc -O3 -march=native -ffp-contract=off -fPIC -Wall -Wno-misleading-indentation -Wno-unused-function -c roll.c -o "$W/roll.o"
gcc -shared -o "$W/any.so" "$W/roll.o" "$W/net6.o" -lmvec -lm; mv "$W/any.so" any.so; rm -r "$W"   # moved into place, so that running programs keep the old file
