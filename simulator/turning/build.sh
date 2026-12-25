#!/bin/sh
# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
# builds next to the old library and then swaps it in, so runs that use the old one are not disturbed
set -e; cd "$(dirname "$0")"
gcc -Ofast -march=native -mprefer-vector-width=512 -fPIC -Wall -Wextra -c anet.c -o anet.o
gcc -O3 -march=native -ffp-contract=off -fPIC -Wall -Wextra -c tl.c -o tl.o
gcc -shared -o libtl.new.so tl.o anet.o -lm && mv libtl.new.so libtl.so
