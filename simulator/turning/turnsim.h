// SPDX-License-Identifier: EPL-2.0
// Copyright (C) 2001-2026 German Aerospace Center (DLR) and others.
// Translated from and changed after Eclipse SUMO 1.29.0 (https://eclipse.dev/sumo), December 2026, by Saurav Rekapalli.
// See ../README.md for what was changed and ../LICENSE for the terms.
// Copy of SUMO 1.29 (Euler step 1 s, Krauss, one lane per road) for networks with traffic lights and turning cars.
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define VMAX 13.89
#define ACC 2.6
#define DEC 4.5
#define EDEC 9.0
#define LEN 5.0
#define MINGAP 2.5
#define LGAP 7.5
#define EPS 0.001
#define PEPS 0.1
#define SEPS 0.0001
#define VIS 4.5
#define HALT 0.1
#define ML 340     // lanes
#define MK 460     // links
#define MJ 16      // junctions
#define MF 12      // foe lanes per link
#define MFL 10     // foe links per link
#define MV 2600    // cars on the road at once
#define MN 192     // networks in memory at once
#define MIT 14     // links a car looks ahead to
#define MREG 8     // of which it registers at most this many
#define NEVER INT_MAX
enum { ENTRY = 1, EXIT = 2, INNER = 4, EXIT_AFTER = 8, CONT = 16, HASFOES = 32 };

typedef struct { int16_t lane; uint8_t flag, st, ss, cont, diff; double lbc, cw, fcw, flbc, fdc; } Foe;
typedef struct {
  int16_t from, to, via, ib, tl, idx, entry; uint8_t bits; char state; double len, sag;
  int16_t nfl, nfo, fl[MFL]; Foe foe[MF];
} Link;
typedef struct {
  int nl, nk, nj, ne;                     // lanes, links, junctions, entry lanes
  double len[ML], vm[ML]; uint8_t in[ML], nout[ML]; int16_t out[ML][3], pred[ML], jun[ML], lentry[ML], srank[ML], num[ML], bynum[ML];
  int16_t road[MJ][4];                    // the four streets into a junction, in link order (from the top, right, bottom, left)
  int16_t entry[4 * MJ];
  uint8_t resp[12][12];
  Link link[MK];
} Net;

typedef struct { double as, ls, ab, dist; int at, lt; int16_t link, next; uint8_t pass; } Reg;
typedef struct {
  double pos, v, loss, sf, back; uint64_t key, moves;
  int car, rank, wait, et, ety, ect; int16_t lane, ahead, behind, fur[3]; uint8_t nfur, k, stuck, nreg;
  float late;                             // seconds this car waited before it could enter
  Reg reg[MREG];
} Veh;
typedef struct { int16_t rear, front, n, np, part[4]; } Lane;
typedef struct { int depart, rank; uint64_t key, moves; double sf; } Car;   // one row of the hour's traffic
typedef struct {
  int net, time, nact, nfree, high, on, done, lost;
  char sig[MJ][12];
  Lane ln[ML]; int16_t act[ML]; uint8_t active[ML], changed[ML]; int16_t head[MK];
  const Car *cars[4 * MJ]; int ncar[4 * MJ], next[4 * MJ]; const int *id[4 * MJ];   // traffic per entry lane, in order of departure
  double sigma; float *trip, *delay;                                                 // per car: time loss on the road, wait before it could enter
  double jloss[MJ];
  int came[ML];                                                                      // cars that have entered each lane so far
  int16_t freev[MV]; Veh veh[MV];
} Env;
extern Net NETS[MN];
extern double SLOW;                       // training goal: a second lost counts 1 + SLOW x (seconds this car has lost so far). 0 is the plain delay
void ts_second(Env *e);
