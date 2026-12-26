// SPDX-License-Identifier: EPL-2.0
// Copyright (C) 2001-2026 German Aerospace Center (DLR) and others.
// Translated from and changed after Eclipse SUMO 1.29.0 (https://eclipse.dev/sumo), December 2026, by Saurav Rekapalli.
// See ../README.md for what was changed and ../LICENSE for the terms.
// Exact-as-practical copy of SUMO 1.29 (Euler step 1 s, Krauss) for grids of streets in which every street has its own length.
// Every road is one lane, straight only, so each corridor is an independent queue given the lights. From ../straight/fastsim2.c.
// New: a grid has nx columns and ny rows of lights (1 to MAXK each), the layout belongs to each environment, and cars that wait outside because the
// first street is full are counted.
#include <math.h>
#include <stdint.h>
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
#define MAXK 5              // lights along one street
#define MAXJ (MAXK * MAXK)
#define MAXC (4 * MAXK)
#define MAXL (2 * MAXK + 1)
#define MAXV 300
#define MAXDEP 1400
#define MIN_GREEN 10
#define MAX_GREEN 60
#define YELLOW 4
#define FLOW_TAU 180.0
#define CLEAR 38.5            // a car can stop from full speed within 28.6 m, plus a car length, the smallest gap and the metre kept to a stop line

typedef struct { double pos, v, loss, top; int lane; int wait; int depart; int late; } Veh;   // top: the speed this driver wants on this road

typedef struct {
  Veh veh[MAXV];           // front (oldest) to back
  int n;
  int dep[MAXDEP]; int nd, di, due;   // scheduled departures, the next one to enter, the first one that is still to come
} Road;

typedef struct {
  int phase, elapsed, yellow;     // phase: 0 NS, 1 EW. During yellow phase is the origin and yellow counts remaining seconds.
  int last[2];                    // how long its last finished green was, for each phase. 0 before the first one
} Light;

typedef struct {
  int nx, ny, nj, nc;
  int K[MAXC];                     // lights on corridor c
  double L[MAXC][MAXL];            // lane lengths, street and junction in turn
  double S[MAXC][MAXK];            // from the start of the corridor to its k-th stop line
  double B[MAXC][MAXL];            // from the start of the corridor to the start of lane l
  int cj[MAXC][MAXK];              // junction of the k-th light on corridor c
  int axis[MAXC];                  // 0 NS, 1 EW
  int dir[MAXC];                   // N E S W = 0 1 2 3
  int cor[MAXJ][4], k[MAXJ][4];    // corridor of approach d at junction j, and the light's place along it
  int nb[MAXJ][4];                 // neighbour in direction of travel d, or -1
} Geo;

typedef struct {
  const Geo *g;
  int nj, nc, time, horizon;
  Road road[MAXC];
  Light light[MAXJ];
  double done_loss, late; int done_n;   // late: seconds that cars waited outside
  double sigma, sdev; uint64_t key; int base[MAXC];   // imperfect drivers: see drivers below. base: departures dropped by env_copy
  float *trip; int trip_cap;       // per finished car: time loss, seconds it waited outside, corridor
  float flow[MAXC][MAXK];   // cars per second entering each street, exponential average over FLOW_TAU
} Env;

#define JUNCTION 14.40   // length of a junction, 7.20 of it taken from the street on each side
size_t geo_size(void) { return sizeof(Geo); }
// ew[row][0..nx], ns[column][0..ny]: street lengths from light to light in metres, west to east and south to north, the roads at the edge included
void geo_set(Geo *g, int nx, int ny, const double *ew, const double *ns) {
  memset(g, 0, sizeof(Geo)); g->nx = nx; g->ny = ny; g->nj = nx * ny; g->nc = 2 * (nx + ny);
  // junction id = column * ny + row, matching A0, A1, .. B0, ..
  int c = 0;
  for (int i = 0; i < ny; i++, c++) { g->K[c] = nx; g->axis[c] = 1; g->dir[c] = 1; for (int k = 0; k < nx; k++) g->cj[c][k] = k * ny + i; }              // east, row i
  for (int i = 0; i < nx; i++, c++) { g->K[c] = ny; g->axis[c] = 0; g->dir[c] = 0; for (int k = 0; k < ny; k++) g->cj[c][k] = i * ny + k; }              // north, column i
  for (int i = 0; i < nx; i++, c++) { g->K[c] = ny; g->axis[c] = 0; g->dir[c] = 2; for (int k = 0; k < ny; k++) g->cj[c][k] = i * ny + (ny - 1 - k); }   // south, column i
  for (int i = 0; i < ny; i++, c++) { g->K[c] = nx; g->axis[c] = 1; g->dir[c] = 3; for (int k = 0; k < nx; k++) g->cj[c][k] = (nx - 1 - k) * ny + i; }   // west, row i
  for (int j = 0; j < g->nj; j++) for (int d = 0; d < 4; d++) g->nb[j][d] = -1;
  for (c = 0; c < g->nc; c++) {
    int K = g->K[c], d = g->dir[c], i = c < ny ? c : c < ny + nx ? c - ny : c < ny + 2 * nx ? c - ny - nx : c - ny - 2 * nx;
    const double *street = d & 1 ? ew + i * (nx + 1) : ns + i * (ny + 1); double at = 0;
    for (int l = 0; l < 2 * K + 1; l++) {
      double x = JUNCTION; if (!(l & 1)) { x = street[d == 0 || d == 1 ? l / 2 : K - l / 2] - ((l == 0) + (l == 2 * K) == 0 ? JUNCTION : JUNCTION / 2); x = round(x * 100) / 100; }   // SUMO writes lengths in centimetres
      g->L[c][l] = x; g->B[c][l] = at; at += x; if (!(l & 1) && l / 2 < K) g->S[c][l / 2] = at;
    }
    for (int k = 0; k < K; k++) { int j = g->cj[c][k]; g->cor[j][d] = c; g->k[j][d] = k; if (k + 1 < K) g->nb[j][d] = g->cj[c][k + 1]; }
  }
}
void geo_get(const Geo *g, double *L, double *S) { memcpy(L, g->L, sizeof(g->L)); memcpy(S, g->S, sizeof(g->S)); }

static inline double brakegap(double v, double tau) {
  int s = (v >= DEC) + (v >= 2 * DEC) + (v >= 3 * DEC);   // whole seconds of braking. No car is faster than 4 DEC
  return (s * v - DEC * s * (s + 1) / 2) + v * tau;
}
static inline double emergency(double gap, double v, double pv, double pd) {
  if (gap <= 0.) return EDEC;
  double pb = 0.5 * pv * pv / pd;
  double b1 = 0.5 * v * v / (gap + pb);
  if (b1 <= pd) return b1;
  return 0.5 * (v * v - pv * pv) / gap;
}
static inline double safestop_euler(double gap) {  // headway 1 s, decel DEC
  double g = gap - EPS;
  if (g < 0.) return 0.;
  if (g > 30.) return 100.;   // more than any car drives. The callers cap it
  // the most seconds n of full braking that fit into g: DEC * n * (n + 1) / 2 <= g. SUMO finds n with a square root
  double n = (g >= DEC) + (g >= 3 * DEC) + (g >= 6 * DEC);
  double h = 0.5 * n * (n - 1) * DEC + n * DEC;
  return n * DEC + (g - h) / (n + 1);
}
static inline double nextmax(double v, double top) { double x = v + ACC; return x < top ? x : top; }

// ---- imperfect drivers, as SUMO does them: every car draws a speed factor N(1, sdev) (vType maxSpeed caps it at the limit), and after the
// safe speed is known it loses a random part of up to sigma of its acceleration, every second. The draws depend only on the traffic, the car and
// the second, so two branches of one state share them. sigma = sdev = 0 leaves the simulation as it was.
static double G_sigma = 0, G_sdev = 0;
void fs_drivers(double sigma, double sdev) { G_sigma = sigma; G_sdev = sdev; }
static inline double draw(uint64_t key, uint64_t c, uint64_t car, uint64_t t) {
  uint64_t z = key + c * 0x9E3779B97F4A7C15ull + car * 0xBF58476D1CE4E5B9ull + t * 0xD6E8FEB86659FD93ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31; return (z >> 11) * (1.0 / 9007199254740992.0);
}
static inline double wanted(double sdev, uint64_t key, int c, int car) {
  if (sdev <= 0) return VMAX;
  double f = 1 + sdev * sqrt(-2 * log(1 - draw(key, c, car, 1000001))) * cos(6.283185307179586 * draw(key, c, car, 1000002));
  if (f < 0.2) f = 0.2; return f < 1 ? f * VMAX : VMAX;
}
static inline double dawdle(double v, double sigma, double r) { v -= sigma * (v < ACC ? v : ACC) * r; return v > 0 ? v : 0; }
static inline double stopspeed(double v, double gap, double limit) {
  double x = safestop_euler(gap);
  double od = v - x;
  if (od > DEC + EPS) {
    double sd = 1.2 * emergency(gap, v, 0., 1.);
    if (sd < DEC) sd = DEC;
    if (sd > od) sd = od;
    x = v - sd; if (x < 0) x = 0;
  }
  double m = nextmax(v, limit);
  return x < m ? x : m;
}
static inline double safefollow(double gap, double v, double pv, int ins) {
  double x;
  if (gap >= 0) x = safestop_euler(gap + brakegap(pv, 0));
  else { x = v - EDEC; if (x < 0) x = 0; }
  if (!ins) {
    double od = v - x;
    if (od > DEC + EPS) {
      double sd = 1.2 * emergency(gap, v, pv, DEC);
      if (sd < DEC) sd = DEC;
      if (sd > od) sd = od;
      x = v - sd; if (x < 0) x = 0;
    }
  }
  return x;
}

typedef struct { double pass, wait, dist, space; int link, req, stopped; } Item;  // link: 0 none, 1 entry, 2 exit

// the speed after the next second, once the rules have given the safe speed vs
static inline double settle(const Env *e, const Veh *q, int c, double maxV, double vs, double vsmin) {
  const double v = q->v;
  if (vs + EPS < vsmin) vsmin = vs;
  // finalize
  double vme = v - EDEC; if (vme < 0) vme = 0;
  double a = vs > vme ? vs : vme;
  double vmin = v - DEC; if (vmin < 0) vmin = 0;
  if (a < vmin) vmin = a;
  double top = q->top > vs ? q->top : vs;
  double vm = top < maxV ? top : maxV; if (vs < vm) vm = vs;
  if (vm < vmin) vm = vmin;
  if (e->sigma > 0) { double x = dawdle(vm, e->sigma, draw(e->key, c, q->depart, e->time)); vm = x > vmin ? x : vmin; if (vm > 0 && vm < vsmin) vm = vsmin; }
  if (fabs(vm) < SEPS) vm = 0;
  return vm < 0 ? 0 : vm;
}

static double plan(const Env *e, const Road *r, int c, int i, int nfront, int *wait) {
  const Geo *geo = e->g; const double *G_L = geo->L[c]; const int G_nl = 2 * geo->K[c] + 1, *G_cj = geo->cj[c], G_axis = geo->axis[c];
  const Veh *q = &r->veh[i];
  const Veh *p = i > 0 ? &r->veh[i - 1] : 0;
  double v = q->v, maxV = nextmax(v, q->top), vv = maxV;
  // Two common cases that need no look ahead. They give exactly what the full rules below give.
  if (p && p->lane == q->lane && v == 0 && p->v == 0 && !(q->lane & 1) && q->lane < G_nl - 1 && p->pos - LEN - q->pos - MINGAP < EPS + .5 * SEPS) { *wait = 1; return settle(e, q, c, maxV, 0, -1); }   // standing in a queue
  if (q->lane == G_nl - 1 || G_L[q->lane] - q->pos > CLEAR) {   // past the last light, or so far from the next one that neither it nor what is behind it matters
    if (p && p->lane == q->lane) { double f = safefollow(p->pos - LEN - q->pos - MINGAP, v, p->v, 0); if (f < vv) vv = f; }
    if (q->lane == G_nl - 1 || (vv >= DEC && vv >= v)) { *wait = 0; return settle(e, q, c, maxV, vv, -1); }
    vv = maxV;
  }
  double free_v = nextmax(v, VMAX), dist = free_v + brakegap(free_v, 1.0);
  int l0 = q->lane, lane = l0;
  double seen = G_L[lane] - q->pos, sNon = 0, sInt = (lane & 1) ? seen : 0;
  int hadNon = 0;
  Item it[MAXL + 1]; int n = 0;
  double bd = brakegap(v, 0);
  int state0 = 0;
  while (1) {
    if (p) {
      double back = 1e9; int on = 0;
      if (p->lane == lane) { back = p->pos - LEN; on = 1; }
      else if (p->lane > lane) {
        double left = LEN - p->pos;
        for (int l = p->lane - 1; l > lane && left > 0; l--) left -= G_L[l];
        if (left > 0) { back = G_L[lane] - left; on = 1; }
      }
      if (on) {
        double gap = lane == l0 ? back - q->pos - MINGAP : back + seen - G_L[lane] - MINGAP;
        double f = safefollow(gap, v, p->v, 0);
        double m = maxV; if (m < f) f = m;
        if (f < vv) vv = f;
      }
    }
    if (n) { if (vv < it[n - 1].wait) it[n - 1].wait = vv; }
    if (lane == G_nl - 1) { it[n].pass = it[n].wait = vv; it[n].link = 0; it[n].req = 0; it[n].dist = seen; it[n].space = 1000; it[n].stopped = 0; n++; break; }
    int entry = !(lane & 1), st = 0;  // 0 green, 1 yellow, 2 red
    if (entry) {
      const Light *L = &e->light[G_cj[lane / 2]];
      st = (L->phase == G_axis) ? (L->yellow ? 1 : 0) : 2;
    }
    if (n == 0) state0 = st;
    double lso = 1.0;
    if (seen >= bd && seen - bd < lso) lso = seen - bd;
    if (lso < PEPS) lso = PEPS;
    double sd = seen - lso; if (sd < 0) sd = 0;
    int req = vv > SEPS || ((l0 & 1) && n == 0);
    double ss = stopspeed(v, sd, q->top);
    Item *t = &it[n++];
    t->pass = vv; t->wait = ss < vv ? ss : vv; t->dist = seen; t->link = entry ? 1 : 2; t->req = req; t->space = 0; t->stopped = 0;
    if (st && seen >= bd) { t->req = 0; break; }
    if (!entry) hadNon = 1;
    double lim = LEN + sInt; if (lim < 25) lim = 25;
    if ((!req || vv <= 0 || seen > dist) && hadNon && sNon > lim) break;
    lane++;
    if (lane & 1) sInt += G_L[lane]; else sNon += G_L[lane];
    seen += G_L[lane];
  }
  // keep junctions clear when the road ahead is full
  if (!(it[0].link == 1 && it[0].req == 0 && n == 1)) {
    double space = -LGAP * nfront; int stopped = 0;
    int ln = l0;
    for (int k = 0; k < n; k++) {
      if (it[k].link == 0 || stopped) { if (!stopped) it[k].space += space; else it[k].space = space; continue; }
      ln = l0 + k + 1;  // lane entered by item k
      if (it[k].link == 1) {
        int cnt = 0;
        for (int a = i - 1; a >= 0; a--) { if (r->veh[a].lane == ln) cnt++; else if (r->veh[a].lane > ln) break; }
        space -= LGAP * cnt; it[k].space = space;
      } else {
        // last vehicle touching lane ln
        int a = i - 1; while (a >= 0 && r->veh[a].lane < ln) a--;
        if (a < 0) { space += G_L[ln]; it[k].space = space; }
        else {
          const Veh *last = &r->veh[a];
          if (last->lane > ln) {
            // may still touch ln with its back
            double left = LEN - last->pos; for (int l = last->lane - 1; l > ln && left > 0; l--) left -= G_L[l];
            space += G_L[ln]; it[k].space = space;
            if (left > 0 && last->wait) { stopped = 1; it[k].stopped = 1; }
          } else {
            double lens = 0, sp = -1; int f2 = 0;
            for (int b = a; b >= 0 && r->veh[b].lane == ln; b--) {
              if (r->veh[b].v < 0.1) { f2 = 1; sp = r->veh[b].pos - LEN + brakegap(r->veh[b].v, 1.0) - lens; break; }
              lens += LGAP;
            }
            if (!f2) sp = G_L[ln] - lens;
            space += sp;
            if (f2) { stopped = 1; it[k].stopped = 1; }
            it[k].space = space;
            if (last->wait) { stopped = 1; it[k].stopped = 1; }
          }
        }
      }
    }
    for (int k = n - 1; k > 0; k--) {
      Item *a = &it[k - 1], *b = &it[k];
      int leave = a->link == 2 || b->link == 0 || b->req;
      int opened = a->link != 0 && leave;
      int cont = (a->link == 0 || opened) && !a->stopped;
      if (!opened && a->link != 0) stopped = 1;
      if (cont) a->space = b->space;
    }
    if (stopped) {
      int rb = -1;
      for (int k = 0; k < n && rb < 0; k++) if (it[k].link == 1 && it[k].space - LGAP < 0) rb = k;
      if (rb != -1 && !(rb == 0 && (l0 & 1))) {
        for (int k = rb; k < n; k++) {
          if (it[k].link == 0) break;
          it[k].pass = it[k].wait;
          if (it[k].dist >= bd + PEPS) { if (it[k].link != 2 || !it[k - 1].req) it[k].req = 0; }
        }
      }
    }
  }
  // right of way
  double vs = 1e9, vsmin = -1; *wait = 0;   // vsmin: a car that is too close to stop for a yellow light does not dawdle below the speed that takes it over the line
  int canfast = v < DEC;
  for (int k = 0; k < n; k++) {
    if (it[k].link && it[k].req) {
      int st = 0;
      if (it[k].link == 1) { const Light *L = &e->light[G_cj[(l0 + k) / 2]]; st = (L->phase == G_axis) ? (L->yellow ? 1 : 0) : 2; }
      int canBrake = it[k].dist > bd || canfast;
      if (st == 1 && canBrake) { vs = it[k].wait; *wait = 1; break; }
      if (st != 2) {
        vs = it[k].pass;
        if (st == 1) { vsmin = nextmax(v, VMAX); if (it[k].dist + PEPS < vsmin) vsmin = it[k].dist + PEPS; if (vs < vsmin) vsmin = vs; }
        if (vs < DEC && vs <= it[k].wait && vs < maxV) *wait = 1;
      } else { vs = it[k].wait; *wait = 1; break; }
    } else {
      vs = it[k].wait;
      if (it[k].link) { if (vs < v) *wait = 1; else if (vs < 0.1) *wait = 1; }
      break;
    }
  }
  (void)state0;
  return settle(e, q, c, maxV, vs, vsmin);
}

static inline void light_advance(Light *L, int want) {
  if (L->yellow) { if (L->yellow > 1) L->yellow--; else { L->yellow = 0; L->phase ^= 1; L->elapsed = 0; } return; }
  int done = L->elapsed + 1;
  if ((want != L->phase && done >= MIN_GREEN) || done >= MAX_GREEN) { L->yellow = YELLOW; L->last[L->phase] = done; return; }
  L->elapsed = done;
}

// training goal: a second lost counts 1 + G_fair x (seconds this car has lost so far), so long waits weigh more. 0 is the plain time loss
static double G_fair = 0;
void fs_fair(double w) { G_fair = w; }
// one simulated second. jloss: seconds of time loss per junction (lane after the move), or NULL. A car that waits outside loses a second at the first light of its road
static void second(Env *e, const uint8_t *want, double *jloss) {
  const Geo *g = e->g;
  for (int c = 0; c < e->nc; c++) {
    Road *r = &e->road[c]; const double *G_L = g->L[c]; const int K = g->K[c], nl = 2 * K + 1;
    double nv[MAXV]; int wt[MAXV];
    int nf = 0;
    for (int i = 0; i < r->n; i++) {
      nf = (i > 0 && r->veh[i - 1].lane == r->veh[i].lane) ? nf + 1 : 0;
      nv[i] = plan(e, r, c, i, nf, &wt[i]);
    }
    int out = 0; int in[MAXK + 1] = {0};
    for (int i = 0; i < r->n; i++) {
      Veh *q = &r->veh[i];
      q->v = nv[i]; q->wait = wt[i]; q->pos += nv[i];
      while (q->lane < nl - 1 && q->pos > G_L[q->lane]) { q->pos -= G_L[q->lane]; q->lane++; if (!(q->lane & 1)) in[q->lane / 2]++; }
      double tl = (q->top - nv[i]) / q->top;
      q->loss += tl;
      if (jloss) { int k = (q->lane) / 2; if (k > K - 1) k = K - 1; jloss[g->cj[c][k]] += tl * (1 + G_fair * (q->loss + q->late)); }
      if (q->lane == nl - 1 && q->pos > G_L[q->lane] - PEPS) {
        e->done_loss += q->loss;
        if (e->trip && e->done_n < e->trip_cap) { float *t = e->trip + 3 * e->done_n; t[0] = (float)q->loss; t[1] = (float)q->late; t[2] = (float)c; }
        e->done_n++; out = i + 1;
      }
    }
    if (out) { memmove(r->veh, r->veh + out, sizeof(Veh) * (r->n - out)); r->n -= out; }
    if (r->di < r->nd && r->dep[r->di] <= e->time && r->n < MAXV) {
      int car = e->base[c] + r->di; double top = wanted(e->sdev, e->key, c, car), sp = top; int ok = 1;
      if (r->n && r->veh[r->n - 1].lane == 0) {
        const Veh *q = &r->veh[r->n - 1];
        double gap = q->pos - LEN - (LEN + PEPS) - MINGAP;
        if (gap < 0) ok = 0; else { double x = safefollow(gap, top, q->v, 1); if (x < sp) sp = x; }
      }
      if (ok) { Veh *q = &r->veh[r->n++]; q->pos = LEN + PEPS; q->v = sp; q->lane = 0; q->loss = 0; q->wait = 0; q->depart = car; q->top = top; q->late = e->time - r->dep[r->di]; r->di++; in[0]++; if (jloss) jloss[g->cj[c][0]] += (top - sp) / top; }
    }
    while (r->due < r->nd && r->dep[r->due] <= e->time) r->due++;
    if (r->due > r->di) { e->late += r->due - r->di; if (jloss) for (int i = r->di; i < r->due; i++) jloss[g->cj[c][0]] += 1 + G_fair * (e->time - r->dep[i]); }
    for (int k = 0; k < K; k++) e->flow[c][k] += (float)((in[k] - e->flow[c][k]) / FLOW_TAU);
  }
  for (int j = 0; j < e->nj; j++) light_advance(&e->light[j], want[j]);
  e->time++;
}

size_t fs_size(void) { return sizeof(Env); }

void fs_reset(Env *e, const Geo *g, int horizon, const int32_t *nd, const int32_t *deps, int stride, float *trip, int cap) {
  e->g = g; e->nj = g->nj; e->nc = g->nc; e->time = 0; e->horizon = horizon;
  e->sigma = G_sigma; e->sdev = G_sdev; e->key = 0; memset(e->base, 0, sizeof(e->base));
  e->done_loss = 0; e->late = 0; e->done_n = 0; e->trip = trip; e->trip_cap = cap;
  for (int c = 0; c < e->nc; c++) {
    Road *r = &e->road[c]; r->n = 0; r->di = 0; r->due = 0; r->nd = nd[c];
    for (int i = 0; i < nd[c]; i++) { r->dep[i] = deps[c * stride + i]; e->key = (e->key ^ (uint64_t)(r->dep[i] + 4000 * c + 1)) * 0x100000001B3ull; }
  }
  for (int j = 0; j < e->nj; j++) { e->light[j] = (Light){0}; }
  memset(e->flow, 0, sizeof(e->flow));
}

// advance `sec` seconds with one request per light. rew[j] gets minus the time loss.
int fs_step(Env *e, const uint8_t *want, int sec, double *rew) {
  double jl[MAXJ] = {0};
  for (int s = 0; s < sec && e->time < e->horizon; s++) second(e, want, jl);
  if (rew) for (int j = 0; j < e->nj; j++) rew[j] = -jl[j];
  return e->time >= e->horizon;
}

// raw access for checks: returns count, fills lane, pos, speed, number per vehicle of corridor c, front first
int fs_dump(const Env *e, int c, double *out) {
  const Road *r = &e->road[c];
  for (int i = 0; i < r->n; i++) { out[4 * i] = r->veh[i].lane; out[4 * i + 1] = r->veh[i].pos; out[4 * i + 2] = r->veh[i].v; out[4 * i + 3] = r->veh[i].depart; }
  return r->n;
}
void fs_lights(const Env *e, int *out) { for (int j = 0; j < e->nj; j++) { out[3 * j] = e->light[j].phase; out[3 * j + 1] = e->light[j].elapsed; out[3 * j + 2] = e->light[j].yellow; } }
void fs_set_light(Env *e, int j, int phase, int elapsed, int yellow) { e->light[j].phase = phase; e->light[j].elapsed = elapsed; e->light[j].yellow = yellow; }
// state from outside, to let the network drive SUMO: empty the roads, then add the cars of each road front first
void fs_clear(Env *e, int time) { for (int c = 0; c < e->nc; c++) e->road[c].n = 0; e->time = time; }
void fs_put(Env *e, int c, int lane, double pos, double v) { Road *r = &e->road[c]; Veh *q = &r->veh[r->n++]; memset(q, 0, sizeof(Veh)); q->lane = lane; q->pos = pos; q->v = v; q->top = VMAX; }
void fs_set_flow(Env *e, int c, const double *flow) { for (int k = 0; k < e->g->K[c]; k++) e->flow[c][k] = (float)flow[k]; }
void fs_set_last(Env *e, int j, int ns, int ew) { e->light[j].last[0] = ns; e->light[j].last[1] = ew; }
double fs_loss(const Env *e, int *n) { *n = e->done_n; return e->done_loss; }
// every scheduled car so far, finished or not: time loss, seconds it waited outside, corridor, and 1 if it has finished. Returns their number
int fs_cars(const Env *e, float *out, int cap) {
  int n = 0; for (int i = 0; i < e->done_n && i < e->trip_cap; i++, n++) if (n < cap) { memcpy(out + 4 * n, e->trip + 3 * i, 12); out[4 * n + 3] = 1; }
  for (int c = 0; c < e->nc; c++) {
    const Road *r = &e->road[c];
    for (int i = 0; i < r->n; i++, n++) if (n < cap) { float *o = out + 4 * n; o[0] = (float)r->veh[i].loss; o[1] = (float)r->veh[i].late; o[2] = (float)c; o[3] = 0; }
    for (int i = r->di; i < r->due; i++, n++) if (n < cap) { float *o = out + 4 * n; o[0] = 0; o[1] = (float)(e->time - r->dep[i]); o[2] = (float)c; o[3] = 0; }
  }
  return n;
}
int fs_now(const Env *e) { return e->time; }
