// SPDX-License-Identifier: EPL-2.0
// Copyright (C) 2001-2026 German Aerospace Center (DLR) and others.
// Translated from and changed after Eclipse SUMO 1.29.0 (https://eclipse.dev/sumo), December 2026, by Saurav Rekapalli.
// See ../README.md for what was changed and ../LICENSE for the terms.
// Exact-as-practical copy of SUMO 1.29 (Euler step 1 s, Krauss, sigma 0) for the signalflow grids.
// Every road is one lane, straight only, so each corridor is an independent queue given the lights.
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
#define MAXN 3
#define MAXC 12
#define MAXV 160
#define MAXDEP 1200
#ifndef MIN_GREEN
#define MIN_GREEN 10   // build.sh sets 7 for the second benchmark
#endif
#define MAX_GREEN 60
#define YELLOW 4
#define FLOW_TAU 180.0

typedef struct { double pos, v, loss, top; int lane; int wait; int depart; } Veh;   // top: the speed this driver wants on this road

typedef struct {
  Veh veh[MAXV];           // front (oldest) to back
  int n;
  int dep[MAXDEP]; int nd, di;   // scheduled departures, next one
} Road;

typedef struct {
  int phase, elapsed, yellow;     // phase: 0 NS, 1 EW. During yellow phase is the origin and yellow counts remaining seconds.
} Light;

typedef struct {
  int N, nj, nc, time, horizon;
  Road road[MAXC];
  Light light[MAXN * MAXN];
  double done_loss; int done_n;
  double sigma, sdev; uint64_t key; int base[MAXC];   // imperfect drivers: see drivers below. base: departures dropped by env_copy
  float *trip; int trip_cap;
  float flow[MAXC][MAXN];   // cars per second entering each street, exponential average over FLOW_TAU
} Env;

// static geometry
static int G_N = 0, G_nl;
static double G_L[2 * MAXN + 1];
static int G_cj[MAXC][MAXN];   // junction of the k-th light on corridor c
static int G_axis[MAXC];       // 0 NS, 1 EW
static int G_dir[MAXC];        // N E S W = 0 1 2 3
static int G_cor[MAXN * MAXN][4];  // corridor of approach d at junction j
static int G_k[MAXN * MAXN][4];    // index along that corridor
static int G_nb[MAXN * MAXN][4];   // neighbour in direction of travel d, or -1

void fs_geometry(int N) {
  G_N = N; G_nl = 2 * N + 1;
  for (int l = 0; l < G_nl; l++) G_L[l] = (l & 1) ? 14.40 : ((l == 0 || l == G_nl - 1) ? 192.80 : 185.60);
  // junction id = col*N + row, matching A0, A1, .. B0, ..
  int c = 0;
  for (int i = 0; i < N; i++) { G_axis[c] = 1; G_dir[c] = 1; for (int k = 0; k < N; k++) G_cj[c][k] = k * N + i; c++; }               // east, row i
  for (int i = 0; i < N; i++) { G_axis[c] = 0; G_dir[c] = 0; for (int k = 0; k < N; k++) G_cj[c][k] = i * N + k; c++; }               // north, col i
  for (int i = 0; i < N; i++) { G_axis[c] = 0; G_dir[c] = 2; for (int k = 0; k < N; k++) G_cj[c][k] = i * N + (N - 1 - k); c++; }     // south, col i
  for (int i = 0; i < N; i++) { G_axis[c] = 1; G_dir[c] = 3; for (int k = 0; k < N; k++) G_cj[c][k] = (N - 1 - k) * N + i; c++; }     // west, row i
  for (int j = 0; j < N * N; j++) for (int d = 0; d < 4; d++) G_nb[j][d] = -1;
  for (c = 0; c < 4 * N; c++) for (int k = 0; k < N; k++) {
    int j = G_cj[c][k], d = G_dir[c];
    G_cor[j][d] = c; G_k[j][d] = k;
    if (k + 1 < N) G_nb[j][d] = G_cj[c][k + 1];
  }
}

static inline double brakegap(double v, double tau) {
  int s = (int)(v / DEC);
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
  double b = DEC, t = 1.0, s = 1.0;
  double n = floor(.5 - ((t + (sqrt(((s * s) + (4.0 * ((s * (2.0 * g / b - t)) + (t * t))))) * -0.5)) / s));
  double h = 0.5 * n * (n - 1) * b * s + n * b * t;
  double r = (g - h) / (n * s + t);
  return n * b + r;
}
static inline double nextmax(double v, double top) { double x = v + ACC; return x < top ? x : top; }

// ---- imperfect drivers, as SUMO does them: every car draws a speed factor N(1, sdev) (vType maxSpeed caps it at the limit), and after the
// safe speed is known it loses a random part of up to sigma of its acceleration, every second. The draws depend only on the traffic, the car and
// the second, so two branches of one state share them. sigma = sdev = 0 leaves the simulation as it was.
static double G_sigma = 0, G_sdev = 0;
void fs_drivers(double sigma, double sdev) { G_sigma = sigma; G_sdev = sdev; }
// training goal: a second lost counts 1 + G_fair x (seconds this car has lost so far), so long waits weigh more. 0 is the plain time loss
static double G_fair = 0;
void fs_fair(double w) { G_fair = w; }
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

static double plan(const Env *e, const Road *r, int c, int i, int nfront, int *wait) {
  const Veh *q = &r->veh[i];
  const Veh *p = i > 0 ? &r->veh[i - 1] : 0;
  double v = q->v, maxV = nextmax(v, q->top), vv = maxV;
  double free_v = nextmax(v, VMAX), dist = free_v + brakegap(free_v, 1.0);
  int l0 = q->lane, lane = l0;
  double seen = G_L[lane] - q->pos, sNon = 0, sInt = (lane & 1) ? seen : 0;
  int hadNon = 0;
  Item it[2 * MAXN + 2]; int n = 0;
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
      const Light *L = &e->light[G_cj[c][lane / 2]];
      st = (L->phase == G_axis[c]) ? (L->yellow ? 1 : 0) : 2;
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
      if (it[k].link == 1) { const Light *L = &e->light[G_cj[c][(l0 + k) / 2]]; st = (L->phase == G_axis[c]) ? (L->yellow ? 1 : 0) : 2; }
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

static inline void light_advance(Light *L, int want) {
  if (L->yellow) { if (L->yellow > 1) L->yellow--; else { L->yellow = 0; L->phase ^= 1; L->elapsed = 0; } return; }
  int done = L->elapsed + 1;
  if ((want != L->phase && done >= MIN_GREEN) || done >= MAX_GREEN) { L->yellow = YELLOW; return; }
  L->elapsed = done;
}

// one simulated second. jloss: seconds of time loss per junction (lane after the move), or NULL
static void second(Env *e, const uint8_t *want, double *jloss) {
  int N = e->N;
  for (int c = 0; c < e->nc; c++) {
    Road *r = &e->road[c];
    double nv[MAXV]; int wt[MAXV];
    int nf = 0;
    for (int i = 0; i < r->n; i++) {
      nf = (i > 0 && r->veh[i - 1].lane == r->veh[i].lane) ? nf + 1 : 0;
      nv[i] = plan(e, r, c, i, nf, &wt[i]);
    }
    int out = 0; int in[MAXN + 1] = {0};
    for (int i = 0; i < r->n; i++) {
      Veh *q = &r->veh[i];
      q->v = nv[i]; q->wait = wt[i]; q->pos += nv[i];
      while (q->lane < G_nl - 1 && q->pos > G_L[q->lane]) { q->pos -= G_L[q->lane]; q->lane++; if (!(q->lane & 1)) in[q->lane / 2]++; }
      double tl = (q->top - nv[i]) / q->top;
      q->loss += tl;
      if (jloss) { int k = (q->lane) / 2; if (k > N - 1) k = N - 1; jloss[G_cj[c][k]] += tl * (1 + G_fair * q->loss); }
      if (q->lane == G_nl - 1 && q->pos > G_L[q->lane] - PEPS) {
        e->done_loss += q->loss;
        if (e->trip && e->done_n < e->trip_cap) e->trip[e->done_n] = (float)q->loss;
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
      if (ok) { Veh *q = &r->veh[r->n++]; q->pos = LEN + PEPS; q->v = sp; q->lane = 0; q->loss = 0; q->wait = 0; q->depart = car; q->top = top; r->di++; in[0]++; if (jloss) jloss[G_cj[c][0]] += (top - sp) / top; }
    }
    for (int k = 0; k < N; k++) e->flow[c][k] += (float)((in[k] - e->flow[c][k]) / FLOW_TAU);
  }
  for (int j = 0; j < e->nj; j++) light_advance(&e->light[j], want[j]);
  e->time++;
}

size_t fs_size(void) { return sizeof(Env); }

void fs_reset(Env *e, int horizon, const int32_t *nd, const int32_t *deps, int stride, float *trip, int cap) {
  e->N = G_N; e->nj = G_N * G_N; e->nc = 4 * G_N; e->time = 0; e->horizon = horizon;
  e->sigma = G_sigma; e->sdev = G_sdev; e->key = 0; memset(e->base, 0, sizeof(e->base));
  e->done_loss = 0; e->done_n = 0; e->trip = trip; e->trip_cap = cap;
  for (int c = 0; c < e->nc; c++) {
    Road *r = &e->road[c]; r->n = 0; r->di = 0; r->nd = nd[c];
    for (int i = 0; i < nd[c]; i++) { r->dep[i] = deps[c * stride + i]; e->key = (e->key ^ (uint64_t)(r->dep[i] + 4000 * c + 1)) * 0x100000001B3ull; }
  }
  for (int j = 0; j < e->nj; j++) { e->light[j].phase = 0; e->light[j].elapsed = 0; e->light[j].yellow = 0; }
  memset(e->flow, 0, sizeof(e->flow));
}

// advance `sec` seconds with one request per light. rew[j] gets minus the time loss.
int fs_step(Env *e, const uint8_t *want, int sec, double *rew) {
  double jl[MAXN * MAXN] = {0};
  for (int s = 0; s < sec && e->time < e->horizon; s++) second(e, want, jl);
  if (rew) for (int j = 0; j < e->nj; j++) rew[j] = -jl[j];
  return e->time >= e->horizon;
}

// raw access for checks: returns count, fills lane, pos, speed per vehicle of corridor c, front first
int fs_dump(const Env *e, int c, double *out) {
  const Road *r = &e->road[c];
  for (int i = 0; i < r->n; i++) { out[4 * i] = r->veh[i].lane; out[4 * i + 1] = r->veh[i].pos; out[4 * i + 2] = r->veh[i].v; out[4 * i + 3] = r->veh[i].depart; }
  return r->n;
}
void fs_lights(const Env *e, int *out) { for (int j = 0; j < e->nj; j++) { out[3 * j] = e->light[j].phase; out[3 * j + 1] = e->light[j].elapsed; out[3 * j + 2] = e->light[j].yellow; } }
void fs_set_light(Env *e, int j, int phase, int elapsed, int yellow) { e->light[j].phase = phase; e->light[j].elapsed = elapsed; e->light[j].yellow = yellow; }
double fs_loss(const Env *e, int *n) { *n = e->done_n; return e->done_loss; }
