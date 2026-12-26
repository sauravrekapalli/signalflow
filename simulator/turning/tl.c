// SPDX-License-Identifier: EPL-2.0
// Copyright (c) 2026 Saurav Rekapalli
// Lights with six greens, what a light sees, hours of random traffic, and rollouts.
#include "turnsim.c"
#include "tl.h"
#include <immintrin.h>
#define MAXCAR 20000
static int MINGREEN = 10, MAXGREEN = 60, YELLOW = 4, U_TURN = 1;   // U_TURN 0 hides which cars will turn
void tl_rules(int ming, int maxg, int yel) { MINGREEN = ming; MAXGREEN = maxg; YELLOW = yel; }
void tl_inputs(int turn) { U_TURN = turn; }
static const uint8_t GR[NP] = {5, 10, 1, 2, 4, 8};
typedef struct { uint64_t s; } Rng;
static inline uint64_t rn(Rng *r) { uint64_t z = (r->s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static inline double ru(Rng *r) { return (double)(rn(r) >> 11) * (1.0 / 9007199254740992.0); }

// ---- the network as the lights see it. An approach is numbered 4 * junction + side
typedef struct {
  int nj; int16_t app[ML], head[ML], box[ML]; double rest[ML];
  int16_t road[4 * MJ], dest[4 * MJ][3], dapp[4 * MJ][3], feed[4 * MJ][3], ej[4 * MJ], nb[MJ][4];
} Map;
static Map MAPS[MN];
void tl_setmap(int id) {
  const Net *N = &NETS[id]; Map *M = &MAPS[id]; memset(M, -1, sizeof *M); M->nj = N->nj;
  for (int j = 0; j < N->nj; j++) for (int a = 0; a < 4; a++) { M->road[4 * j + a] = N->road[j][a]; M->app[N->road[j][a]] = (int16_t)(4 * j + a); }
  for (int r = 0; r < 4 * N->nj; r++) for (int m = 0; m < 3; m++) {
    int k = N->out[M->road[r]][m]; int to = N->link[k].to, d = M->app[to]; M->dest[r][m] = (int16_t)to; M->dapp[r][m] = (int16_t)d;
    if (d >= 0) M->feed[d][m == 1 ? 0 : m == 2 ? 1 : 2] = (int16_t)r;   // who sends cars here: straight on, by turning left, by turning right
    int l = N->link[k].via, part = 0; int16_t path[4]; int n = 0;
    while (l >= 0 && N->in[l]) { path[n++] = (int16_t)l; M->box[l] = (int16_t)(4 * r + (m < 2 ? m : 2 + part)); M->head[l] = (int16_t)d; part++; const Link *K = &N->link[N->out[l][0]]; l = K->via; }
    double rest = 0; for (int i = n - 1; i >= 0; i--) { M->rest[path[i]] = rest; rest += N->len[path[i]]; }
  }
  for (int j = 0; j < N->nj; j++) for (int a = 0; a < 4; a++) { int f = M->feed[4 * j + a][0]; M->nb[j][a] = f < 0 ? -1 : (int16_t)(f / 4); }
  for (int r = 0; r < N->ne; r++) M->ej[r] = N->jun[N->entry[r]];
}

// ---- lights. el: seconds of green already shown, rd: seconds since the green ended, y: seconds of yellow left
typedef struct { int8_t p, n, y; int16_t el[4], rd[4], lg[4]; } Light;   // lg: how long each road's last green was
typedef struct { int horizon, phases, ncar; int due[4 * MJ]; Light L[MJ]; double cost[MJ]; float share[8 * MJ], flow[4 * MJ][2]; int seen[4 * MJ], had[4 * MJ]; Car *cars; int *ids; float *trip, *delay; Env e; } World;   // share: how many turn left and right on each approach
size_t tl_size(void) { return sizeof(World); }
size_t ts_sizes(int what) { return what == 0 ? sizeof(Foe) : what == 1 ? sizeof(Link) : what == 2 ? sizeof(Net) : what == 3 ? sizeof(Env) : what == 4 ? sizeof(Car) : sizeof(Veh); }
void ts_setnet(int id, const Net *n) { memcpy(&NETS[id], n, sizeof *n); }
static void show(const Light *L, char *s) {
  int g = GR[L->p], keep = L->y ? g & GR[L->n] : g, on = g;
  for (int a = 0; a < 4; a++, s += 3) { if ((keep >> a) & 1) { s[0] = s[1] = 'G'; s[2] = (on >> ((a + 2) & 3)) & 1 ? 'g' : 'G'; } else s[0] = s[1] = s[2] = (on >> a) & 1 ? 'y' : 'r'; }
}
static int legal(const Light *L, int phases) {   // the greens that may be asked for now, as bits. 0 during yellow
  if (L->y) return 0;
  int g = GR[L->p], m = 0;
  for (int w = 0; w < phases; w++) { int ok = 1; for (int a = 0; a < 4; a++) if ((g >> a) & 1) { if ((GR[w] >> a) & 1) { if (L->el[a] + 1 >= MAXGREEN) ok = 0; } else if (L->el[a] + 1 < MINGREEN) ok = 0; } if (ok) m |= 1 << w; }
  return m ? m : 1 << L->p;
}
static void advance(Light *L, int w, int phases) {
  int g = GR[L->p];
  if (L->y) {
    int keep = g & GR[L->n]; for (int a = 0; a < 4; a++) if ((keep >> a) & 1) L->el[a]++; else L->rd[a]++;
    if (--L->y == 0) { for (int a = 0; a < 4; a++) if ((GR[L->n] & ~g) >> a & 1) { L->el[a] = 0; L->rd[a] = 0; } L->p = L->n; }
    return;
  }
  int m = legal(L, phases), other = (L->p < 2 ? L->p : (L->p - 2) & 1) ^ 1; if (!((m >> w) & 1)) w = (m >> L->p) & 1 ? L->p : (m >> other) & 1 ? other : __builtin_ctz(m);
  for (int a = 0; a < 4; a++) if ((g >> a) & 1) L->el[a]++; else L->rd[a]++;
  if (w == L->p) return;
  int lose = g & ~GR[w];
  if (lose) { L->y = (int8_t)YELLOW; L->n = (int8_t)w; for (int a = 0; a < 4; a++) if ((lose >> a) & 1) { L->lg[a] = L->el[a]; L->el[a] = 0; L->rd[a] = 0; } }
  else { for (int a = 0; a < 4; a++) if ((GR[w] & ~g) >> a & 1) { L->el[a] = 0; L->rd[a] = 0; } L->p = (int8_t)w; }
}
// one second: show the lights, move the traffic, then act on the requests. cost[j]: seconds lost at junction j, waiting to enter included
static void step(World *w, const uint8_t *want) {
  Env *e = &w->e; const Net *N = &NETS[e->net]; const Map *M = &MAPS[e->net]; int t = e->time;
  for (int j = 0; j < N->nj; j++) { show(&w->L[j], e->sig[j]); e->jloss[j] = 0; }
  ts_second(e);
  for (int j = 0; j < N->nj; j++) w->cost[j] = e->jloss[j];
  for (int r = 0; r < N->ne; r++) { int d = w->due[r]; while (d < e->ncar[r] && e->cars[r][d].depart <= t) d++; w->due[r] = d; w->cost[M->ej[r]] += d - e->next[r]; if (SLOW > 0) for (int i = e->next[r]; i < d; i++) w->cost[M->ej[r]] += SLOW * (t - e->cars[r][i].depart); }
  for (int j = 0; j < N->nj; j++) advance(&w->L[j], want[j], w->phases);
  for (int r = 0; r < 4 * N->nj; r++) { int l = M->road[r], in = e->came[l] - w->seen[r], out = in - (e->ln[l].n - w->had[r]); w->seen[r] = e->came[l]; w->had[r] = e->ln[l].n; w->flow[r][0] += ((float)out - w->flow[r][0]) / 180; w->flow[r][1] += ((float)in - w->flow[r][1]) / 180; }   // cars per second over the last minutes: past the light, into the road
}

// ---- what the lights see, gathered once per second
typedef struct { float c[4 * MJ][4][32], n[4 * MJ], h[4 * MJ], box[4 * MJ][4], room[4 * MJ]; } Seen;
static inline void put(float *o, double u, int i, float f, float v) { (void)u; o[i] += (1 - f) * v; o[i + 1] += f * v; }
static void look(const World *w, Seen *S) {
  const Env *e = &w->e; const Net *N = &NETS[e->net]; const Map *M = &MAPS[e->net]; int R = 4 * N->nj; memset(S, 0, sizeof *S);
  for (int r = 0; r < R; r++) S->room[r] = 1;
  for (int i = 0; i < e->nact + N->ne; i++) {   // the entry roads again, for a car that has just entered an empty one
    int l = i < e->nact ? e->act[i] : N->entry[i - e->nact]; if (i >= e->nact && (e->active[l] || !e->ln[l].n)) continue; int own = M->app[l], r = own >= 0 ? own : N->in[l] ? M->head[l] : -1, b = N->in[l] ? M->box[l] : -1; double add = own >= 0 ? 0 : N->in[l] && r >= 0 ? M->rest[l] + N->len[M->road[r]] : 0;
    if (r < 0 && b < 0) continue;
    for (int v = e->ln[l].front; v >= 0; v = e->veh[v].behind) {
      const Veh *q = &e->veh[v];
      if (b >= 0) { S->box[b >> 2][b & 3] += 1; if ((b & 3) == 2 && q->v < HALT) S->box[b >> 2][3] += 1; }
      if (r < 0) continue;
      double x = N->len[l] - q->pos + add, u = x * (1 / 13.89) - 0.5; if (u < 0) u = 0; if (u > NC - 1) u = NC - 1; int c = (int)u; float f = (float)(u - c), sl = (float)(1 - q->v * (1 / VMAX));
      int m = q->k < 32 ? (q->moves >> (2 * q->k)) & 3 : 1;
      put(S->c[r][0], u, c, f, 1); if (sl > 0) put(S->c[r][1], u, c, f, sl); if (U_TURN && m != 1) put(S->c[r][m == 2 ? 2 : 3], u, c, f, 1);
      if (own >= 0) { S->n[r]++; S->h[r] += q->v < HALT; }
    }
    if (own >= 0) { double back = backon(N, &e->veh[e->ln[l].rear], l) / 50; S->room[r] = (float)(back > 1 ? 1 : back < 0 ? 0 : back); }
  }
  const float k = (float)(7.5 / 13.89);
  for (int r = 0; r < R; r++) { for (int m = 0; m < 4; m++) for (int c = 0; c < NC; c++) { float x = S->c[r][m][c] * k; S->c[r][m][c] = x > 1 ? 1 : x; } float cap = (float)(N->len[M->road[r]] / 7.5); S->n[r] = fminf(1, S->n[r] / cap); S->h[r] = fminf(1, S->h[r] / cap); }
}
static inline void lamp(const World *w, int r, float *o) {   // green, yellow and time so far, for the cars on approach r
  const Light *L = &w->L[r >> 2]; int a = r & 3, g = (GR[L->p] >> a) & 1, y = g && L->y && !((GR[L->n] >> a) & 1); o[0] = g && !y; o[1] = y; o[2] = g && !y ? L->el[a] * (1 / 60.f) : 0;
}
static inline void bins(double len, float *o) { double u = (len - 100) / 25; u = u < 0 ? 0 : u > NL - 1 ? NL - 1 : u; int i = (int)u; float f = (float)(u - i); o[i] = 1 - f; if (i + 1 < NL) o[i + 1] = f; }
// 265 numbers per approach. 0: own road, 29 cells each of cars, how slow, left turns, right turns. 116: the three roads that feed it, 14 cells each. 158: their lights.
// 167: the road straight ahead, 14 cells before its light. 181: that light. 184: the roads crossing there. 198: the road after it. 212: the lights two ahead and two behind.
// 218: lengths of the own road and the one ahead in bins. 244: lengths of own, ahead, behind, two ahead. 248: room on the three roads after the light.
// 251: cars on the junction. 255: own light. 259: density, queue. 261: which neighbours exist
static void gather(const World *w, const Seen *S, int j, float *o) {
  const Net *N = &NETS[w->e.net]; const Map *M = &MAPS[w->e.net]; memset(o, 0, sizeof(float) * OBS); const Light *L = &w->L[j];
  for (int a = 0; a < 4; a++, o += FA) {
    int r = 4 * j + a; for (int m = 0; m < 4; m++) memcpy(o + m * NC, S->c[r][m], NC * 4);
    for (int m = 0; m < 3; m++) { int f = M->feed[r][m]; if (f < 0) continue; memcpy(o + 116 + m * NF, S->c[f][0], NF * 4); lamp(w, f, o + 158 + 3 * m); }
    double own = N->len[M->road[r]]; bins(own, o + 218); o[244] = (float)(own / 400);
    int d = M->dapp[r][1], f = M->feed[r][0];
    if (d >= 0) {
      memcpy(o + 167, S->c[d][0], NF * 4); lamp(w, d, o + 181); int q = d & ~3, s = d & 3; const float *x = S->c[q + ((s + 1) & 3)][0], *y = S->c[q + ((s + 3) & 3)][0]; for (int c = 0; c < NF; c++) o[184 + c] = x[c] + y[c];
      double len = N->len[M->road[d]]; bins(len, o + 231); o[245] = (float)(len / 400); o[262] = 1; int d2 = M->dapp[d][1]; if (d2 >= 0) { memcpy(o + 198, S->c[d2][0], NF * 4); lamp(w, d2, o + 212); o[247] = (float)(N->len[M->road[d2]] / 400); o[263] = 1; }
    }
    if (f >= 0) { o[246] = (float)(N->len[M->road[f]] / 400); o[261] = 1; int f2 = M->feed[f][0]; if (f2 >= 0) { lamp(w, f2, o + 215); o[264] = 1; } }
    for (int m = 0; m < 3; m++) { int k = M->dapp[r][m]; o[248 + m] = k >= 0 ? S->room[k] : 1; }
    memcpy(o + 251, S->box[r], 16); lamp(w, r, o + 255); o[258] = o[255] > 0 ? 0 : fminf(L->rd[a], 180) * (1 / 60.f); o[259] = S->n[r]; o[260] = S->h[r];
  }
}

// ---- hours of random traffic. rate[third][entry]: cars per second
static uint64_t route(const Map *M, const float *share, int r, int i, uint64_t m, Rng *g) {   // turns from light i on, for a car that comes to it on approach r
  for (; i < 32 && r >= 0; i++) { double u = ru(g); int k = u < share[2 * r] ? 2 : u < (double)share[2 * r] + share[2 * r + 1] ? 0 : 1; m = (m & ~(3ull << (2 * i))) | (uint64_t)k << (2 * i); r = M->dapp[r][k]; }
  return m;
}
static void draw_car(Car *c, int t, int rank, const Map *M, const float *share, int r, double spread, Rng *g) {
  uint64_t m = route(M, share, r, 0, 0x5555555555555555ull, g);
  double f = 1; if (spread > 0) { f = 1 + spread * sqrt(-2 * log(1 - ru(g))) * cos(6.283185307179586 * ru(g)); f = f < .2 ? .2 : f > 2 ? 2 : f; }
  c->depart = t; c->rank = rank; c->key = rn(g); c->moves = m; c->sf = f;
}
static void begin(World *w, int net, int horizon, int phases, double sigma) {
  Env *e = &w->e; const Net *N = &NETS[net]; memset(e, 0, offsetof(Env, veh)); e->net = net; e->sigma = sigma; e->trip = w->trip; e->delay = w->delay; for (int k = 0; k < MK; k++) e->head[k] = -1;
  w->horizon = horizon; w->phases = phases; memset(w->due, 0, sizeof w->due); memset(w->L, 0, sizeof w->L); memset(w->cost, 0, sizeof w->cost); memset(w->flow, 0, sizeof w->flow); memset(w->seen, 0, sizeof w->seen); memset(w->had, 0, sizeof w->had);
  for (int j = 0; j < N->nj; j++) w->L[j].rd[1] = w->L[j].rd[3] = 0;
}
void tl_random_hour(World *w, int net, int horizon, int phases, double sigma, double spread, const float *rate, int end, const float *share, uint64_t *seed) {
  if (!w->cars) { w->cars = malloc(sizeof(Car) * MAXCAR); w->ids = malloc(sizeof(int) * MAXCAR); w->trip = malloc(sizeof(float) * MAXCAR); w->delay = malloc(sizeof(float) * MAXCAR); for (int i = 0; i < MAXCAR; i++) w->ids[i] = i; }
  begin(w, net, horizon, phases, sigma); const Net *N = &NETS[net]; const Map *M = &MAPS[net]; Rng g = {*seed}; int n = 0; memcpy(w->share, share, sizeof(float) * 8 * N->nj);
  for (int r = 0; r < N->ne; r++) {
    int o = n; for (int t = 0; t < end && n < MAXCAR; t++) if (ru(&g) < rate[(t < end / 3 ? 0 : t < 2 * end / 3 ? 1 : 2) * N->ne + r]) { draw_car(&w->cars[n], t, (n * 7919) % MAXCAR, M, share, M->app[N->entry[r]], spread, &g); n++; }
    w->e.cars[r] = w->cars + o; w->e.id[r] = w->ids + o; w->e.ncar[r] = n - o;
  }
  w->ncar = n; for (int i = 0; i < n; i++) w->trip[i] = w->delay[i] = NAN; *seed = g.s;
}
void tl_given_hour(World *w, int net, int horizon, int phases, double sigma, const Car *cars, const int *n) {   // cars per entry road, in order of departure
  uint64_t s = 1; float zero[3 * 4 * MJ] = {0}; tl_random_hour(w, net, horizon, phases, sigma, 0, zero, 1, zero, &s); int o = 0; const Net *N = &NETS[net];
  for (int r = 0; r < N->ne; r++) { memcpy(w->cars + o, cars + o, sizeof(Car) * n[r]); w->e.cars[r] = w->cars + o; w->e.id[r] = w->ids + o; w->e.ncar[r] = n[r]; o += n[r]; }
  w->ncar = o; for (int i = 0; i < o; i++) w->trip[i] = w->delay[i] = NAN;
}
void tl_free(World *w) { free(w->cars); free(w->ids); free(w->trip); free(w->delay); w->cars = 0; }

// ---- driving
static void policy(const World *w, uint8_t *want, float (*z)[NP], uint8_t *mask) {   // greedy; z and mask, if given, get the scores and what was allowed
  Seen S; int have = 0; float o[OBS];
  for (int j = 0; j < NETS[w->e.net].nj; j++) {
    int m = legal(&w->L[j], w->phases), p = w->L[j].p; want[j] = (uint8_t)p; if (mask) mask[j] = (uint8_t)m; if (!(m & (m - 1))) { if (m) want[j] = (uint8_t)__builtin_ctz(m); continue; }
    if (!have) { look(w, &S); have = 1; } gather(w, &S, j, o); float q[NP]; an_logits(o, p, q); if (z) memcpy(z[j], q, sizeof q);
    int b = -1; for (int k = 0; k < NP; k++) if ((m >> k) & 1 && (b < 0 || q[k] > q[b])) b = k; want[j] = (uint8_t)b;
  }
}
// every car's delay when the hour is over: time lost on the road plus the wait before it could enter. Returns how many had not arrived
int tl_result(const World *w, float *out) {
  const Env *e = &w->e; const Net *N = &NETS[e->net]; int left = 0; for (int i = 0; i < w->ncar; i++) out[i] = NAN;
  for (int l = 0; l < N->nl; l++) for (int v = e->ln[l].n ? e->ln[l].front : -1; v >= 0; v = e->veh[v].behind) { const Veh *q = &e->veh[v]; out[q->car] = (float)q->loss + w->delay[q->car]; left++; }
  for (int r = 0; r < N->ne; r++) for (int i = e->next[r]; i < e->ncar[r]; i++) { { int d = e->time - e->cars[r][i].depart; out[e->id[r][i]] = (float)(d > 0 ? d : 0); left++; } }
  for (int i = 0; i < w->ncar; i++) if (!isnan(w->trip[i])) out[i] = w->trip[i] + w->delay[i];
  return left;
}
void tl_drive(World *w, int until) { uint8_t want[MJ]; while (w->e.time < until) { policy(w, want, 0, 0); step(w, want); } }
// a fixed plan: light j shows green prog[j][k] for dur[j][k] seconds, in a loop that started off[j] seconds before the hour
void tl_plan(World *w, int until, int parts, const uint8_t *prog, const int *dur, const int *off) {
  int nj = NETS[w->e.net].nj; uint8_t want[MJ] = {0};
  while (w->e.time < until) {
    for (int j = 0; j < nj; j++) { int c = 0; for (int k = 0; k < parts; k++) c += dur[j * parts + k]; int x = (w->e.time + 1 + off[j]) % c, k = 0; while (x >= dur[j * parts + k]) x -= dur[j * parts + k++]; want[j] = prog[j * parts + k]; }
    step(w, want);
  }
}
// a hand-written rule in the spirit of max pressure: every second a light may choose, it takes the green with the highest score.
// par: 0 cells of road that count, 1 extra weight of slow cars, 2 weight of a full road ahead, 3 bonus for the current green, 4 bonus for a green for one road alone, 5 weight of left turns there, 6 weight of the facing road's cars against left turns
static void rule(const World *w, const double *par, uint8_t *want) {
  Seen S; const Map *M = &MAPS[w->e.net]; int have = 0; const double car = 7.5 / 13.89;
  for (int j = 0; j < M->nj; j++) {
    int m = legal(&w->L[j], w->phases), p = w->L[j].p; want[j] = (uint8_t)p; if (!(m & (m - 1))) { if (m) want[j] = (uint8_t)__builtin_ctz(m); continue; }
    if (!have) { look(w, &S); have = 1; }
    double v[4], left[4], best = -1e9;
    for (int a = 0; a < 4; a++) {
      int r = 4 * j + a; double n = 0, l = 0, full = 0; for (int c = 0; c < NC && c <= par[0]; c++) { double f = par[0] - c < 1 ? par[0] - c : 1; n += f * (S.c[r][0][c] + par[1] * S.c[r][1][c]); l += f * S.c[r][2][c]; }
      const float *s = &w->share[2 * r], way[3] = {s[1], 1 - s[0] - s[1], s[0]}; for (int k = 0; k < 3; k++) if (M->dapp[r][k] >= 0) full += way[k] * (1 - S.room[M->dapp[r][k]]);
      v[a] = n / car - par[2] * full; left[a] = l / car;
    }
    for (int g = 0; g < NP; g++) {
      if (!((m >> g) & 1)) continue;
      double q = g == p ? par[3] : 0;
      for (int a = 0; a < 4; a++) if ((GR[g] >> a) & 1) { q += v[a]; if (g >= 2) q += par[4] + par[5] * left[a]; else q -= par[6] * (left[a] > 0) * v[(a + 2) & 3]; }
      if (q > best) { best = q; want[j] = (uint8_t)g; }
    }
  }
}
void tl_rule(World *w, int until, const double *par) { uint8_t want[MJ]; while (w->e.time < until) { rule(w, par, want); step(w, want); } }
void tl_rule_want(const World *w, const double *par, uint8_t *want) { rule(w, par, want); }
void tl_share(World *w, const float *share) { memcpy(w->share, share, sizeof(float) * 8 * NETS[w->e.net].nj); }
void tl_slow(double x) { SLOW = x; }
int tl_time(const World *w) { return w->e.time; }
void tl_light(const World *w, int j, int *o) { const Light *L = &w->L[j]; o[0] = L->p; o[1] = L->n; o[2] = L->y; for (int a = 0; a < 4; a++) { o[3 + a] = L->el[a]; o[7 + a] = L->rd[a]; } o[11] = legal(L, w->phases); }
void tl_observe(const World *w, int j, float *o) { Seen S; look(w, &S); gather(w, &S, j, o); }
void tl_step(World *w, const uint8_t *want, double *cost) { step(w, want); memcpy(cost, w->cost, sizeof(double) * NETS[w->e.net].nj); }
static inline void half(const float *a, uint16_t *b, int n) { int i = 0; for (; i + 8 <= n; i += 8) _mm_storeu_si128((__m128i *)(b + i), _mm256_cvtps_ph(_mm256_loadu_ps(a + i), 0)); for (; i < n; i++) b[i] = _cvtss_sh(a[i], 0); }

// Drives with sampled choices and writes one record per choice. A record closes at the light's next choice: R is the discounted cost in between
// (own junction plus nbr times each neighbour), D the discount to the next record, len its seconds. nxt: next record, or -1 at the end of the hour.
int tl_roll(World *w, double nbr, double gamma, uint64_t *seed, int cap, uint16_t *obs, uint8_t *phase, uint8_t *mask, uint8_t *act, float *logp, float *R, float *D, int *len, int *nxt, float *tot) {
  const Map *M = &MAPS[w->e.net]; int nj = M->nj, n = 0; int last[MJ]; double acc[MJ] = {0}, disc[MJ]; int cnt[MJ] = {0}; for (int j = 0; j < nj; j++) { last[j] = -1; disc[j] = 1; } Rng g = {*seed}; Seen S; float o[OBS]; double sum = 0;
  while (w->e.time < w->horizon) {
    uint8_t want[MJ]; int have = 0;
    for (int j = 0; j < nj; j++) {
      int m = legal(&w->L[j], w->phases), p = w->L[j].p; want[j] = (uint8_t)p; if (!(m & (m - 1))) { if (m) want[j] = (uint8_t)__builtin_ctz(m); continue; }
      if (n >= cap) return -1;
      if (!have) { look(w, &S); have = 1; } gather(w, &S, j, o); float z[NP]; an_logits(o, p, z);
      float mx = -1e9f; for (int k = 0; k < NP; k++) if ((m >> k) & 1 && z[k] > mx) mx = z[k];
      double q[NP], t = 0; for (int k = 0; k < NP; k++) { q[k] = (m >> k) & 1 ? exp(z[k] - mx) : 0; t += q[k]; }
      double u = ru(&g) * t; int b = p; for (int k = 0; k < NP; k++) { if (!q[k]) continue; b = k; if (u < q[k]) break; u -= q[k]; }
      want[j] = (uint8_t)b; half(o, obs + (size_t)n * OBS, OBS); phase[n] = (uint8_t)p; mask[n] = (uint8_t)m; act[n] = (uint8_t)b; logp[n] = (float)log(q[b] / t);
      int l = last[j]; if (l >= 0) { nxt[l] = n; R[l] = (float)acc[j]; D[l] = (float)disc[j]; len[l] = cnt[j]; } last[j] = n; acc[j] = 0; disc[j] = 1; cnt[j] = 0; n++;
    }
    step(w, want);
    for (int j = 0; j < nj; j++) { double r = w->cost[j]; sum += r; for (int a = 0; a < 4; a++) if (M->nb[j][a] >= 0) r += nbr * w->cost[M->nb[j][a]]; acc[j] += disc[j] * r; disc[j] *= gamma; cnt[j]++; }
  }
  for (int j = 0; j < nj; j++) if (last[j] >= 0) { int l = last[j]; nxt[l] = -1; R[l] = (float)acc[j]; D[l] = 0; len[l] = cnt[j]; }
  *seed = g.s; *tot = (float)(sum / (w->ncar ? w->ncar : 1)); return n;
}
// advantages from the values V, rewards being -R / scale
void tl_gae(int n, const float *R, const float *D, const int *len, const int *nxt, const float *V, double lam, double scale, float *adv, float *ret) {
  for (int i = n - 1; i >= 0; i--) { double d = -R[i] / scale - V[i]; if (nxt[i] >= 0) d += D[i] * V[nxt[i]] + D[i] * pow(lam, len[i]) * adv[nxt[i]]; adv[i] = (float)d; }
  for (int i = n - 1; i >= 0; i--) ret[i] = (float)(-R[i] + (nxt[i] >= 0 ? D[i] * ret[nxt[i]] : 0));   // plain discounted return, for the scale
}
void tl_sig(const World *w, char *s) { for (int j = 0; j < NETS[w->e.net].nj; j++) show(&w->L[j], s + 12 * j); }   // what each light shows in the second about to run
void tl_want(const World *w, uint8_t *want) { policy(w, want, 0, 0); }

// ---- comparisons: what each choice of one light costs in the next H seconds, everyone following the policy afterwards
static void copy(World *d, const World *s) {
  Car *c = d->cars; int *ids = d->ids; float *t = d->trip, *y = d->delay; size_t n = offsetof(World, e) + offsetof(Env, veh) + sizeof(Veh) * (size_t)s->e.high;
  memcpy(d, s, n); d->cars = c; d->ids = ids; d->trip = t; d->delay = y; d->e.trip = 0; d->e.delay = 0;
}
// new luck from now on: arrivals, turns after the next light, drivers. Cars that already wait to enter stay
static void fresh(World *d, int sec, const float *rate, int end, double spread, Rng *g) {
  Env *e = &d->e; const Net *N = &NETS[e->net]; const Map *M = &MAPS[e->net]; int n = 0, stop = e->time + sec < end ? e->time + sec : end;
  for (int r = 0; r < N->ne; r++) {
    int o = n; for (int i = e->next[r]; i < d->due[r]; i++) d->cars[n++] = e->cars[r][i];
    int w = n - o; for (int t = e->time; t < stop && n < MAXCAR; t++) if (ru(g) < rate[(t < end / 3 ? 0 : t < 2 * end / 3 ? 1 : 2) * N->ne + r]) { draw_car(&d->cars[n], t, 1000000 + n, M, d->share, M->app[N->entry[r]], spread, g); n++; }
    e->cars[r] = d->cars + o; e->id[r] = d->ids + o; e->ncar[r] = n - o; e->next[r] = 0; d->due[r] = w;
  }
  d->ncar = n;
  for (int l = 0; l < N->nl; l++) for (int v = e->ln[l].n ? e->ln[l].front : -1; v >= 0; v = e->veh[v].behind) {
    Veh *q = &e->veh[v]; q->key = rn(g); int r = M->app[l] >= 0 ? M->app[l] : N->in[l] ? M->head[l] : -1; if (r >= 0 && q->k < 31) q->moves = route(M, d->share, M->dapp[r][(q->moves >> (2 * q->k)) & 3], q->k + 1, q->moves, g);
  }
}
// what a light cannot know: how fast each driver likes to go. A new guess for every car on the road, not below the speed it drives now
static void guess(World *d, double spread, Rng *g) {
  Env *e = &d->e; const Net *N = &NETS[e->net]; if (spread <= 0) return;
  for (int l = 0; l < N->nl; l++) for (int v = e->ln[l].n ? e->ln[l].front : -1; v >= 0; v = e->veh[v].behind) {
    Veh *q = &e->veh[v]; double low = q->v / N->vm[l], f = low; for (int i = 0; i < 30; i++) { f = 1 + spread * sqrt(-2 * log(1 - ru(g))) * cos(6.283185307179586 * ru(g)); if (f >= low) break; }
    q->sf = f < .2 ? .2 : f > 2 ? 2 : f; if (q->sf < low) q->sf = low;
  }
}
static double branch(World *d, int H, uint8_t *want) {
  double s = 0; int nj = NETS[d->e.net].nj;
  for (int t = 0; t < H && d->e.time < d->horizon; t++) { if (t) policy(d, want, 0, 0); step(d, want); for (int j = 0; j < nj; j++) s += d->cost[j]; }
  return s;
}
// more exact inputs to try out: the first eight cars on each road, from the stop line back: there or not, distance / 100 m, speed, turns left, turns right, seconds stood / 60
// then the traffic of the last minutes past the light and into the road, and the last greens (own direction, crossing) of this light and of those one and two ahead and behind
#define NX 60
static void firstcars(const World *w, int j, float *o) {
  const Env *e = &w->e; const Net *N = &NETS[e->net]; const Map *M = &MAPS[e->net]; memset(o, 0, sizeof(float) * 4 * NX);
  for (int a = 0; a < 4; a++) {
    int l = M->road[4 * j + a], n = 0;
    for (int v = e->ln[l].n ? e->ln[l].front : -1; v >= 0 && n < 8; v = e->veh[v].behind, n++) { const Veh *q = &e->veh[v]; float *x = o + a * NX + 6 * n; int m = (int)(q->moves >> (2 * q->k)) & 3; x[0] = 1; x[1] = (float)((N->len[l] - q->pos) / 100); x[2] = (float)(q->v / 13.89); x[3] = m == 2; x[4] = m == 0; x[5] = q->wait > 180 ? 3 : (float)q->wait / 60; }
    int r = 4 * j + a, f1 = M->dapp[r][1], b1 = M->feed[r][0], at[5] = {r, f1, f1 >= 0 ? M->dapp[f1][1] : -1, b1, b1 >= 0 ? M->feed[b1][0] : -1}; float *x = o + a * NX + 48; x[0] = 5 * w->flow[r][0]; x[1] = 5 * w->flow[r][1];
    for (int i = 0; i < 5; i++) if (at[i] >= 0) { const Light *G = &w->L[at[i] / 4]; int s = at[i] & 3; x[2 + 2 * i] = (float)(G->lg[s] > G->lg[s ^ 2] ? G->lg[s] : G->lg[s ^ 2]) / 60; x[3 + 2 * i] = (float)(G->lg[(s + 1) & 3] > G->lg[(s + 3) & 3] ? G->lg[(s + 1) & 3] : G->lg[(s + 3) & 3]) / 60; }
  }
}
// Drives w for secs seconds with the greedy policy, a share eps of the choices random. At a share p of the choices (p * plo where the best score leads
// by more than margin) it simulates the best, the second best, the current green and one more, and stores the inputs and each cost (NAN if not simulated).
int tl_compare(World *w, World *m, World *b, int secs, double p, double plo, double margin, double eps, int H, const float *rate, int end, double spread, uint64_t *seed, int cap, uint16_t *obs, uint8_t *phase, float *cost, uint16_t *extra) {
  Rng g = {*seed}; int nj = NETS[w->e.net].nj, n = 0; uint8_t want[MJ], mask[MJ]; float z[MJ][NP], o[OBS];
  for (int t = 0; t < secs && w->e.time < w->horizon; t++) {
    policy(w, want, z, mask); Seen S; int have = 0;
    for (int j = 0; j < nj; j++) {
      int k = mask[j]; if (!(k & (k - 1))) continue;
      int a = want[j], c = -1; for (int q = 0; q < NP; q++) if (q != a && (k >> q) & 1 && (c < 0 || z[j][q] > z[j][c])) c = q;
      if (ru(&g) >= (z[j][a] - z[j][c] <= margin ? p : p * plo) || n >= cap) continue;
      int set = 1 << a | 1 << c | ((k >> w->L[j].p) & 1) << w->L[j].p; int rest = k & ~set; if (rest) { int r = (int)(ru(&g) * __builtin_popcount(rest)); for (int q = 0; q < NP; q++) if ((rest >> q) & 1 && r-- == 0) set |= 1 << q; }
      if (!have) { look(w, &S); have = 1; } gather(w, &S, j, o); half(o, obs + (size_t)n * OBS, OBS); phase[n] = (uint8_t)w->L[j].p; if (extra) { float x[4 * NX]; firstcars(w, j, x); half(x, extra + (size_t)n * 4 * NX, 4 * NX); }
      copy(m, w); fresh(m, H, rate, end, spread, &g);
      for (int q = 0; q < NP; q++) { cost[6 * n + q] = NAN; if (!((set >> q) & 1)) continue; copy(b, m); uint8_t x[MJ]; memcpy(x, want, MJ); x[j] = (uint8_t)q; cost[6 * n + q] = (float)branch(b, H, x); }
      n++;
    }
    for (int j = 0; j < nj; j++) if (eps > 0 && mask[j] & (mask[j] - 1) && ru(&g) < eps) { int k = mask[j], r = (int)(ru(&g) * __builtin_popcount(k)); for (int q = 0; q < NP; q++) if ((k >> q) & 1 && r-- == 0) want[j] = (uint8_t)q; }
    step(w, want);
  }
  *seed = g.s; return n;
}
// ---- looking ahead: choices better than the policy's, as far as simulation can tell. Every open choice within margin of the best score is simulated for H seconds,
// up to K times with new luck, everyone following the policy afterwards. A choice replaces the policy's when it is cheaper by more than sure standard errors.
// The new luck covers arrivals, turns after the next light and drivers' whims. hide: also how fast each driver likes to go
typedef struct { double margin, sure; int K, H, hide, end; double spread; const float *rate; int turns, wait1, wait2; } Look;   // turns: lights decide one after the other, each knowing what the ones before it chose
// options 0 to 5 are the greens. 6 and 7 keep the current green for at least wait1 or wait2 more seconds, whatever the policy says
static double branch2(World *d, int H, uint8_t *want, int j, int keep) {
  double s = 0; int nj = NETS[d->e.net].nj, p = d->L[j].p;
  for (int t = 0; t < H && d->e.time < d->horizon; t++) { if (t) policy(d, want, 0, 0); if (t < keep) want[j] = (uint8_t)p; step(d, want); for (int i = 0; i < nj; i++) s += d->cost[i]; }
  return s;
}
#define NO 8
static void ahead(const World *w, World *m, World *b, const Look *c, Rng *g, uint8_t *pick, int64_t *count) {
  int nj = NETS[w->e.net].nj; uint8_t want[MJ], mask[MJ]; float z[MJ][NP]; policy(w, want, z, mask); memcpy(pick, want, MJ);
  for (int j = 0; j < nj; j++) {
    int k = mask[j], a = want[j], left = 0, p = w->L[j].p; if (!(k & (k - 1))) continue;
    for (int q = 0; q < NP; q++) if (q != a && (k >> q) & 1 && z[j][a] - z[j][q] <= c->margin) left |= 1 << q;
    if (left && (k >> p) & 1) { if (c->wait1) left |= 1 << 6; if (c->wait2) left |= 1 << 7; }
    count[0]++; if (!left) continue; count[1]++;
    double d[NO] = {0}, d2[NO] = {0}; int n = 0, all = left;
    while (n < c->K && left) {
      copy(m, w); fresh(m, c->H, c->rate, c->end, c->spread, g); if (c->hide) guess(m, c->spread, g); double base = 0; n++;
      for (int i = -1; i < NO; i++) {
        int q = i < 0 ? a : i; if (i >= 0 && !((left >> q) & 1)) continue;
        copy(b, m); uint8_t x[MJ]; memcpy(x, want, MJ); double y; if (q < 6) { x[j] = (uint8_t)q; y = branch(b, c->H, x); } else y = branch2(b, c->H, x, j, q == 6 ? c->wait1 : c->wait2); count[2]++;
        if (i < 0) base = y; else { d[q] += y - base; d2[q] += (y - base) * (y - base); }
      }
      if (n >= 4 && n % 2 == 0) for (int q = 0; q < NO; q++) if ((left >> q) & 1) { double u = d[q] / n, v = sqrt(fmax(d2[q] / n - u * u, 0) / (n - 1)) + 1e-9; if (u > 1.5 * v) { left &= ~(1 << q); all &= ~(1 << q); } else if (u < -3 * v && left == 1 << q) left = 0; }   // clearly worse: out. The only one left and clearly better: done
    }
    int best = a; double low = 0; for (int q = 0; q < NO; q++) if ((all >> q) & 1) { double u = d[q] / n, v = sqrt(fmax(d2[q] / n - u * u, 0) / (n - 1)) + 1e-9; if (u < -c->sure * v && u < low) { low = u; best = q < 6 ? q : p; } }
    count[3] += best != a; pick[j] = (uint8_t)best; if (c->turns) want[j] = (uint8_t)best;
  }
}
void tl_ahead(World *w, World *m, World *b, int secs, const Look *c, uint64_t *seed, int64_t *count) { Rng g = {*seed}; uint8_t pick[MJ]; for (int t = 0; t < secs && w->e.time < w->horizon; t++) { ahead(w, m, b, c, &g, pick, count); step(w, pick); } *seed = g.s; }
void tl_ahead_want(const World *w, World *m, World *b, const Look *c, uint64_t *seed, uint8_t *want, int64_t *count) { Rng g = {*seed}; ahead(w, m, b, c, &g, want, count); *seed = g.s; }
static double worth(const World *w) { Seen S; float o[OBS]; look(w, &S); double v = 0; for (int j = 0; j < NETS[w->e.net].nj; j++) { gather(w, &S, j, o); v += an_value(o, w->L[j].p); } return v; }   // the critic's sum over all lights
// like tl_compare, but simulates each choice with K different futures and keeps the cost so far and the cars still in the system at several moments
int tl_probe(World *w, World *m, World *b, int secs, double p, double plo, double margin, int K, int nm, const int *marks, const float *rate, int end, double spread, uint64_t *seed, int cap, uint16_t *obs, uint8_t *phase, float *cost, float *cars, float *value) {
  Rng g = {*seed}; const Net *N = &NETS[w->e.net]; int nj = N->nj, n = 0; uint8_t want[MJ], mask[MJ]; float z[MJ][NP], o[OBS];
  for (int t = 0; t < secs && w->e.time < w->horizon; t++) {
    policy(w, want, z, mask); Seen S; int have = 0;
    for (int j = 0; j < nj; j++) {
      int k = mask[j]; if (!(k & (k - 1))) continue;
      int a = want[j], c = -1; for (int q = 0; q < NP; q++) if (q != a && (k >> q) & 1 && (c < 0 || z[j][q] > z[j][c])) c = q;
      if (ru(&g) >= (z[j][a] - z[j][c] <= margin ? p : p * plo) || n >= cap) continue;
      int set = 1 << a | 1 << c | ((k >> w->L[j].p) & 1) << w->L[j].p; int rest = k & ~set; if (rest) { int r = (int)(ru(&g) * __builtin_popcount(rest)); for (int q = 0; q < NP; q++) if ((rest >> q) & 1 && r-- == 0) set |= 1 << q; }
      if (!have) { look(w, &S); have = 1; } gather(w, &S, j, o); half(o, obs + (size_t)n * OBS, OBS); phase[n] = (uint8_t)w->L[j].p;
      for (int f = 0; f < K; f++) {
        copy(m, w); fresh(m, marks[nm - 1], rate, end, spread, &g);
        for (int q = 0; q < NP; q++) {
          float *C = cost + ((size_t)n * K + f) * 6 * nm + q * nm, *A = cars + ((size_t)n * K + f) * 6 * nm + q * nm, *B = value + ((size_t)n * K + f) * 6 * nm + q * nm; for (int i = 0; i < nm; i++) C[i] = A[i] = B[i] = NAN; if (!((set >> q) & 1)) continue;
          copy(b, m); uint8_t x[MJ]; memcpy(x, want, MJ); x[j] = (uint8_t)q; double s = 0; int i = 0;
          for (int u = 0; i < nm; u++) { if (b->e.time < b->horizon) { if (u) policy(b, x, 0, 0); step(b, x); for (int v = 0; v < nj; v++) s += b->cost[v]; } if (u + 1 == marks[i]) { int in = b->e.on; for (int r = 0; r < N->ne; r++) in += b->due[r] - b->e.next[r]; C[i] = (float)s; B[i] = (float)worth(b); A[i++] = (float)in; } }
        }
      }
      n++;
    }
    step(w, want);
  }
  *seed = g.s; return n;
}
void tl_scratch(World *w) { if (!w->cars) { w->cars = malloc(sizeof(Car) * MAXCAR); w->ids = malloc(sizeof(int) * MAXCAR); w->trip = malloc(4); w->delay = malloc(4); for (int i = 0; i < MAXCAR; i++) w->ids[i] = i; } }

// ---- driving another simulator: put its cars into w and ask for the lights
// cars[i]: lane, how many lights it has passed. pos, speed. moves: its turns, 2 bits per light
void tl_load(World *w, int net, int phases, int time, int n, const int *lane, const int *k, const double *pos, const double *v, const uint64_t *moves) {
  Env *e = &w->e; const Net *N = &NETS[net]; e->net = net; e->time = time; w->phases = phases; w->horizon = 1 << 30; e->nact = 0;
  for (int l = 0; l < N->nl; l++) { e->ln[l].n = 0; e->ln[l].np = 0; e->ln[l].front = e->ln[l].rear = -1; e->active[l] = 0; }
  for (int i = 0; i < n; i++) {   // cars come sorted from the front of each lane to its back
    Veh *q = &e->veh[i]; q->lane = (int16_t)lane[i]; q->pos = pos[i]; q->v = v[i]; q->k = (uint8_t)k[i]; q->moves = moves[i]; q->nfur = 0; int l = lane[i]; if (!e->ln[l].n) { e->act[e->nact++] = (int16_t)l; e->active[l] = 1; } addrear(e, l, i);
  }
}
// completes what tl_load filled, so that the traffic can be simulated from here. wait: seconds a car has stood. in: the second it entered the junction it is on,
// in2: the second it passed the place where left turns wait. last: what the lights showed in the last second
static int before(const Net *N, const Veh *q, int l) {   // the lane this car drove on before l
  if (N->in[l]) return N->pred[l];
  if (!q->k) return -1;
  int m = (int)(q->moves >> (2 * (q->k - 1))) & 3; for (int k = 0; k < N->nk; k++) { const Link *K = &N->link[k]; if (K->to == l && K->via < 0 && N->in[K->from] && N->link[N->lentry[K->from]].idx % 3 == m) return K->from; } return -1;
}
void tl_rebuild(World *w, double sigma, int n, const int *wait, const int *in, const int *in2, const char *last) {
  Env *e = &w->e; const Net *N = &NETS[e->net]; e->sigma = sigma; e->trip = e->delay = 0; e->on = e->high = n; e->nfree = e->done = e->lost = 0; memset(e->changed, 0, sizeof e->changed); memcpy(e->sig, last, 12 * (size_t)N->nj); w->ncar = n;
  for (int r = 0; r < N->ne; r++) e->ncar[r] = e->next[r] = w->due[r] = 0;
  for (int k = 0; k < N->nk; k++) e->head[k] = -1;
  for (int i = 0; i < n; i++) {
    Veh *q = &e->veh[i]; int l = q->lane, box = N->in[l], part2 = box && N->in[N->pred[l]]; q->car = q->rank = i; q->key = 0; q->loss = 0; q->late = 0; q->sf = dmax(1, q->v / N->vm[l]); q->wait = wait[i]; q->stuck = q->v < HALT; q->nreg = 0;
    q->et = q->ety = box ? in[i] : NEVER; q->ect = !box ? NEVER : part2 ? in2[i] : N->link[N->lentry[l]].bits & CONT ? NEVER : in[i];
    double b = q->pos - LEN; for (int p = l; b < 0 && q->nfur < 3;) { p = before(N, q, p); if (p < 0) break; q->fur[q->nfur++] = (int16_t)p; Lane *L = &e->ln[p]; if (L->np < 4) L->part[L->np++] = (int16_t)i; b += N->len[p]; }
    q->back = b;
  }
  for (int l = 0; l < N->nl; l++) if (e->ln[l].np > 1) sortpart(e, N, l);
  announce(e, N);
}
// the same view taken from a simulated world, to test tl_rebuild. Returns the number of cars
int tl_view(const World *w, int *lane, int *k, double *pos, double *v, uint64_t *moves, int *wait, int *in, int *in2, char *last) {
  const Env *e = &w->e; const Net *N = &NETS[e->net]; int n = 0; memcpy(last, e->sig, 12 * (size_t)N->nj);
  for (int l = 0; l < N->nl; l++) for (int i = e->ln[l].n ? e->ln[l].front : -1; i >= 0; i = e->veh[i].behind) { const Veh *q = &e->veh[i]; lane[n] = l; k[n] = q->k; pos[n] = q->pos; v[n] = q->v; moves[n] = q->moves; wait[n] = q->wait; in[n] = q->ety; in2[n] = q->ect; n++; }
  return n;
}
void tl_same_lights(World *d, const World *s) { memcpy(d->L, s->L, sizeof d->L); }
// a new hour of luck from here on, for comparisons
double tl_cost(World *w, int secs) { double s = 0; uint8_t want[MJ]; for (int t = 0; t < secs; t++) { policy(w, want, 0, 0); step(w, want); for (int j = 0; j < NETS[w->e.net].nj; j++) s += w->cost[j]; } return s; }
void tl_fresh(World *d, const World *s, int sec, const float *rate, int end, double spread, int hide, uint64_t *seed) { Rng g = {*seed}; copy(d, s); fresh(d, sec, rate, end, spread, &g); if (hide) guess(d, spread, &g); *seed = g.s; }
void tl_request(World *w, const uint8_t *want) { for (int j = 0; j < NETS[w->e.net].nj; j++) advance(&w->L[j], want[j], w->phases); }
void tl_dark(World *w) { memset(w->L, 0, sizeof w->L); }

// ---- the plain simulator, for comparisons with SUMO
void ts_reset(Env *e, int net, double sigma, const Car *cars, const int *ids, const int *n, float *trip, float *delay) {
  memset(e, 0, offsetof(Env, veh)); e->net = net; e->sigma = sigma; e->trip = trip; e->delay = delay; for (int k = 0; k < MK; k++) e->head[k] = -1;
  for (int r = 0, o = 0; r < NETS[net].ne; o += n[r++]) { e->cars[r] = cars + o; e->id[r] = ids + o; e->ncar[r] = n[r]; e->next[r] = 0; }
}
void ts_signal(Env *e, int j, const char *s) { memcpy(e->sig[j], s, 12); }
int ts_dump(const Env *e, int32_t *ii, double *dd) {   // every car on the road: car, lane, wait | pos, speed, loss
  int n = 0; const Net *N = &NETS[e->net];
  for (int l = 0; l < N->nl; l++) for (int v = e->ln[l].n ? e->ln[l].front : -1; v >= 0; v = e->veh[v].behind) { const Veh *q = &e->veh[v]; ii[4 * n] = q->car; ii[4 * n + 1] = l; ii[4 * n + 2] = q->wait; ii[4 * n + 3] = q->nfur; dd[3 * n] = q->pos; dd[3 * n + 1] = q->v; dd[3 * n + 2] = q->loss; n++; }
  return n;
}
void ts_stat(const Env *e, int *o) { o[0] = e->time; o[1] = e->on; o[2] = e->done; o[3] = e->lost; o[4] = e->high; }
