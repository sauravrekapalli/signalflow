// SPDX-License-Identifier: EPL-2.0
// Copyright (c) 2026 Saurav Rekapalli
// Rollout-based policy improvement on top of vec.c: how much better than a trained policy can a one-step lookahead do?
#include "obs3.c"
#include "net.h"
float net4_logit(const float *x); float net5_logit(const float *a, const float *g); static int NETMODE = 0; void roll_mode(int m) { NETMODE = m; }

typedef struct { uint64_t s; } Rng;
static inline uint64_t rn(Rng *r) { uint64_t z = (r->s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static inline double ru(Rng *r) { return (rn(r) >> 11) * (1.0 / 9007199254740992.0); }

static void env_copy(Env *d, const Env *s) {
  d->N = s->N; d->nj = s->nj; d->nc = s->nc; d->time = s->time; d->sigma = s->sigma; d->sdev = s->sdev; d->key = s->key; d->horizon = s->horizon; d->done_loss = 0; d->done_n = 0; d->trip = 0; d->trip_cap = 0;
  memcpy(d->light, s->light, sizeof(s->light));
  for (int c = 0; c < s->nc; c++) {
    const Road *a = &s->road[c]; Road *b = &d->road[c]; b->n = a->n; memcpy(b->veh, a->veh, sizeof(Veh) * a->n);
    d->base[c] = s->base[c] + a->di; int k = a->nd - a->di; if (k > 160) k = 160; b->di = 0; b->nd = k; memcpy(b->dep, a->dep + a->di, sizeof(int) * k);
  }
}
// replace arrivals that have not happened yet with a fresh draw at the given rates
static void redraw(Env *d, int sec, const float *rate, int end, Rng *g) {
  for (int c = 0; c < d->nc; c++) {
    Road *b = &d->road[c]; int k = 0;
    while (k < b->nd && b->dep[k] < d->time) k++;   // already waiting outside, known to the controller
    int stop = d->time + sec < end ? d->time + sec : end;
    for (int t = d->time; t < stop; t++) if (ru(g) < rate[c] && k < MAXDEP) b->dep[k++] = t;
    b->nd = k;
  }
}
static inline int free_(const Light *L, int dt) { return !(L->yellow || L->elapsed + dt < MIN_GREEN); }
// what net5 reads for one approach: 29 own cells, density, queue, signal ahead (green for me, green across, yellow, elapsed), signal behind,
// 14 cells of the street ahead, 14 of the streets crossing it at the light ahead, 14 of those at the light behind
#define F5 81
#define FMAX (F5 + 2 * NB_UP)
static int G_SPD = 0, FI = F5;   // speed channels: 0 none, 1 how slow the cars of a cell are, 2 also how slow its slowest car is
void net5_inputs(int n); void roll_speeds(int k) { G_SPD = k; FI = F5 + k * NB_UP; net5_inputs(FI); }
static inline void street(const Env *e, int q, int s, float *o) {   // first 14 cells of approach s at junction q, clipped like the repo's
  if (q < 0) return;
  float c[NB_ST] = {0}; int c_ = G_cor[q][s], own = 2 * G_k[q][s]; const Road *r = &e->road[c_];
  for (int i = 0; i < r->n; i++) { const Veh *v = &r->veh[i]; if (v->lane > own) continue; if (v->lane < own - 2) break; if (!seen(e, c_, v)) continue;
    double x = G_L[v->lane] - v->pos + shake(e, c_, v); for (int l = v->lane + 1; l <= own; l++) x += G_L[l]; double u = x / 13.89 - 0.5; if (u < 0) u = 0; if (u >= NB_ST) continue; int k = (int)u; double f = u - k; c[k] += (float)(1 - f); if (k + 1 < NB_ST) c[k + 1] += (float)f; }
  for (int b = 0; b < NB_ST; b++) o[b] += fminf(1.f, c[b] * (float)(7.5 / 13.89));
}
static void features5(const Env *e, int j, float *a, float *g) {
  float o[45 + 4 * NB_UP]; observe_repo(e, j, 1, o); memset(a, 0, sizeof(float) * 4 * F5);
  for (int d = 0; d < 4; d++) {
    float *x = a + d * F5; int up = G_nb[j][(d + 2) & 3], dn = G_nb[j][d], k = d & 1;
    memcpy(x, o + 45 + 29 * d, 29 * 4); x[29] = o[4 + d]; x[30] = o[8 + d];
    const float *s = o + 29 + 4 * d, *u = o + 29 + 4 * ((d + 2) & 3); x[31] = s[k]; x[32] = s[1 - k]; x[33] = s[2]; x[34] = s[3]; x[35] = u[k]; x[36] = u[1 - k]; x[37] = u[2]; x[38] = u[3];
    street(e, dn, d, x + 39); street(e, dn, (d + 1) & 3, x + 53); street(e, dn, (d + 3) & 3, x + 53); street(e, up, (d + 1) & 3, x + 67); street(e, up, (d + 3) & 3, x + 67);
  }
  g[0] = o[1] > 0; g[1] = o[2]; g[2] = o[3]; g[3] = o[12];
}
void features5_vec(const Env *E, int i, int j, float *a, float *g) { features5(&E[i], j, a, g); }
static float decide(const Env *e, int j) { float o[MAXDIM]; if (NETMODE == 5) { float g[4]; features5(e, j, o, g); return net5_logit(o, g); } if (NETMODE == 4) { observe_repo(e, j, 1, o); return net4_logit(o); } observe(e, j, 0, o); return net_logit(o); }

// what all lights can see, gathered once per second. Same numbers as features5
typedef struct { float cell[MAXC][MAXN][32], slow[MAXC][MAXN][32], worst[MAXC][MAXN][32], dens[MAXC][MAXN], queue[MAXC][MAXN]; } Seen;
static inline void see(Seen *S, int c, int k, double x, double v) {
  if (!G_SPD) { put(S->cell[c][k], 0, NB_UP, x, 0); return; }
  put(S->cell[c][k], S->slow[c][k], NB_UP, x, v); int b = (int)(x / 13.89); float q = (float)(1 - v / VMAX); if (b < NB_UP && q > S->worst[c][k][b]) S->worst[c][k][b] = q;
}
static void look(const Env *e, Seen *S) {
  int N = e->N; memset(S->cell, 0, sizeof(S->cell[0]) * e->nc); if (G_SPD) { memset(S->slow, 0, sizeof(S->slow[0]) * e->nc); memset(S->worst, 0, sizeof(S->worst[0]) * e->nc); }
  for (int c = 0; c < e->nc; c++) {
    const Road *r = &e->road[c]; int n[MAXN] = {0}, h[MAXN] = {0};
    for (int i = 0; i < r->n; i++) {
      const Veh *q = &r->veh[i]; int l = q->lane, k = (l + 1) / 2; if (k >= N) continue;   // the next light: its approach is lane 2k, the junction behind that is 2k-1
      double x = G_L[l] - q->pos;
      if (l & 1) { see(S, c, k, x + G_L[l + 1], q->v); continue; }
      n[k]++; h[k] += q->v < 0.1; see(S, c, k, x, q->v); if (k + 1 < N) { x += G_L[l + 1]; x += G_L[l + 2]; see(S, c, k + 1, x, q->v); }
    }
    for (int k = 0; k < N; k++) { double cap = G_L[2 * k] / 7.5; S->dens[c][k] = (float)fmin(1., n[k] / cap); S->queue[c][k] = (float)fmin(1., h[k] / cap); for (int b = 0; b < 32; b++) S->cell[c][k][b] = fminf(1.f, S->cell[c][k][b] * (float)(7.5 / 13.89)); if (G_SPD) for (int b = 0; b < 32; b++) S->slow[c][k][b] = fminf(1.f, S->slow[c][k][b] * (float)(7.5 / 13.89)); }
  }
}
static void gather(const Env *e, const Seen *S, int j, float *a, float *g) {
  memset(a, 0, sizeof(float) * 4 * FI);
  for (int d = 0; d < 4; d++) {
    float *x = a + d * FI; int c = G_cor[j][d], k = G_k[j][d], up = G_nb[j][(d + 2) & 3], dn = G_nb[j][d], ax = d & 1;
    memcpy(x, S->cell[c][k], 29 * 4); x[29] = S->dens[c][k]; x[30] = S->queue[c][k];
    for (int w = 0; w < 2; w++) {
      int q = w ? up : dn; if (q < 0) continue; const Light *L = &e->light[q]; float *s = x + 31 + 4 * w; s[0] = L->phase == ax; s[1] = L->phase != ax; s[2] = L->yellow > 0; s[3] = L->yellow ? 0 : (float)L->elapsed / 60;
      const float *l = S->cell[G_cor[q][(d + 1) & 3]][G_k[q][(d + 1) & 3]], *r = S->cell[G_cor[q][(d + 3) & 3]][G_k[q][(d + 3) & 3]]; float *o = x + 53 + 14 * w; for (int b = 0; b < NB_ST; b++) o[b] = l[b] + r[b];
    }
    if (dn >= 0) memcpy(x + 39, S->cell[G_cor[dn][d]][G_k[dn][d]], NB_ST * 4);
    if (G_SPD) memcpy(x + F5, S->slow[c][k], NB_UP * 4);
    if (G_SPD > 1) memcpy(x + F5 + NB_UP, S->worst[c][k], NB_UP * 4);
  }
  const Light *L = &e->light[j]; g[0] = L->phase == 1; g[1] = L->yellow ? 1 : L->elapsed + 1 >= MIN_GREEN; g[2] = L->yellow > 0; g[3] = L->yellow ? 0 : (float)L->elapsed / 60;
}
static void greedy(const Env *e, int dt, uint8_t *want, float *z) {
  Seen S; int have = 0, quick = NETMODE == 5 && G_never <= 0 && G_blink <= 0 && G_noise <= 0;
  for (int j = 0; j < e->nj; j++) {
    int p = e->light[j].phase; want[j] = p; if (z) z[j] = 0; if (!free_(&e->light[j], dt)) continue;
    float q; if (quick) { float a[4 * FMAX], g[4]; if (!have) { look(e, &S); have = 1; } gather(e, &S, j, a, g); q = net5_logit(a, g); } else q = decide(e, j);
    if (z) z[j] = q; if (q > 0) want[j] = 1 - p;
  }
}
// largest difference between the two ways to compute the inputs
double check_inputs(const Env *e) { Seen S; look(e, &S); double w = 0; for (int j = 0; j < e->nj; j++) { float a[4 * F5], b[4 * F5], g[4], h[4]; gather(e, &S, j, a, g); features5(e, j, b, h); for (int i = 0; i < 4 * F5; i++) w = fmax(w, fabs(a[i] - b[i])); for (int i = 0; i < 4; i++) w = fmax(w, fabs(g[i] - h[i])); } return w; }
static double run(Env *d, int dt, int steps, const uint8_t *first, double gamma) {
  uint8_t w[MAXN * MAXN]; double rew[MAXN * MAXN], tot = 0, g = 1; memcpy(w, first, d->nj);
  for (int s = 0; s < steps; s++) {
    if (s) greedy(d, dt, w, 0);
    int done = fs_step(d, w, dt, rew); for (int j = 0; j < d->nj; j++) tot -= g * rew[j]; g *= gamma;
    if (done) break;
  }
  return tot;
}
// one episode. K=0: the plain policy. K<0: rollouts see the true future arrivals. K>0: K sampled futures.
// out: number of decisions, number changed, and mean gain claimed
void roll_episode(Env *e, int dt, int H, int K, const float *rate, int end, double gamma, uint64_t seed, double margin, double *out) {
  static __thread Env a, b; Rng g = {seed}; uint8_t w[MAXN * MAXN]; double rew[MAXN * MAXN]; out[0] = out[1] = out[2] = 0;
  while (1) {
    greedy(e, dt, w, 0);
    if (K) for (int j = 0; j < e->nj; j++) {
      if (!free_(&e->light[j], dt)) continue;
      uint8_t w2[MAXN * MAXN]; memcpy(w2, w, e->nj); w2[j] ^= 1; double d = 0; int n = K < 0 ? 1 : K;
      for (int k = 0; k < n; k++) {
        env_copy(&a, e); if (K > 0) redraw(&a, H * dt, rate, end, &g);
        env_copy(&b, &a);
        d += run(&a, dt, H, w, gamma) - run(&b, dt, H, w2, gamma);
      }
      d /= n; out[0]++;
      if (d > margin) { w[j] ^= 1; out[1]++; out[2] += d; }
    }
    if (fs_step(e, w, dt, rew)) break;
  }
}
// Exact credit for training. Drives e for `secs` seconds with the greedy policy (each choice flipped with probability eps). At a share p
// of the open decisions it simulates both choices for H seconds, the current policy driving every light afterwards and the same arrivals
// in both, and stores the inputs and G = time loss if the light holds minus time loss if it leaves (all lights, car-seconds).
int roll_collect(Env *e, int secs, double p, double eps, int H, double gamma, uint64_t *seed, int cap, float *obs, float *gain) {
  static __thread Env a, b; Rng g = {*seed}; uint8_t w[MAXN * MAXN]; double rew[MAXN * MAXN]; int n = 0;
  for (int t = 0; t < secs && e->time < e->horizon; t++) {
    greedy(e, 1, w, 0);
    for (int j = 0; j < e->nj; j++) {
      if (n >= cap || !free_(&e->light[j], 1) || ru(&g) >= p) continue;
      uint8_t w2[MAXN * MAXN]; memcpy(w2, w, e->nj); w2[j] ^= 1; env_copy(&a, e); env_copy(&b, e);
      double d = run(&b, 1, H, w2, gamma) - run(&a, 1, H, w, gamma);   // loss of the other choice minus loss of the policy's choice
      if (NETMODE == 5) observe_nbcells(e, j, 1, obs + (size_t)n * DIM5); else if (NETMODE == 4) observe_repo(e, j, 1, obs + (size_t)n * 161); else observe(e, j, 0, obs + (size_t)n * DIMN); gain[n++] = (float)(w[j] == e->light[j].phase ? -d : d);
    }
    for (int j = 0; j < e->nj; j++) if (eps > 0 && free_(&e->light[j], 1) && ru(&g) < eps) w[j] ^= 1;
    fs_step(e, w, 1, rew);
  }
  *seed = g.s; return n;
}

// Exact credit for training. Drives e for `secs` seconds with the greedy policy (each choice flipped with probability eps). At a share p
// of the open decisions it simulates both choices for H seconds, the current policy driving every light afterwards and the same arrivals
// in both, and stores the inputs and G = time loss if the light holds minus time loss if it leaves (all lights, car-seconds).
// Close calls (the policy's answer between zlo and zhi) are always candidates, clear ones only at a share plo. prob gets the total share.
int roll_focus(Env *e, int secs, double p, double eps, int H, double gamma, uint64_t *seed, int cap, float *obs, float *gain, double zlo, double zhi, double plo, float *prob) {
  static __thread Env a, b; Rng g = {*seed}; uint8_t w[MAXN * MAXN]; double rew[MAXN * MAXN]; float z[MAXN * MAXN]; int n = 0;
  for (int t = 0; t < secs && e->time < e->horizon; t++) {
    greedy(e, 1, w, z);
    for (int j = 0; j < e->nj; j++) {
      double pj = z[j] >= zlo && z[j] <= zhi ? p : p * plo;
      if (n >= cap || !free_(&e->light[j], 1) || ru(&g) >= pj) continue;
      prob[n] = (float)pj;
      uint8_t w2[MAXN * MAXN]; memcpy(w2, w, e->nj); w2[j] ^= 1; env_copy(&a, e); env_copy(&b, e);
      double d = run(&b, 1, H, w2, gamma) - run(&a, 1, H, w, gamma);   // loss of the other choice minus loss of the policy's choice
      if (NETMODE == 5) observe_nbcells(e, j, 1, obs + (size_t)n * DIM5); else if (NETMODE == 4) observe_repo(e, j, 1, obs + (size_t)n * 161); else observe(e, j, 0, obs + (size_t)n * DIMN); gain[n++] = (float)(w[j] == e->light[j].phase ? -d : d);
    }
    for (int j = 0; j < e->nj; j++) if (eps > 0 && free_(&e->light[j], 1) && ru(&g) < eps) w[j] ^= 1;
    fs_step(e, w, 1, rew);
  }
  *seed = g.s; return n;
}
