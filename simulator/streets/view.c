// SPDX-License-Identifier: EPL-2.0
// Copyright (c) 2026 Saurav Rekapalli
// What a light can see. Each of its four approaches is described by blocks of numbers, chosen at run time with view_set.
// All lights share one pass over the cars (look), then each light collects its own numbers (gather).
#include "sim.c"
#define NB 29             // cells of 13.89 m (one second of free travel), counted from a stop line
#define NS 14             // cells kept of the streets next to the neighbouring lights
#define CELL 13.89
#define FULL (7.5 / 13.89)   // a cell holds 13.89 / 7.5 stopped cars
#define BINS 13           // hat functions for a distance, centres at 6, 8, .., 30 cells
#define NLONG 10         // coarse cells of three cells each, for cars beyond the last cell
enum { V_BASE, V_SPLIT, V_FAR, V_DIST, V_BINS, V_OUT, V_OUTFAR, V_SIG2, V_FLOW, V_COUNT, V_LONG, V_HABIT, V_CROSS, V_AHEAD, V_BLOCKS };
static const int V_SIZE[V_BLOCKS] = {110, 2 * NB, NB, 2, 2 * BINS, NB, NB, 10, 2, 4, NLONG, 10, 2 * (NB - NS), NB - NS};
static int V_ON[V_BLOCKS] = {1}, V_AT[V_BLOCKS] = {0}, V_DIM = 110, V_CARS_AHEAD = 0;
#define VMAXF 384
int view_set(int mask) {
  int p = 0; for (int b = 0; b < V_BLOCKS; b++) { V_ON[b] = b == 0 || (mask >> b & 1); V_AT[b] = p; if (V_ON[b]) p += V_SIZE[b]; }
  V_CARS_AHEAD = V_ON[V_OUT] || V_ON[V_OUTFAR]; return V_DIM = p;
}

typedef struct {
  float cell[32], slow[32];     // cars up to the light behind and on the street that feeds it, and how slow they are
  float back[32], bslow[32];    // of those, the ones that still have to pass the light behind
  float far[32];                // cars that still have to pass two lights or more
  float out[32], outf[32];      // cars that have passed this light: before and after the next light, by distance from this one
  float lng[NLONG + 1];         // cars that have to pass this light, 400 to 830 m away
  float dens, queue, n, h;      // the approach lane: share of its room taken by cars, by stopped cars, and the two counts
} Side;
typedef struct { Side s[MAXC][MAXK]; } Seen;

static inline void put(float *cnt, float *slow, double x, float s) {   // a car is shared between the two nearest cell centres. Cars beyond the last cell fade out
  double u = x / CELL - 0.5; if (u < 0) u = 0; if (u >= NB) return;
  int i = (int)u; float f = (float)(u - i);
  cnt[i] += 1 - f; cnt[i + 1] += f; if (slow) { slow[i] += (1 - f) * s; slow[i + 1] += f * s; }
}
static inline void fill(float *restrict v) { for (int b = 0; b < 32; b++) { float x = v[b] * (float)FULL; v[b] = x < 1 ? x : 1; } }
static void look(const Env *e, Seen *S) {
  const Geo *g = e->g;
  for (int c = 0; c < e->nc; c++) {
    const Road *r = &e->road[c]; const int K = g->K[c]; const double *at = g->B[c], *stop = g->S[c]; Side *s = S->s[c]; memset(s, 0, sizeof(Side) * K);
    for (int i = 0; i < r->n; i++) {
      const Veh *q = &r->veh[i]; int l = q->lane, k0 = (l + 1) / 2; double X = at[l] + q->pos; float slow = (float)(1.0 - q->v / VMAX);   // k0: the next light of this car
      if (k0 < K && !(l & 1)) { s[k0].n += 1; s[k0].h += q->v < 0.1; }
      for (int k = k0; k < K; k++) {
        double x = stop[k] - X;
        if (x >= (NB + .5) * CELL) { if (!V_ON[V_LONG]) break; double u = (x / CELL - NB - .5) / 3; if (u >= NLONG) break; int b = (int)u; float f = (float)(u - b); s[k].lng[b] += 1 - f; s[k].lng[b + 1] += f; continue; }
        if (k - k0 < 2) { put(s[k].cell, s[k].slow, x, slow); if (k > k0) put(s[k].back, s[k].bslow, x, slow); } else put(s[k].far, 0, x, 0);
      }
      if (V_CARS_AHEAD) for (int k = k0 - 1; k >= 0; k--) { double x = X - stop[k]; if (x >= (NB + .5) * CELL) break; put(k == k0 - 1 ? s[k].out : s[k].outf, 0, x, 0); }
    }
    for (int k = 0; k < K; k++) {
      Side *a = &s[k]; double cap = g->L[c][2 * k] / 7.5; a->dens = (float)fmin(1., a->n / cap); a->queue = (float)fmin(1., a->h / cap);
      fill(a->cell); fill(a->slow); fill(a->back); fill(a->bslow); fill(a->far); if (V_CARS_AHEAD) { fill(a->out); fill(a->outf); }
    }
  }
}
static inline void signal(const Env *e, int q, int ax, float *s) {   // a light as the drivers of this street see it
  if (q < 0) return; const Light *L = &e->light[q]; s[0] = L->phase == ax; s[1] = L->phase != ax; s[2] = L->yellow > 0; s[3] = L->yellow ? 0 : (float)L->elapsed / 60;
}
static inline void bins(double metres, float *o) { double u = (metres / CELL - 6) / 2; u = u < 0 ? 0 : u > BINS - 1 ? BINS - 1 : u; int i = (int)u; float f = (float)(u - i); o[i] = 1 - f; if (i + 1 < BINS) o[i + 1] = f; }
static void gather(const Env *e, const Seen *S, int j, float *a, float *own) {
  const Geo *g = e->g; memset(a, 0, sizeof(float) * 4 * V_DIM);
  for (int d = 0; d < 4; d++) {
    float *x = a + d * V_DIM; int c = g->cor[j][d], k = g->k[j][d], K = g->K[c], up = g->nb[j][(d + 2) & 3], dn = g->nb[j][d], ax = d & 1; const Side *s = &S->s[c][k];
    memcpy(x, s->cell, NB * 4); x[29] = s->dens; x[30] = s->queue; signal(e, dn, ax, x + 31); signal(e, up, ax, x + 35);
    if (dn >= 0) memcpy(x + 39, S->s[g->cor[dn][d]][g->k[dn][d]].cell, NS * 4);
    for (int w = 0; w < 2; w++) {   // the streets that cross ours at the light ahead and at the light behind, both sides added
      int q = w ? up : dn; if (q < 0) continue; const float *l = S->s[g->cor[q][(d + 1) & 3]][g->k[q][(d + 1) & 3]].cell, *r = S->s[g->cor[q][(d + 3) & 3]][g->k[q][(d + 3) & 3]].cell; float *o = x + 53 + NS * w; for (int b = 0; b < NS; b++) o[b] = l[b] + r[b];
    }
    memcpy(x + 81, s->slow, NB * 4);
    if (V_ON[V_SPLIT]) { float *o = x + V_AT[V_SPLIT]; memcpy(o, s->back, NB * 4); memcpy(o + NB, s->bslow, NB * 4); }
    if (V_ON[V_FAR]) memcpy(x + V_AT[V_FAR], s->far, NB * 4);
    double du = k ? g->S[c][k] - g->S[c][k - 1] : g->S[c][0], dd = k + 1 < K ? g->S[c][k + 1] - g->S[c][k] : 0;   // to the light behind, or to where the road begins, and to the light ahead
    if (V_ON[V_DIST]) { float *o = x + V_AT[V_DIST]; o[0] = (float)(du / 400); o[1] = (float)(dd / 400); }
    if (V_ON[V_BINS]) { float *o = x + V_AT[V_BINS]; bins(du, o); if (dn >= 0) bins(dd, o + BINS); }
    if (V_ON[V_OUT]) memcpy(x + V_AT[V_OUT], s->out, NB * 4);
    if (V_ON[V_OUTFAR]) memcpy(x + V_AT[V_OUTFAR], s->outf, NB * 4);
    if (V_ON[V_SIG2]) {
      float *o = x + V_AT[V_SIG2]; if (k + 2 < K) { signal(e, g->cj[c][k + 2], ax, o); o[4] = (float)((g->S[c][k + 2] - g->S[c][k]) / 400); }
      if (k > 1) { signal(e, g->cj[c][k - 2], ax, o + 5); o[9] = (float)((g->S[c][k] - g->S[c][k - 2]) / 400); }
    }
    if (V_ON[V_FLOW]) { float *o = x + V_AT[V_FLOW]; o[0] = 5 * e->flow[c][k]; o[1] = 5 * e->flow[c][0]; }
    if (V_ON[V_LONG]) { float *o = x + V_AT[V_LONG]; for (int b = 0; b < NLONG; b++) o[b] = fminf(1, s->lng[b] * (float)(FULL / 3)); }
    if (V_ON[V_HABIT]) {   // last green of this street and of the crossing one: here, at the light ahead and behind, two ahead and two behind
      float *o = x + V_AT[V_HABIT]; int q[5] = {j, dn, up, k + 2 < K ? g->cj[c][k + 2] : -1, k > 1 ? g->cj[c][k - 2] : -1}; for (int b = 0; b < 5; b++) if (q[b] >= 0) { o[2 * b] = e->light[q[b]].last[ax] / 60.f; o[2 * b + 1] = e->light[q[b]].last[1 - ax] / 60.f; }
    }
    if (V_ON[V_CROSS]) for (int w = 0; w < 2; w++) {   // the rest of the crossing streets
      int q = w ? up : dn; if (q < 0) continue; const float *l = S->s[g->cor[q][(d + 1) & 3]][g->k[q][(d + 1) & 3]].cell, *r = S->s[g->cor[q][(d + 3) & 3]][g->k[q][(d + 3) & 3]].cell; float *o = x + V_AT[V_CROSS] + (NB - NS) * w; for (int b = NS; b < NB; b++) o[b - NS] = l[b] + r[b];
    }
    if (V_ON[V_AHEAD] && dn >= 0) memcpy(x + V_AT[V_AHEAD], S->s[c][k + 1].cell + NS, (NB - NS) * 4);
    if (V_ON[V_COUNT]) { float *o = x + V_AT[V_COUNT]; o[0] = s->n / 25; o[1] = s->h / 25; if (dn >= 0) { const Side *t = &S->s[c][k + 1]; o[2] = t->dens; o[3] = t->h / 25; } }
  }
  const Light *L = &e->light[j]; own[0] = L->phase == 1; own[1] = L->yellow ? 1 : L->elapsed + 1 >= MIN_GREEN; own[2] = L->yellow > 0; own[3] = L->yellow ? 0 : (float)L->elapsed / 60;
}
// for checks: the numbers of every light of environment e, 4 * dim + 4 each
void view_all(const Env *e, float *out) { static __thread Seen S; look(e, &S); for (int j = 0; j < e->nj; j++) { float *o = out + (size_t)j * (4 * V_DIM + 4); gather(e, &S, j, o, o + 4 * V_DIM); } }
