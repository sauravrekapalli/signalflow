// SPDX-License-Identifier: EPL-2.0
// Copyright (c) 2026 Saurav Rekapalli
// Batched stepping and observations with a layout chosen at run time (see fs_layout).
#include "fastsim2.c"
#define NB_UP 29
#define NB_DN 15
#define NB_X 14
#define NB_FUT 24
#define FG 6
#define MAXDIM 1024
static int U_slow = 1, U_down = 1, U_cross = 0, U_flow = 0, U_fut = 0;
static int o_us, o_dc, o_ds, o_li, o_x, o_fl, o_fu, FA, FD, DIMN;
void fs_layout(int slow, int down, int cross, int flow, int fut) {
  U_slow = slow; U_down = down; U_cross = cross; U_flow = flow; U_fut = fut; int p = NB_UP;
  o_us = p; if (slow) p += NB_UP;
  o_dc = p; if (down) p += NB_DN;
  o_ds = p; if (down && slow) p += NB_DN;
  o_li = p; p += 14; o_x = p; if (cross) p += 2 * NB_X; o_fl = p; if (flow) p += 2; FA = p; o_fu = p; if (fut) p += NB_FUT; FD = p; DIMN = 4 * FD + FG;
}
int fs_dim(void) { return DIMN; }
int fs_fd(void) { return FD; }
int fs_fa(void) { return FA; }

// imperfect sensing, for tests: a share of cars never seen, a share of car-seconds missed, and position noise in metres
static double G_never = 0, G_blink = 0, G_noise = 0;
void fs_sensor(double never, double blink, double noise) { G_never = never; G_blink = blink; G_noise = noise; }
static inline double hsh(uint64_t a, uint64_t b, uint64_t c, uint64_t d) { uint64_t z = a * 0x9E3779B97F4A7C15ull + b * 0xBF58476D1CE4E5B9ull + c * 0x94D049BB133111EBull + d * 0xD6E8FEB86659FD93ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31; return (z >> 11) * (1.0 / 9007199254740992.0); }
static inline int seen(const Env *e, int c, const Veh *q) {
  if (G_never > 0 && hsh(c, q->depart, e->road[c].nd, 1) < G_never) return 0;
  if (G_blink > 0 && hsh(c, q->depart, e->time, 2) < G_blink) return 0;
  return 1;
}
static inline double shake(const Env *e, int c, const Veh *q) {
  if (G_noise <= 0) return 0;
  double u = hsh(c, q->depart, e->time, 3), v = hsh(c, q->depart, e->time, 4); return G_noise * sqrt(-2 * log(u + 1e-12)) * cos(6.283185307 * v);
}
static inline void put(float *cnt, float *slow, int nb, double x, double v) {
  double u = x / 13.89 - 0.5; if (u < 0) u = 0; if (u > nb - 1) u = nb - 1;
  int i = (int)u; double f = u - i;
  cnt[i] += (float)(1 - f); if (i + 1 < nb) cnt[i + 1] += (float)f;
  if (slow) { float s = (float)(1.0 - v / VMAX); slow[i] += (float)(1 - f) * s; if (i + 1 < nb) slow[i + 1] += (float)f * s; }
}
// light features as seen by traffic in direction d: exists, green, yellow, red, elapsed, may leave green, seconds since red began
static inline void lightf(const Env *e, int j, int axis, float *o) {
  if (j < 0) return;
  const Light *L = &e->light[j];
  o[0] = 1;
  if (L->yellow) { if (L->phase == axis) o[2] = 1; else o[3] = 1; o[4] = 0; o[5] = (float)L->yellow / 4; }
  else { if (L->phase == axis) o[1] = 1; else o[3] = 1; o[4] = (float)L->elapsed / 20; o[6] = L->elapsed + 1 >= MIN_GREEN; }
}

static void cross(const Env *e, int q, int d, float *o) {   // cars on the approach lanes that cross direction d at junction q, both sides added
  if (q < 0) return;
  for (int s = 1; s < 4; s += 2) {
    int a = (d + s) & 3; const Road *r = &e->road[G_cor[q][a]]; int ln = 2 * G_k[q][a];
    for (int i = 0; i < r->n; i++) { if (r->veh[i].lane > ln) continue; if (r->veh[i].lane < ln) break; put(o, 0, NB_X, G_L[ln] - r->veh[i].pos, 0); }
  }
}
static void observe_repo(const Env *e, int j, int interval, float *o);
static void observe_nbcells(const Env *e, int j, int interval, float *o);
#define NB_ST 14
#define DIM5 (45 + 4 * NB_UP + 16 * NB_ST)
static void corridor(const Env *e, int j, int d, float *o) {
  int c = G_cor[j][d], k = G_k[j][d], own = 2 * k; const Road *r = &e->road[c]; int up = k > 0 ? G_cj[c][k - 1] : -1, dn = k + 1 < G_N ? G_cj[c][k + 1] : -1;
  for (int i = 0; i < r->n; i++) {
    const Veh *q = &r->veh[i]; if (!seen(e, c, q)) continue;
    if (q->lane <= own) {
      if (q->lane < own - 2) break;
      double x = G_L[q->lane] - q->pos + shake(e, c, q); for (int l = q->lane + 1; l <= own; l++) x += G_L[l];
      put(o, U_slow ? o + o_us : 0, NB_UP, x, q->v);
    } else if (U_down && dn >= 0 && q->lane <= own + 2) {
      double x = G_L[q->lane] - q->pos; for (int l = q->lane + 1; l <= own + 2; l++) x += G_L[l];
      put(o + o_dc, U_slow ? o + o_ds : 0, NB_DN, x, q->v);
    }
  }
  lightf(e, up, G_axis[c], o + o_li); lightf(e, dn, G_axis[c], o + o_li + 7);
  if (U_cross) { cross(e, up, d, o + o_x); cross(e, dn, d, o + o_x + NB_X); }
  if (U_flow) { o[o_fl] = 5 * e->flow[c][k]; o[o_fl + 1] = 5 * e->flow[c][0]; }
  if (U_fut) for (int i = r->di; i < r->nd; i++) { int b = (r->dep[i] - e->time) / 5; if (b < 0) b = 0; if (b >= NB_FUT) break; o[o_fu + b] += 1; }
}

// canonical order: green axis first; inside an axis the direction arriving from a neighbour first
static void observe(const Env *e, int j, int raw, float *o) {
  memset(o, 0, sizeof(float) * DIMN);
  const Light *L = &e->light[j];
  int ord[4] = {0, 1, 2, 3};
  if (!raw) {
    int g = L->phase, a[2][2] = {{0, 2}, {1, 3}};
    for (int s = 0; s < 2; s++) {
      int *p = a[s ? 1 - g : g];
      int first = G_k[j][p[0]] > 0 ? 0 : 1;
      if (G_k[j][p[0]] > 0 && G_k[j][p[1]] > 0) first = 0;
      ord[2 * s] = p[first]; ord[2 * s + 1] = p[1 - first];
    }
  }
  for (int s = 0; s < 4; s++) corridor(e, j, ord[s], o + s * FD);
  float *G = o + 4 * FD;
  G[L->phase] = 1; G[2] = L->yellow > 0; G[3] = (float)L->elapsed / 20; G[4] = L->yellow ? (float)L->yellow / 4 : 0; G[5] = L->elapsed > 10 ? 1 : 0;
}

// the repo's neighbour observation with neighbour phase (45 features)
static void observe_old(const Env *e, int j, int interval, float *o) {
  float loc[MAXN * MAXN][13];
  int need[5] = {j, G_nb[j][0], G_nb[j][1], G_nb[j][2], G_nb[j][3]};
  for (int a = 0; a < 5; a++) {
    int q = need[a]; if (q < 0) continue;
    float *f = loc[q]; const Light *L = &e->light[q];
    f[0] = L->phase == 0; f[1] = L->phase == 1; f[3] = L->yellow > 0; f[2] = L->yellow ? 1 : (L->elapsed + interval >= MIN_GREEN);
    f[12] = L->yellow ? 0 : (float)L->elapsed / 60;
    for (int d = 0; d < 4; d++) {
      const Road *r = &e->road[G_cor[q][d]]; int ln = 2 * G_k[q][d], n = 0, h = 0;
      for (int i = 0; i < r->n; i++) if (r->veh[i].lane == ln && seen(e, G_cor[q][d], &r->veh[i])) { n++; h += r->veh[i].v < 0.1; }
      double cap = G_L[ln] / 7.5; f[4 + d] = (float)fmin(1., n / cap); f[8 + d] = (float)fmin(1., h / cap);
    }
  }
  memset(o, 0, sizeof(float) * 45); memcpy(o, loc[j], sizeof(float) * 13);
  for (int d = 0; d < 4; d++) { int q = G_nb[j][d]; if (q < 0) continue;
    memcpy(o + 13 + 4 * d, loc[q] + 8, sizeof(float) * 4);
    float *s = o + 29 + 4 * d; s[0] = loc[q][0]; s[1] = loc[q][1]; s[2] = loc[q][3]; s[3] = loc[q][12]; }
}

// fills idx (env*nj + junction) and obs for every light whose request matters now. all=1 lists every light.
int fs_vec_obs(const Env *E, int n, int interval, int mode, int all, int32_t *idx, float *obs) {
  int m = 0;
  for (int i = 0; i < n; i++) for (int j = 0; j < E[i].nj; j++) {
    const Light *L = &E[i].light[j];
    if (!all && (L->yellow || L->elapsed + interval < MIN_GREEN)) continue;
    idx[m] = i * E[i].nj + j;
    if (mode == 2) { observe_old(&E[i], j, interval, obs + (size_t)m * 45); } else if (mode == 5) { observe_nbcells(&E[i], j, interval, obs + (size_t)m * DIM5); } else if (mode == 4) { observe_repo(&E[i], j, interval, obs + (size_t)m * (45 + 4 * NB_UP)); } else observe(&E[i], j, mode, obs + (size_t)m * DIMN);
    m++;
  }
  return m;
}
void fs_vec_step(Env *E, int n, const uint8_t *want, int sec, double *rew, uint8_t *done) {
  for (int i = 0; i < n; i++) done[i] = (uint8_t)fs_step(&E[i], want + i * E[i].nj, sec, rew + i * E[i].nj);
}
void fs_vec_phase(const Env *E, int n, uint8_t *ph) { for (int i = 0; i < n; i++) for (int j = 0; j < E[i].nj; j++) ph[i * E[i].nj + j] = (uint8_t)E[i].light[j].phase; }
void fs_vec_time(const Env *E, int n, int32_t *t) { for (int i = 0; i < n; i++) t[i] = E[i].time; }
void fs_vec_reset(Env *E, int i, int horizon, const int32_t *nd, const int32_t *deps, int stride, float *trip, int cap) { fs_reset(&E[i], horizon, nd, deps, stride, trip, cap); }
double fs_vec_loss(const Env *E, int i, int *n) { return fs_loss(&E[i], n); }

// ---- rollout bookkeeping: one open record per light; a record closes at the light's next record or at the end of the episode
void rec_open(int m, const int32_t *idx, int r0, int32_t *last, int32_t *nxt, float *R, float *D, int32_t *len, double *acc, double *disc, int32_t *cnt) {
  for (int i = 0; i < m; i++) {
    int a = idx[i], l = last[a];
    if (l >= 0) { nxt[l] = r0 + i; R[l] = (float)acc[a]; D[l] = (float)disc[a]; len[l] = cnt[a]; }
    last[a] = r0 + i; nxt[r0 + i] = -2; acc[a] = 0; disc[a] = 1; cnt[a] = 0;
  }
}
void rec_reward(int n, const double *rew, double gamma, double *acc, double *disc, int32_t *cnt) {
  for (int a = 0; a < n; a++) { acc[a] += disc[a] * rew[a]; disc[a] *= gamma; cnt[a]++; }
}
// GAE over the linked records. nxt: >=0 next record, -1 episode over, -2 still open (used only as a bootstrap value, adv 0)
void rec_gae(int m, const int32_t *nxt, const float *R, const float *D, const int32_t *len, const float *V, double lam, float *adv, uint8_t *use) {
  for (int r = m - 1; r >= 0; r--) {
    if (nxt[r] == -2) { adv[r] = 0; use[r] = 0; continue; }
    use[r] = 1;
    double d = R[r] - V[r];
    if (nxt[r] >= 0) d += D[r] * V[nxt[r]] + D[r] * pow(lam, len[r]) * adv[nxt[r]];
    adv[r] = (float)d;
  }
}
void fs_vec_can(const Env *E, int interval, int m, const int32_t *idx, uint8_t *can) {
  for (int a = 0; a < m; a++) { int nj = E[0].nj; const Light *L = &E[idx[a] / nj].light[idx[a] % nj]; can[a] = !(L->yellow || L->elapsed + interval < MIN_GREEN); }
}

// mode 4: the repo's 45 numbers, then 29 cells for each approach in N, E, S, W order, as they would be built in GridEnv.
// A cell holds cars / (13.89 / 7.5), clipped to 1.
static void observe_repo(const Env *e, int j, int interval, float *o) {
  observe_old(e, j, interval, o); float *p = o + 45; memset(p, 0, sizeof(float) * 4 * NB_UP);
  for (int d = 0; d < 4; d++, p += NB_UP) {
    int own = 2 * G_k[j][d]; const Road *r = &e->road[G_cor[j][d]];
    for (int i = 0; i < r->n; i++) { const Veh *q = &r->veh[i]; if (q->lane > own) continue; if (q->lane < own - 2) break;
      if (!seen(e, G_cor[j][d], q)) continue; double x = G_L[q->lane] - q->pos + shake(e, G_cor[j][d], q); for (int l = q->lane + 1; l <= own; l++) x += G_L[l]; put(p, 0, NB_UP, x, 0); }
    for (int b = 0; b < NB_UP; b++) p[b] = fminf(1.f, p[b] * (float)(7.5 / 13.89));
  }
}
int fs_vec_obs_repo(const Env *E, int n, int interval, int all, int32_t *idx, float *obs) {
  int m = 0;
  for (int i = 0; i < n; i++) for (int j = 0; j < E[i].nj; j++) {
    const Light *L = &E[i].light[j]; if (!all && (L->yellow || L->elapsed + interval < MIN_GREEN)) continue;
    idx[m] = i * E[i].nj + j; observe_repo(&E[i], j, interval, obs + (size_t)m * (45 + 4 * NB_UP)); m++;
  }
  return m;
}

// mode 5: mode 4 (161 numbers), then for each neighbour in N, E, S, W order the first 14 cells of its four approaches in N, E, S, W order.
static void cells_repo(const Env *e, int j, float *p) {   // the 4 x 29 cells of junction j, as in observe_repo
  memset(p, 0, sizeof(float) * 4 * NB_UP);
  for (int d = 0; d < 4; d++, p += NB_UP) {
    int own = 2 * G_k[j][d]; const Road *r = &e->road[G_cor[j][d]];
    for (int i = 0; i < r->n; i++) { const Veh *q = &r->veh[i]; if (q->lane > own) continue; if (q->lane < own - 2) break;
      if (!seen(e, G_cor[j][d], q)) continue; double x = G_L[q->lane] - q->pos + shake(e, G_cor[j][d], q); for (int l = q->lane + 1; l <= own; l++) x += G_L[l]; put(p, 0, NB_UP, x, 0); }
    for (int b = 0; b < NB_UP; b++) p[b] = fminf(1.f, p[b] * (float)(7.5 / 13.89));
  }
}
static void observe_nbcells(const Env *e, int j, int interval, float *o) {
  observe_repo(e, j, interval, o); float *p = o + 45 + 4 * NB_UP; memset(p, 0, sizeof(float) * 16 * NB_ST);
  for (int d = 0; d < 4; d++) { int q = G_nb[j][d]; if (q < 0) continue; float c[4 * NB_UP]; cells_repo(e, q, c); for (int s = 0; s < 4; s++) memcpy(p + (4 * d + s) * NB_ST, c + s * NB_UP, sizeof(float) * NB_ST); }
}
