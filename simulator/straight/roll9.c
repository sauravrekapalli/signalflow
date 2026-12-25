// SPDX-License-Identifier: EPL-2.0
// Copyright (c) 2026 Saurav Rekapalli
// Comparisons with fresh futures: every example draws its own coming arrivals, so examples from one trajectory do not share their luck.
#include "roll7f.c"
// arrivals from now on, drawn at the rates of the demand. rate[p] holds the rates of the first, second and last third of the hour
static void redraw3(Env *d, int sec, const float *rate, int end, Rng *g) {
  if (d->sigma > 0 || d->sdev > 0) d->key = rn(g);   // and its own driver luck, the same in both branches
  int a1 = end / 3, a2 = 2 * end / 3, stop = d->time + sec < end ? d->time + sec : end;
  for (int c = 0; c < d->nc; c++) {
    Road *b = &d->road[c]; int k = 0; while (k < b->nd && b->dep[k] < d->time) k++;   // already waiting outside
    for (int t = d->time; t < stop; t++) if (ru(g) < rate[(t < a1 ? 0 : t < a2 ? 1 : 2) * d->nc + c] && k < MAXDEP) b->dep[k++] = t;
    b->nd = k;
  }
}
static inline size_t inputs(const Env *e, int j, float *o) {
  if (NETMODE == 5) {
    observe_nbcells(e, j, 1, o); if (!G_SPD) return DIM5;
    Seen S; look(e, &S); float *p = o + DIM5;   // the speed channels of the four approaches, one channel after the other
    for (int m = 0; m < G_SPD; m++) for (int d = 0; d < 4; d++, p += NB_UP) memcpy(p, m ? S.worst[G_cor[j][d]][G_k[j][d]] : S.slow[G_cor[j][d]][G_k[j][d]], NB_UP * 4);
    return DIM5 + 4 * NB_UP * G_SPD;
  } if (NETMODE == 4) { observe_repo(e, j, 1, o); return 161; } observe(e, j, 0, o); return DIMN;
}
// for checks: the inputs of light j, and the network's answer for it (0 while its green cannot end)
void inputs_vec(const Env *E, int i, int j, float *o) { inputs(&E[i], j, o); }
void answers_vec(const Env *E, int i, float *z) { uint8_t w[MAXN * MAXN]; greedy(&E[i], 1, w, z); }
// Like roll_focus, with K fresh futures per example. gain gets the mean over the futures. gain2, if given, the mean over the odd ones only and
// gain the even ones, so that one half can choose and the other can judge.
int roll_fresh(Env *e, int secs, double p, double eps, int H, int K, const float *rate, int end, uint64_t *seed, int cap, float *obs, float *gain, float *gain2, double zlo, double zhi, double plo, float *prob, float *zout) {
  static __thread Env a, b; Rng g = {*seed}; uint8_t w[MAXN * MAXN]; double rew[MAXN * MAXN]; float z[MAXN * MAXN]; int n = 0; size_t dim = NETMODE == 5 ? DIM5 + 4 * NB_UP * G_SPD : NETMODE == 4 ? 161 : DIMN;
  for (int t = 0; t < secs && e->time < e->horizon; t++) {
    greedy(e, 1, w, z);
    for (int j = 0; j < e->nj; j++) {
      double pj = z[j] >= zlo && z[j] <= zhi ? p : p * plo;
      if (n >= cap || !free_(&e->light[j], 1) || ru(&g) >= pj) continue;
      uint8_t hold[MAXN * MAXN], leave[MAXN * MAXN]; memcpy(hold, w, e->nj); memcpy(leave, w, e->nj); hold[j] = e->light[j].phase; leave[j] = 1 - e->light[j].phase; double s[2] = {0, 0};
      for (int k = 0; k < K; k++) { env_copy(&a, e); redraw3(&a, H, rate, end, &g); env_copy(&b, &a); s[k & 1] += run(&a, 1, H, hold, 1.) - run(&b, 1, H, leave, 1.); }
      prob[n] = (float)pj; if (zout) zout[n] = z[j]; inputs(e, j, obs + (size_t)n * dim);
      if (gain2) { gain[n] = (float)(s[0] / ((K + 1) / 2)); gain2[n] = (float)(s[1] / (K / 2)); } else gain[n] = (float)((s[0] + s[1]) / K);
      n++;
    }
    for (int j = 0; j < e->nj; j++) if (eps > 0 && free_(&e->light[j], 1) && ru(&g) < eps) w[j] ^= 1;
    fs_step(e, w, 1, rew);
  }
  *seed = g.s; return n;
}
