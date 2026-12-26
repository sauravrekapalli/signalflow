// SPDX-License-Identifier: EPL-2.0
// Copyright (c) 2026 Saurav Rekapalli
// The repo's ApproachActorCritic, actor only: 161 inputs (mode 4), tanh, answer = how much it wants to leave the current green.
#include <math.h>
#include <string.h>
#include <stdlib.h>
#define IN 39
static int EE, HH; static float *E1, *b1, *E2, *b2, *H1, *b3, *H2;
static float *cp(const float *s, size_t n) { float *p = aligned_alloc(64, (n * 4 + 63) / 64 * 64); memcpy(p, s, n * 4); return p; }
void net4_set(int e, int h, const float *e1, const float *B1, const float *e2, const float *B2, const float *h1, const float *B3, const float *h2) {
  free(E1); free(b1); free(E2); free(b2); free(H1); free(b3); free(H2);
  EE = e; HH = h; E1 = cp(e1, (size_t)IN * e); b1 = cp(B1, e); E2 = cp(e2, (size_t)e * e); b2 = cp(B2, e); H1 = cp(h1, (size_t)(2 * e + 3) * h); b3 = cp(B3, h); H2 = cp(h2, h);
}
static inline void add(float *restrict o, const float *restrict x, int n, const float *restrict W, int m) { for (int i = 0; i < n; i++) { float v = x[i]; if (v == 0) continue; const float *w = W + (size_t)i * m; for (int k = 0; k < m; k++) o[k] += v * w[k]; } }
static inline void th(float *restrict o, int n) { for (int k = 0; k < n; k++) o[k] = tanhf(o[k]); }
float net4_logit(const float *o) {
  float in[2 * 256 + 3] __attribute__((aligned(64))) = {0}, x[IN], t[256] __attribute__((aligned(64))), u[256] __attribute__((aligned(64))), h[256] __attribute__((aligned(64))), ah[4][4];
  int ew = o[1] > 0;
  for (int d = 0; d < 4; d++) { const float *s = o + 29 + 4 * d; ah[d][0] = s[d & 1]; ah[d][1] = s[1 - (d & 1)]; ah[d][2] = s[2]; ah[d][3] = s[3]; }
  for (int d = 0; d < 4; d++) {
    memcpy(x, o + 45 + 29 * d, 29 * 4); x[29] = o[4 + d]; x[30] = o[8 + d]; memcpy(x + 31, ah[d], 16); memcpy(x + 35, ah[(d + 2) & 3], 16);
    memcpy(t, b1, EE * 4); add(t, x, IN, E1, EE); th(t, EE); memcpy(u, b2, EE * 4); add(u, t, EE, E2, EE); th(u, EE);
    float *q = in + ((d & 1) == ew ? 0 : EE); for (int k = 0; k < EE; k++) q[k] += u[k];
  }
  in[2 * EE] = o[2]; in[2 * EE + 1] = o[3]; in[2 * EE + 2] = o[12];
  memcpy(h, b3, HH * 4); add(h, in, 2 * EE + 3, H1, HH); th(h, HH); float z = 0; for (int k = 0; k < HH; k++) z += h[k] * H2[k];
  return z;
}
