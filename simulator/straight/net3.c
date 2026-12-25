// SPDX-License-Identifier: EPL-2.0
// Copyright (c) 2026 Saurav Rekapalli
// Approach network (Sym in ppo2.py): shared encoder, sums per axis, head. ReLU. Compiled separately so fast math never touches the simulator.
#include <math.h>
#include <string.h>
#include <stdlib.h>
static int FDn, FAn, EE, HH, GG; static float *E1, *b1, *E2, *b2, *H1, *b3, *H2; static float b4;
void net3_free(void) { free(E1); free(b1); free(E2); free(b2); free(H1); free(b3); free(H2); E1 = b1 = E2 = b2 = H1 = b3 = H2 = 0; }
static float *cp(const float *s, size_t n) { float *p = aligned_alloc(64, (n * 4 + 63) / 64 * 64); memcpy(p, s, n * 4); return p; }
// all weights as in x out
void net3_set(int fd, int fa, int e, int h, int g, const float *e1, const float *B1, const float *e2, const float *B2, const float *h1, const float *B3, const float *h2, float B4) {
  FDn = fd; FAn = fa; EE = e; HH = h; GG = g; E1 = cp(e1, (size_t)fa * e); b1 = cp(B1, e); E2 = cp(e2, (size_t)e * e); b2 = cp(B2, e); H1 = cp(h1, (size_t)(2 * e + g) * h); b3 = cp(B3, h); H2 = cp(h2, h); b4 = B4;
}
static inline void add(float *restrict o, const float *restrict x, int n, const float *restrict W, int m) { for (int i = 0; i < n; i++) { float v = x[i]; if (v == 0) continue; const float *w = W + (size_t)i * m; for (int k = 0; k < m; k++) o[k] += v * w[k]; } }
float net_logit(const float *x) {
  float in[600] __attribute__((aligned(64))) = {0}, t[256] __attribute__((aligned(64))), u[256] __attribute__((aligned(64))), h[512] __attribute__((aligned(64)));
  for (int s = 0; s < 4; s++) {
    memcpy(t, b1, EE * 4); add(t, x + s * FDn, FAn, E1, EE); for (int k = 0; k < EE; k++) t[k] = t[k] > 0 ? t[k] : 0;
    memcpy(u, b2, EE * 4); add(u, t, EE, E2, EE); float *d = in + (s / 2) * EE; for (int k = 0; k < EE; k++) d[k] += u[k] > 0 ? u[k] : 0;
  }
  memcpy(in + 2 * EE, x + 4 * FDn, GG * 4);
  memcpy(h, b3, HH * 4); add(h, in, 2 * EE + GG, H1, HH); float z = b4; for (int k = 0; k < HH; k++) z += (h[k] > 0 ? h[k] : 0) * H2[k];
  return z;
}
