// SPDX-License-Identifier: EPL-2.0
// Copyright (c) 2026 Saurav Rekapalli
// The policy network: one encoder for every approach, then a score for each green from the roads it serves, the road facing a road that is served alone, and the crossing roads.
#include "tl.h"
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#ifdef __AVX512FP16__
typedef _Float16 R;   // half precision sums: twice as fast, and an error of about 0.001 in a score
#else
typedef float R;
#endif
typedef R V __attribute__((vector_size(64)));
#define VN ((int)(64 / sizeof(R)))
typedef struct { int E1, E, H; R *W1, *B1, *W2, *B2, *WG, *WS, *WX; float *WL, *B3, *W4, HOLD; } Weights; static Weights SET[2];   // 0 the policy, 1 the critic
static float *cp(float *old, const float *s, size_t n) { free(old); float *p = aligned_alloc(64, (n * 4 + 127) / 64 * 64); memcpy(p, s, n * 4); return p; }
static R *cr(R *old, const float *s, size_t n) { free(old); R *p = aligned_alloc(64, (n * sizeof(R) + 127) / 64 * 64); for (size_t i = 0; i < n; i++) p[i] = (R)s[i]; return p; }
void an_set(int which, int e1, int e, int h, const float *w1, const float *b1, const float *w2, const float *b2, const float *wg, const float *ws, const float *wx, const float *wl, const float *b3, const float *w4, double hold) {
  Weights *S = &SET[which]; S->E1 = e1; S->E = e; S->H = h; S->HOLD = (float)hold;
  S->W1 = cr(S->W1, w1, (size_t)FT * e1); S->B1 = cr(S->B1, b1, e1); S->W2 = cr(S->W2, w2, (size_t)e1 * e); S->B2 = cr(S->B2, b2, e); S->WG = cr(S->WG, wg, (size_t)e * h); S->WS = cr(S->WS, ws, (size_t)e * h); S->WX = cr(S->WX, wx, (size_t)e * h); S->WL = cp(S->WL, wl, (size_t)FL * h); S->B3 = cp(S->B3, b3, h); S->W4 = cp(S->W4, w4, h);
}
static inline float th(float x) {
  x = x > 7.9053111f ? 7.9053111f : x < -7.9053111f ? -7.9053111f : x; float y = x * x;
  float p = x * (4.89352455891786e-03f + y * (6.37261928875436e-04f + y * (1.48572235717979e-05f + y * (5.12229709037114e-08f + y * (-8.60467152213735e-11f + y * (2.00018790482477e-13f + y * -2.76076847742355e-16f))))));
  return p / (4.89352518554385e-03f + y * (2.26843463243900e-03f + y * (1.18534705686654e-04f + y * 1.19825839466702e-06f)));
}
static inline void act(float *restrict o, int n) { for (int k = 0; k < n; k++) o[k] = th(o[k]); }
// out[4][m] = b + x[4][n] W[n][m] for the four approaches at once, with the sums kept in registers. m is a multiple of 64
#define ROW(K) { const V *w = (const V *)(W + (size_t)at[q] * m + c); const R *v = y[q]; const V x0 = v[0] - (V){0}, x1 = v[1] - (V){0}, x2 = v[2] - (V){0}, x3 = v[3] - (V){0}; K(ADD) }
#define TWO(F) F(0) F(1)
#define FOUR(F) F(0) F(1) F(2) F(3)
#define DEF(r) V a##r = b ? ((const V *)(b + c))[r] : (V){0}, b##r = a##r, c##r = a##r, d##r = a##r;
#define ADD(r) a##r += x0 * w[r]; b##r += x1 * w[r]; c##r += x2 * w[r]; d##r += x3 * w[r];
#define PUT(r) put(out + c + r * VN, a##r); put(out + so + c + r * VN, b##r); put(out + 2 * so + c + r * VN, c##r); put(out + 3 * so + c + r * VN, d##r);
#ifdef __AVX512FP16__
static inline void put(float *o, V v) { _mm512_storeu_ps(o, _mm512_cvtxph_ps(_mm512_castph512_ph256((__m512h)v))); _mm512_storeu_ps(o + 16, _mm512_cvtxph_ps(_mm256_castpd_ph(_mm512_extractf64x4_pd((__m512d)v, 1)))); }
#else
static inline void put(float *o, V v) { memcpy(o, &v, sizeof v); }
#endif
static inline void four(const float *restrict x, int sx, int n, const R *restrict W, const R *restrict b, int m, float *restrict out, int so) {
  int16_t at[FT + 16]; _Alignas(64) R y[FT + 16][4]; int na = 0;
#ifdef __AVX512FP16__
  for (int i = 0; i < n; i += 16) {   // most inputs are empty cells
    unsigned k = 0, lim = n - i < 16 ? (1u << (n - i)) - 1 : 0xffff; for (int a = 0; a < 4; a++) k |= _mm512_mask_cmp_ps_mask((__mmask16)lim, _mm512_maskz_loadu_ps((__mmask16)lim, x + a * sx + i), _mm512_setzero_ps(), _CMP_NEQ_UQ);
    for (; k; k &= k - 1) { int u = i + __builtin_ctz(k); at[na] = (int16_t)u; for (int a = 0; a < 4; a++) y[na][a] = (R)x[a * sx + u]; na++; }
  }
#else
  for (int i = 0; i < n; i++) if (x[i] != 0 || x[sx + i] != 0 || x[2 * sx + i] != 0 || x[3 * sx + i] != 0) { at[na] = (int16_t)i; for (int a = 0; a < 4; a++) y[na][a] = x[a * sx + i]; na++; }
#endif
  int c = 0;
  for (; c + 4 * VN <= m; c += 4 * VN) { FOUR(DEF) for (int q = 0; q < na; q++) ROW(FOUR) FOUR(PUT) }
  for (; c + 2 * VN <= m; c += 2 * VN) { TWO(DEF) for (int q = 0; q < na; q++) ROW(TWO) TWO(PUT) }
}
static const uint8_t GS[NP] = {5, 10, 1, 2, 4, 8};
// layer sizes are multiples of 64
static void run(const Weights *S, const float *obs, int phase, int only, float *z) {
  const int E1 = S->E1, E = S->E, H = S->H; const float *WL = S->WL, *B3 = S->B3, *W4 = S->W4;
  _Alignas(64) float in[4][FT], t[4 * 256], h[4 * 128], g[4][256], s[4][256], x[4][256];
  for (int a = 0; a < 4; a++) { const float *o = obs + ((a + 2) & 3) * FA; memcpy(in[a], obs + a * FA, FA * 4); memcpy(in[a] + FA, o, NC * 4); memcpy(in[a] + FA + NC, o + 2 * NC, NC * 4); }
  four(in[0], FT, FT, S->W1, S->B1, E1, t, E1); act(t, 4 * E1); four(t, E1, E1, S->W2, S->B2, E, h, E); act(h, 4 * E);
  four(h, E, E, S->WG, 0, H, g[0], 256); four(h, E, E, S->WS, 0, H, s[0], 256); four(h, E, E, S->WX, 0, H, x[0], 256);
  for (int p = only < 0 ? 0 : only; p < (only < 0 ? NP : only + 1); p++) {
    int ax = p < 2 ? p : (p - 2) & 1; const float *v[4]; for (int a = 0; a < 4; a++) v[a] = (GS[p] >> a) & 1 ? g[a] : (a & 1) == ax ? s[a] : x[a];
    float c = p == phase, d = p < 2, e = (GS[phase] & ~GS[p]) != 0; const float *restrict v0 = v[0], *restrict v1 = v[1], *restrict v2 = v[2], *restrict v3 = v[3], *restrict l0 = WL, *restrict l1 = WL + H, *restrict l2 = WL + 2 * H; float y = p == phase ? S->HOLD : 0;
    for (int k = 0; k < H; k++) y += th(B3[k] + v0[k] + v1[k] + v2[k] + v3[k] + c * l0[k] + d * l1[k] + e * l2[k]) * W4[k];
    z[p] = y;
  }
}
void an_logits(const float *obs, int phase, float *z) { run(&SET[0], obs, phase, -1, z); }
float an_value(const float *obs, int phase) { float z[NP]; run(&SET[1], obs, phase, phase, z); return z[phase]; }
