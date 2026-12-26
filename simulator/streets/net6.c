// SPDX-License-Identifier: EPL-2.0
// Copyright (c) 2026 Saurav Rekapalli
// The repo's approach network with the neighbors' cells, written for speed. Same calls as net5.c, and the same answers to rounding error.
// All four approaches go through the encoder at once, 64 outputs at a time, with the sums kept in registers. Inputs that are zero in all four are skipped.
#include <math.h>
#include <string.h>
#include <stdlib.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
static int F5 = 81;   // inputs per approach. 81, or 29 more for each speed channel
void net5_inputs(int n) { F5 = n; }
typedef float V __attribute__((vector_size(64)));
typedef float VU __attribute__((vector_size(64), aligned(4)));
static int EE, HH, REL, FAST, HALF; static float *E1, *b1, *E2, *b2, *H1, *b3, *H2;
static float *cp(const float *s, size_t n) { float *p = aligned_alloc(64, (n * 4 + 63) / 64 * 64); memcpy(p, s, n * 4); return p; }
void net5_set(int relu, int e, int h, const float *e1, const float *B1, const float *e2, const float *B2, const float *h1, const float *B3, const float *h2) {
  free(E1); free(b1); free(E2); free(b2); free(H1); free(b3); free(H2); HALF = 0; REL = relu; FAST = e % 64 == 0 && h % 128 == 0;
  EE = e; HH = h; E1 = cp(e1, (size_t)F5 * e); b1 = cp(B1, e); E2 = cp(e2, (size_t)e * e); b2 = cp(B2, e); H1 = cp(h1, (size_t)(2 * e + 3) * h); b3 = cp(B3, h); H2 = cp(h2, h);
}
// tanh as a ratio of polynomials (the one Eigen uses), within 5e-7 of the exact value
static inline float th(float x) {
  x = x > 7.9053111f ? 7.9053111f : x < -7.9053111f ? -7.9053111f : x; float y = x * x;
  float p = x * (4.89352455891786e-03f + y * (6.37261928875436e-04f + y * (1.48572235717979e-05f + y * (5.12229709037114e-08f + y * (-8.60467152213735e-11f + y * (2.00018790482477e-13f + y * -2.76076847742355e-16f))))));
  return p / (4.89352518554385e-03f + y * (2.26843463243900e-03f + y * (1.18534705686654e-04f + y * 1.19825839466702e-06f)));
}
static inline void act(float *restrict o, int n) { if (REL) for (int k = 0; k < n; k++) o[k] = o[k] > 0 ? o[k] : 0; else for (int k = 0; k < n; k++) o[k] = th(o[k]); }
// the places where any of the four rows is not zero
static inline int used(const float *restrict x, int sx, int n, int *restrict ix) {
  int k = 0, i = 0;
#ifdef __AVX512F__
  for (; i + 16 <= n; i += 16) {
    __m512 y = _mm512_or_ps(_mm512_or_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(x + sx + i)), _mm512_or_ps(_mm512_loadu_ps(x + 2 * sx + i), _mm512_loadu_ps(x + 3 * sx + i))); __mmask16 m = _mm512_test_epi32_mask(_mm512_castps_si512(y), _mm512_castps_si512(y));
    _mm512_mask_compressstoreu_epi32(ix + k, m, _mm512_add_epi32(_mm512_set1_epi32(i), _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0))); k += __builtin_popcount(m);
  }
#endif
  for (; i < n; i++) { ix[k] = i; k += (x[i] != 0) | (x[sx + i] != 0) | (x[2 * sx + i] != 0) | (x[3 * sx + i] != 0); }
  return k;
}
// out[4][m] = b + x[4][n] W[n][m], x with stride sx. ix, if given: the n places to use
static inline __attribute__((always_inline)) void four(const float *restrict x, int sx, int n, const int *restrict ix, const float *restrict W, const float *restrict b, int m, float *restrict out) {
  for (int c = 0; c < m; c += 64) {
    const V *B = (const V *)(b + c); V s[4][4]; for (int a = 0; a < 4; a++) for (int q = 0; q < 4; q++) s[a][q] = B[q];
    V a0 = s[0][0], a1 = s[0][1], a2 = s[0][2], a3 = s[0][3], c0 = s[1][0], c1 = s[1][1], c2 = s[1][2], c3 = s[1][3], d0 = s[2][0], d1 = s[2][1], d2 = s[2][2], d3 = s[2][3], e0 = s[3][0], e1 = s[3][1], e2 = s[3][2], e3 = s[3][3];
    for (int q = 0; q < n; q++) {
      int i = ix ? ix[q] : q; const V *w = (const V *)(W + (size_t)i * m + c); float x0 = x[i], x1 = x[sx + i], x2 = x[2 * sx + i], x3 = x[3 * sx + i];
      a0 += x0 * w[0]; a1 += x0 * w[1]; a2 += x0 * w[2]; a3 += x0 * w[3]; c0 += x1 * w[0]; c1 += x1 * w[1]; c2 += x1 * w[2]; c3 += x1 * w[3];
      d0 += x2 * w[0]; d1 += x2 * w[1]; d2 += x2 * w[2]; d3 += x2 * w[3]; e0 += x3 * w[0]; e1 += x3 * w[1]; e2 += x3 * w[2]; e3 += x3 * w[3];
    }
    V *o = (V *)(out + c); o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3; o = (V *)(out + m + c); o[0] = c0; o[1] = c1; o[2] = c2; o[3] = c3; o = (V *)(out + 2 * m + c); o[0] = d0; o[1] = d1; o[2] = d2; o[3] = d3; o = (V *)(out + 3 * m + c); o[0] = e0; o[1] = e1; o[2] = e2; o[3] = e3;
  }
}
static inline void one(const float *restrict x, int n, const float *restrict W, const float *restrict b, int m, float *restrict out) {
  for (int c = 0; c < m; c += 128) {
    const V *B = (const V *)(b + c); V s0 = B[0], s1 = B[1], s2 = B[2], s3 = B[3], s4 = B[4], s5 = B[5], s6 = B[6], s7 = B[7];
    for (int i = 0; i < n; i++) { const V *w = (const V *)(W + (size_t)i * m + c); float v = x[i]; s0 += v * w[0]; s1 += v * w[1]; s2 += v * w[2]; s3 += v * w[3]; s4 += v * w[4]; s5 += v * w[5]; s6 += v * w[6]; s7 += v * w[7]; }
    V *o = (V *)(out + c); o[0] = s0; o[1] = s1; o[2] = s2; o[3] = s3; o[4] = s4; o[5] = s5; o[6] = s6; o[7] = s7;
  }
}
static inline void add(float *restrict o, const float *restrict x, int n, const float *restrict W, int m) { for (int i = 0; i < n; i++) { float v = x[i]; if (v == 0) continue; const float *w = W + (size_t)i * m; for (int k = 0; k < m; k++) o[k] += v * w[k]; } }
// The same network with its weights in half precision: twice the speed, answers within about 0.01. For driving simulations during training only.
#ifdef __AVX512FP16__
typedef _Float16 Q __attribute__((vector_size(64)));   // 32 numbers
static _Float16 *hE1, *hb1, *hE2, *hb2, *hH1, *hb3;
static _Float16 *hp(const float *s, size_t n) { _Float16 *p = aligned_alloc(64, (n * 2 + 63) / 64 * 64); for (size_t i = 0; i < n; i++) p[i] = (_Float16)s[i]; return p; }
void net5_half(int on) {   // call after net5_set
  HALF = on && FAST && EE == 128; if (!HALF) return; free(hE1); free(hb1); free(hE2); free(hb2); free(hH1); free(hb3);
  hE1 = hp(E1, (size_t)F5 * EE); hb1 = hp(b1, EE); hE2 = hp(E2, (size_t)EE * EE); hb2 = hp(b2, EE); hH1 = hp(H1, (size_t)(2 * EE + 3) * HH); hb3 = hp(b3, HH);
}
// four approaches at once, 128 outputs each. x: numbers in full precision (first layer, at the places ix) or in half precision (second layer)
#define FOUR(N, ROW, X) \
  const Q *B = (const Q *)b; Q s[16]; for (int a = 0; a < 16; a++) s[a] = B[a & 3]; \
  Q a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3], c0 = s[4], c1 = s[5], c2 = s[6], c3 = s[7], d0 = s[8], d1 = s[9], d2 = s[10], d3 = s[11], e0 = s[12], e1 = s[13], e2 = s[14], e3 = s[15]; \
  for (int q = 0; q < N; q++) { \
    int i = ROW; const Q *w = (const Q *)(W + (size_t)i * 128); _Float16 x0 = X(0), x1 = X(1), x2 = X(2), x3 = X(3); \
    a0 += x0 * w[0]; a1 += x0 * w[1]; a2 += x0 * w[2]; a3 += x0 * w[3]; c0 += x1 * w[0]; c1 += x1 * w[1]; c2 += x1 * w[2]; c3 += x1 * w[3]; \
    d0 += x2 * w[0]; d1 += x2 * w[1]; d2 += x2 * w[2]; d3 += x2 * w[3]; e0 += x3 * w[0]; e1 += x3 * w[1]; e2 += x3 * w[2]; e3 += x3 * w[3]; \
  } \
  Q *o = (Q *)out; o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3; o[4] = c0; o[5] = c1; o[6] = c2; o[7] = c3; o[8] = d0; o[9] = d1; o[10] = d2; o[11] = d3; o[12] = e0; o[13] = e1; o[14] = e2; o[15] = e3;
#define FULLX(d) (_Float16)x[(d) * sx + i]
#define HALFX(d) x[(d) * 128 + i]
static void half1(const float *restrict x, int sx, int n, const int *restrict ix, const _Float16 *restrict W, const _Float16 *restrict b, _Float16 *restrict out) { FOUR(n, ix[q], FULLX) }
static void half2(const _Float16 *restrict x, const _Float16 *restrict W, const _Float16 *restrict b, _Float16 *restrict out) { FOUR(128, q, HALFX) }
static inline void hact(_Float16 *restrict o, int n) {   // th on 16 numbers at a time
  for (int k = 0; k < n; k += 16) {
    V x = (V)_mm512_cvtxph_ps(_mm256_load_ph(o + k)); x = (V)_mm512_min_ps(_mm512_max_ps((__m512)x, _mm512_set1_ps(-7.9053111f)), _mm512_set1_ps(7.9053111f)); V y = x * x;
    V p = x * (4.89352455891786e-03f + y * (6.37261928875436e-04f + y * (1.48572235717979e-05f + y * (5.12229709037114e-08f + y * (-8.60467152213735e-11f + y * (2.00018790482477e-13f + y * -2.76076847742355e-16f))))));
    V d = 4.89352518554385e-03f + y * (2.26843463243900e-03f + y * (1.18534705686654e-04f + y * 1.19825839466702e-06f)); _mm256_store_ph(o + k, _mm512_cvtxps_ph((__m512)(p / d)));
  }
}
static float half_logit(const float *a, const float *g) {
  _Alignas(64) _Float16 t[512], u[512], h[512], in[259]; int ix[512], n = used(a, F5, F5, ix), ew = g[0] > 0;
  half1(a, F5, n, ix, hE1, hb1, t); hact(t, 512); half2(t, hE2, hb2, u); hact(u, 512);
  _Float16 *ns = in + (ew ? 128 : 0), *we = in + (ew ? 0 : 128); for (int k = 0; k < 128; k++) { ns[k] = u[k] + u[256 + k]; we[k] = u[128 + k] + u[384 + k]; }
  in[256] = (_Float16)g[1]; in[257] = (_Float16)g[2]; in[258] = (_Float16)g[3];
  for (int c = 0; c < HH; c += 128) {   // even and odd inputs apart, to keep both multipliers busy
    const Q *B = (const Q *)(hb3 + c); Q s0 = B[0], s1 = B[1], s2 = B[2], s3 = B[3], r0 = {0}, r1 = {0}, r2 = {0}, r3 = {0};
    for (int i = 0; i < 258; i += 2) { const Q *w = (const Q *)(hH1 + (size_t)i * HH + c), *y = (const Q *)(hH1 + (size_t)(i + 1) * HH + c); _Float16 v = in[i], z = in[i + 1]; s0 += v * w[0]; s1 += v * w[1]; s2 += v * w[2]; s3 += v * w[3]; r0 += z * y[0]; r1 += z * y[1]; r2 += z * y[2]; r3 += z * y[3]; }
    const Q *w = (const Q *)(hH1 + (size_t)258 * HH + c); _Float16 v = in[258]; Q *o = (Q *)(h + c); o[0] = s0 + r0 + v * w[0]; o[1] = s1 + r1 + v * w[1]; o[2] = s2 + r2 + v * w[2]; o[3] = s3 + r3 + v * w[3];
  }
  hact(h, HH); V z = {0}; for (int k = 0; k < HH; k += 16) z += (V)_mm512_cvtxph_ps(_mm256_load_ph(h + k)) * *(const V *)(H2 + k); return _mm512_reduce_add_ps((__m512)z);
}
#else
void net5_half(int on) { (void)on; }   // this processor has no half precision: full precision, half the speed
static float half_logit(const float *a, const float *g) { return 0; }
#endif
float net5_logit(const float *a, const float *g) {
  if (HALF) return half_logit(a, g);
  _Alignas(64) float in[2 * 256 + 16] = {0}, t[4 * 256], u[4 * 256], h[512]; int ew = g[0] > 0;
  if (FAST) { int ix[512], n = used(a, F5, F5, ix); four(a, F5, n, ix, E1, b1, EE, t); act(t, 4 * EE); four(t, EE, EE, 0, E2, b2, EE, u); act(u, 4 * EE); }
  else for (int d = 0; d < 4; d++) { float *p = t + d * EE, *q = u + d * EE; memcpy(p, b1, EE * 4); add(p, a + d * F5, F5, E1, EE); act(p, EE); memcpy(q, b2, EE * 4); add(q, p, EE, E2, EE); act(q, EE); }
  float *ns = in + (ew ? EE : 0), *we = in + (ew ? 0 : EE);   // the street that is green goes first
  for (int k = 0; k < EE; k++) { ns[k] = u[k] + u[2 * EE + k]; we[k] = u[EE + k] + u[3 * EE + k]; }
  in[2 * EE] = g[1]; in[2 * EE + 1] = g[2]; in[2 * EE + 2] = g[3];
  if (FAST) one(in, 2 * EE + 3, H1, b3, HH, h); else { memcpy(h, b3, HH * 4); add(h, in, 2 * EE + 3, H1, HH); }
  act(h, HH); float z = 0; for (int k = 0; k < HH; k++) z += h[k] * H2[k];
  return z;
}
