// SPDX-License-Identifier: EPL-2.0
// Copyright (c) 2026 Saurav Rekapalli
// The network in the loop, comparisons of single decisions, and fixed plans, on any layout. From ../straight/roll7f.c and roll9.c.
#include "view.c"
float net5_logit(const float *a, const float *g); void net5_inputs(int n);
int roll_view(int mask) { int n = view_set(mask); net5_inputs(n); return n; }

typedef struct { uint64_t s; } Rng;
static inline uint64_t rn(Rng *r) { uint64_t z = (r->s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static inline double ru(Rng *r) { return (rn(r) >> 11) * (1.0 / 9007199254740992.0); }

static void env_copy(Env *d, const Env *s) {
  d->g = s->g; d->nj = s->nj; d->nc = s->nc; d->time = s->time; d->sigma = s->sigma; d->sdev = s->sdev; d->key = s->key; d->horizon = s->horizon; d->done_loss = 0; d->late = 0; d->done_n = 0; d->trip = 0; d->trip_cap = 0;
  memcpy(d->light, s->light, sizeof(Light) * s->nj); memcpy(d->flow, s->flow, sizeof(s->flow[0]) * s->nc);
  for (int c = 0; c < s->nc; c++) {
    const Road *a = &s->road[c]; Road *b = &d->road[c]; b->n = a->n; memcpy(b->veh, a->veh, sizeof(Veh) * a->n);
    d->base[c] = s->base[c] + a->di; int k = a->nd - a->di, m = a->due - a->di + 200; if (k > m) k = m; b->di = 0; b->due = a->due - a->di; b->nd = k; memcpy(b->dep, a->dep + a->di, sizeof(int) * k);
  }
}
// arrivals from now on, drawn at the rates of the demand. rate[p] holds the rates of the first, second and last third of the hour
static void redraw(Env *d, int sec, const float *rate, int end, Rng *g) {
  if (d->sigma > 0 || d->sdev > 0) d->key = rn(g);   // and its own driver luck, the same in both branches
  int a1 = end / 3, a2 = 2 * end / 3, stop = d->time + sec < end ? d->time + sec : end;
  for (int c = 0; c < d->nc; c++) {
    Road *b = &d->road[c]; int k = b->due;   // already waiting outside
    for (int t = d->time; t < stop; t++) if (ru(g) < rate[(t < a1 ? 0 : t < a2 ? 1 : 2) * d->nc + c] && k < MAXDEP) b->dep[k++] = t;
    b->nd = k;
  }
}
static inline int open_(const Light *L) { return !(L->yellow || L->elapsed + 1 < MIN_GREEN); }   // its green can end now
static void greedy(const Env *e, uint8_t *want, float *z) {
  static __thread Seen S; int have = 0;
  for (int j = 0; j < e->nj; j++) {
    int p = e->light[j].phase; want[j] = p; if (z) z[j] = 0; if (!open_(&e->light[j])) continue;
    float a[4 * VMAXF], g[4]; if (!have) { look(e, &S); have = 1; } gather(e, &S, j, a, g); float q = net5_logit(a, g);
    if (z) z[j] = q; if (q > 0) want[j] = 1 - p;
  }
}
void answers(const Env *e, uint8_t *want, float *z) { greedy(e, want, z); }
// Fixed plans in which every light has its own split and offset. Up to 8 plans follow each other by the clock: plan i holds from second start[i] and has
// the common cycle cyc[i], and for light j the north-south green ns[i * lights + j] and the offset off[i * lights + j]. A positive offset means the light is ahead.
// Lights keep the yellow and the minimum green when plans change.
static int position(int t, int off, int cyc) { int p = (t + off) % cyc; return p < 0 ? p + cyc : p; }
void plan_start(Env *e, int cyc, const int *ns, const int *off) {
  for (int j = 0; j < e->nj; j++) {
    int p = position(0, off[j], cyc), g = ns[j], h = cyc - 8 - g; Light *L = &e->light[j];
    if (p < g) *L = (Light){0, p, 0}; else if (p < g + 4) *L = (Light){0, g - 1, g + 4 - p}; else if (p < g + 4 + h) *L = (Light){1, p - g - 4, 0}; else *L = (Light){1, h - 1, cyc - p};
  }
}
static void plan_want(const Env *e, int cyc, const int *ns, const int *off, uint8_t *w) { for (int j = 0; j < e->nj; j++) { int p = position(e->time + 1, off[j], cyc); w[j] = p >= ns[j] && p < cyc - 4; } }
// A plan can also join lights that something else has driven. It then runs `shift` seconds ahead of the clock. off: seconds between a light and the plan. early: the
// light should stay as it is until the plan comes round to it: it is ahead of the plan, or so far behind that it could not catch up after one more change. Without that
// second case, a light that has lost the beat of a fast plan would stay behind for good. since and been: seconds since the plan and the light began their latest change.
#define TURN (YELLOW + MIN_GREEN)   // the shortest time from one change to the next
#define BEHIND 3                    // seconds behind the plan that do not matter
typedef struct { int want, off, early; } Due;
static Due plan_due(const Env *e, const int *plan, int shift, int j) {
  const Light *L = &e->light[j]; int c = plan[0], g = plan[1 + j], p = position(e->time + shift + 1, plan[1 + e->nj + j], c), want = p >= g && p < c - 4, since = want ? p - g : (p + 4) % c, next = (want ? c - 4 - g : g + 4) - since;
  int goes = L->yellow > 0 ? 1 - L->phase : L->phase, been = L->yellow > 0 ? YELLOW + 1 - L->yellow : YELLOW + 1 + L->elapsed, wait = L->yellow > 0 ? L->yellow + MIN_GREEN - 1 : L->elapsed + 1 < MIN_GREEN ? MIN_GREEN - 1 - L->elapsed : 0;
  if (goes == want) return (Due){want, abs(since - been), been > since};
  int then = c - since - next, left = wait + TURN - next - (then - TURN);   // then: length of the plan's next phase. left: seconds the light would still be behind after it
  return (Due){want, since + wait < next + been ? since + wait : next + been, next + been < since + wait || left > BEHIND};
}
// The shift that suits the lights best right now: the fewest seconds late or early in total.
int plan_join(const Env *e, const int *plan) {
  int c = plan[0], best = 0, least = 1 << 30;
  for (int s = 0; s < c; s++) {
    int sum = 0; for (int j = 0; j < e->nj && sum < least; j++) { int x = plan_due(e, plan, s, j).off; sum += x < c / 2 ? x : c / 2; }
    if (sum < least) { least = sum; best = s; }
  }
  return best;
}
// What the lights ask for in this second. plan: cycle, north-south greens, offsets of a fixed plan, or NULL for the network. A light that is early waits for the plan.
static void asks(const Env *e, const int *plan, int shift, uint8_t *w) {
  if (!plan) { greedy(e, w, 0); return; }
  for (int j = 0; j < e->nj; j++) { Due d = plan_due(e, plan, shift, j); const Light *L = &e->light[j]; w[j] = d.want != L->phase && d.early ? L->phase : d.want; }
}
static double run(Env *d, int steps, const uint8_t *first, const int *plan, int shift) {   // car-seconds lost in the next `steps` seconds
  uint8_t w[MAXJ]; double rew[MAXJ], tot = 0; memcpy(w, first, d->nj);
  for (int s = 0; s < steps; s++) { if (s) asks(d, plan, shift, w); int done = fs_step(d, w, 1, rew); for (int j = 0; j < d->nj; j++) tot -= rew[j]; if (done) break; }
  return tot;
}
// drive with the network to second `until`
void roll_drive(Env *e, int until) { uint8_t w[MAXJ]; while (e->time < until && e->time < e->horizon) { greedy(e, w, 0); fs_step(e, w, 1, 0); } }
// Comparisons with fresh futures. Drives e for `secs` seconds with the greedy network (each choice flipped with probability eps). At a share p of the
// open decisions it simulates both choices for H seconds, the network driving every light afterwards, with the same newly drawn arrivals in both, and
// stores the inputs and gain = time loss if the light holds minus time loss if it leaves (all lights, car-seconds, mean of K futures).
// gain2, if given: gain gets the mean over the even futures and gain2 over the odd ones. Close calls (answer between zlo and zhi) are always
// candidates, clear ones only at a share plo. prob gets the total share. lost gets the car-seconds lost on the drive itself.
// plan, if given: a fixed plan drives every light after the decision instead of the network, so the comparison shows how to improve on the plan. With
// lead = 1 the plan also makes the drive itself. Otherwise the network does, and the plan takes over at the second of its cycle that suits the lights best.
int roll_fresh(Env *e, int secs, double p, double eps, int H, int K, const float *rate, int end, uint64_t *seed, int cap, float *obs, float *gain, float *gain2, double zlo, double zhi, double plo, float *prob, float *zout, double *lost, const int *plan, int lead) {
  static __thread Env a, b; static __thread Seen S; Rng g = {*seed}; uint8_t net[MAXJ], led[MAXJ], *w = plan && lead ? led : net; const uint8_t *base = plan ? led : net; double rew[MAXJ]; float z[MAXJ]; int n = 0; size_t dim = 4 * V_DIM + 4; *lost = 0;
  for (int t = 0; t < secs && e->time < e->horizon; t++) {
    greedy(e, net, z); int have = 0, shift = plan && !lead ? plan_join(e, plan) : 0; if (plan) asks(e, plan, shift, led);
    for (int j = 0; j < e->nj; j++) {
      double pj = z[j] >= zlo && z[j] <= zhi ? p : p * plo;
      if (n >= cap || !open_(&e->light[j]) || ru(&g) >= pj) continue;
      uint8_t hold[MAXJ], leave[MAXJ]; memcpy(hold, base, e->nj); memcpy(leave, base, e->nj); hold[j] = e->light[j].phase; leave[j] = 1 - e->light[j].phase; double s[2] = {0, 0};
      for (int k = 0; k < K; k++) { env_copy(&a, e); redraw(&a, H, rate, end, &g); env_copy(&b, &a); s[k & 1] += run(&a, H, hold, plan, shift) - run(&b, H, leave, plan, shift); }
      if (!have) { look(e, &S); have = 1; } float *o = obs + (size_t)n * dim; gather(e, &S, j, o, o + 4 * V_DIM); prob[n] = (float)pj; if (zout) zout[n] = z[j];
      if (gain2) { gain[n] = (float)(s[0] / ((K + 1) / 2)); gain2[n] = (float)(s[1] / (K / 2)); } else gain[n] = (float)((s[0] + s[1]) / K);
      n++;
    }
    for (int j = 0; j < e->nj; j++) if (eps > 0 && open_(&e->light[j]) && ru(&g) < eps) w[j] ^= 1;
    fs_step(e, w, 1, rew); for (int j = 0; j < e->nj; j++) *lost -= rew[j];
  }
  *seed = g.s; return n;
}

void plan_drive(Env *e, int plans, const int *start, const int *cyc, const int *ns, const int *off) {
  int J = e->nj; if (!e->time) plan_start(e, cyc[0], ns, off);
  while (e->time < e->horizon) { int i = plans - 1; while (i && e->time < start[i]) i--; uint8_t w[MAXJ]; plan_want(e, cyc[i], ns + i * J, off + i * J, w); second(e, w, 0); }
}
static int up(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
// over all scheduled cars, finished or not: mean delay (time loss and waiting outside), its p95, mean time loss of the cars that finished, its p95, unfinished cars, all cars, mean of the squared delay
void fs_score(const Env *e, double *o) {
  int cap = e->done_n + e->nc * (MAXV + MAXDEP), n; float *x = malloc(sizeof(float) * 4 * cap), *d = malloc(sizeof(float) * cap), *l = malloc(sizeof(float) * cap); n = fs_cars(e, x, cap); int m = 0; double sd = 0, sl = 0, sq = 0;
  for (int i = 0; i < n; i++) { d[i] = x[4 * i] + x[4 * i + 1]; sd += d[i]; sq += (double)d[i] * d[i]; if (x[4 * i + 3] > 0) { l[m++] = x[4 * i]; sl += x[4 * i]; } }
  qsort(d, n, 4, up); qsort(l, m, 4, up); o[0] = n ? sd / n : 0; o[1] = n ? d[(int)ceil(.95 * n) - 1] : 0; o[2] = m ? sl / m : 0; o[3] = m ? l[(int)ceil(.95 * m) - 1] : 0; o[4] = n - m; o[5] = n; o[6] = n ? sq / n : 0; free(x); free(d); free(l);
}
// one hour of a plan from an empty network: reset, drive, score
void plan_hour(const Geo *g, int horizon, const int32_t *nd, const int32_t *deps, int stride, double sigma, double sdev, int plans, const int *start, const int *cyc, const int *ns, const int *off, double *o) {
  Env *e = malloc(sizeof(Env)); int cap = 0; for (int c = 0; c < g->nc; c++) cap += nd[c]; float *trip = malloc(sizeof(float) * 3 * (cap + 1)); fs_reset(e, g, horizon, nd, deps, stride, trip, cap); e->sigma = sigma; e->sdev = sdev;
  plan_drive(e, plans, start, cyc, ns, off); fs_score(e, o); free(trip); free(e);
}
