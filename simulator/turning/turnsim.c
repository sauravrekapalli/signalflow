// SPDX-License-Identifier: EPL-2.0
// Copyright (C) 2001-2026 German Aerospace Center (DLR) and others.
// Translated from and changed after Eclipse SUMO 1.29.0 (https://eclipse.dev/sumo), December 2026, by Saurav Rekapalli.
// See ../README.md for what was changed and ../LICENSE for the terms.
#include "turnsim.h"
double SLOW = 0;
Net NETS[MN];
typedef struct { double pass, wait, dist, as, ab, leave, space; int at; int16_t link; uint8_t req, stopped; } Item;
static __thread Item IT[MV][MIT]; static __thread int16_t NI[MV];

static inline double dmin(double a, double b) { return b < a ? b : a; }
static inline double dmax(double a, double b) { return a < b ? b : a; }
// ---- car following (MSCFModel, MSCFModel_Krauss)
static inline double brakegapd(double v, double tau, double d) { int s = (int)(v / d); return (s * v - d * s * (s + 1) / 2) + v * tau; }
static inline double brakegap(double v, double tau) { return brakegapd(v, tau, DEC); }
static inline double emergency(double gap, double v, double pv, double pd) {
  if (gap <= 0.) return EDEC;
  double pb = 0.5 * pv * pv / pd, b1 = 0.5 * v * v / (gap + pb);
  return b1 <= pd ? b1 : 0.5 * (v * v - pv * pv) / gap;
}
static inline double safestop(double gap) {
  double g = gap - EPS; if (g < 0.) return 0.;
  double b = DEC, t = 1.0, s = 1.0;
  double n = floor(.5 - ((t + (sqrt(((s * s) + (4.0 * ((s * (2.0 * g / b - t)) + (t * t))))) * -0.5)) / s));
  double h = 0.5 * n * (n - 1) * b * s + n * b * t, r = (g - h) / (n * s + t);
  return n * b + r;
}
static inline double nextmax(double v) { return dmin(v + ACC, VMAX); }
static inline double stopspeed(double v, double gap) {
  if (gap > 29.) return nextmax(v);   // safestop is above VMAX from 28.6 m on
  double x = safestop(gap), od = v - x;
  if (od > DEC + EPS) { double sd = dmin(dmax(1.2 * emergency(gap, v, 0., 1.), DEC), od); x = dmax(v - sd, 0.); }
  return dmin(x, nextmax(v));
}
static inline double safefollow(double gap, double v, double pv, int ins) {
  double x = gap >= 0 ? safestop(gap + brakegap(pv, 0)) : dmax(v - EDEC, 0.);
  if (!ins) { double od = v - x; if (od > DEC + EPS) { double sd = dmin(dmax(1.2 * emergency(gap, v, pv, DEC), DEC), od); x = dmax(v - sd, 0.); } }
  return x;
}
static inline double follow(double v, double gap, double pv) { return gap > 29. ? nextmax(v) : dmin(safefollow(gap, v, pv, 0), nextmax(v)); }
static inline double freespeed(double dist, double target) {
  double v = target; if (dist < v) return target;
  double b = DEC, y = dmax(0.0, ((sqrt((b + 2.0 * v) * (b + 2.0 * v) + 8.0 * b * dist) - b) * 0.5 - v) / b), f = floor(y);
  double gap = (f * f + f) * 0.5 * b + f * v + (y > f ? v : 0.0), gain = (f + 0.) * DEC;
  return dmax(0.0, dist - gap) / (f + 1) + gain + target;
}
static inline double estspeed(double dist, double v, double a) { double q = 2 * dist * a + v * v; return q > 193. ? VMAX : dmin(VMAX, sqrt(dmax(0., q))); }
static inline int ms(double x) { return (int)(long long)(x * 1000. + (x >= 0 ? 0.5 : -0.5)); }
static inline int minarrive(double dist, double v, double va) {
  if (dist <= 0.) return 0;
  va = dmax(0.0, va);
  double a = va >= v ? ACC : -DEC, at = (va - v) / a, aw = at * (va + v) * 0.5;
  if (dist >= aw) return ms(at + (dist - aw) / dmax(dmax(v, va), HALT));
  return ms(-(v - sqrt(v * v + 2 * a * dist)) / a);
}
static inline double arrivebrake(double dist, double v) {
  if (dist < v) return 299792458 + 1;
  if (2 * (dist - v * 1.0) * -DEC + v * v >= 0) return estspeed(dist - v * 1.0, v, -DEC);
  return DEC;
}
static inline double vlane(const Net *N, const Veh *q, int l) { return dmin(VMAX, N->vm[l] * q->sf); }
// ---- lights
static inline char state(const Env *e, const Link *K) { return K->tl >= 0 ? e->sig[K->tl][K->idx] : K->state; }
static inline int red(char s) { return s == 'r'; }
static inline int yellow(char s) { return s == 'y'; }
static inline int prio(char s) { return s >= 'A' && s <= 'Z'; }
static inline int contmajor(const Env *e, const Net *N, const Link *K) {   // MSLink::lastWasContMajor
  if (!(K->bits & (INNER | EXIT_AFTER))) return 0;
  char s = state(e, &N->link[K->entry]); return prio(s) || yellow(s);
}
// ---- where a car's back is on a lane it still touches
static inline double backon(const Net *N, const Veh *p, int l) {
  if (p->lane == l) return p->pos - LEN;
  if (p->nfur && p->fur[p->nfur - 1] == l) return p->back;
  double left = LEN - p->pos; for (int i = 0; i < p->nfur; i++) { left -= N->len[p->fur[i]]; if (p->fur[i] == l) return -left; }
  return p->back;
}
static inline double frontof(const Net *N, const Veh *p, int l) { return p->lane == l ? p->pos : backon(N, p, l) + LEN; }
static inline int lastany(const Env *e, int l) { const Lane *L = &e->ln[l]; return L->n ? L->rear : L->np ? L->part[0] : -1; }
static inline const Reg *findreg(const Veh *p, int k) { for (int i = 0; i < p->nreg; i++) if (p->reg[i].link == k) return &p->reg[i]; return 0; }

// ---- right of way (MSLink::opened, blockedAtTime, blockedByFoe)
static inline int unsafemerge(double lv, double fv) { return lv * lv / DEC <= fv * fv / DEC; }
static int foebrake(int now, int at, int fat, double imp, double dist, double *fab) {
  if (at - at % 1000 == fat - fat % 1000) return fat;
  if (at % 1000 > 0) at = at - at % 1000 + 1000;
  double m = DEC * imp, dt = (double)(fat - at) / 1000., d = dt * m, a = dt * d / 2, v = dist / ((double)(fat - now + 1000) / 1000.), dist2 = dist - v * ((double)(at - now) / 1000.);
  if (0.5 * v * v / m <= dist2) { *fab = 0; return fat + 30000; }
  double x = (sqrt(4 * (v - d) * (v - d) - 8 * m * a) * -0.5 - d + v) / m;
  *fab = v - (dt + x) * m; return fat + ms(x);
}
static int opened(const Env *e, const Net *N, int k, int at, double as, double ls, double imp, int ego) {
  const Link *K = &N->link[k]; char s = state(e, K);
  if (red(s)) return 0;
  if (K->bits & CONT) return 1;
  char es = (K->bits & (INNER | EXIT_AFTER)) ? state(e, &N->link[K->entry]) : 0;
  if (prio(s) || es == 'G') return 1;
  int lt = at + ms((K->len + LEN) / dmax(0.5 * (as + ls), EPS)), wasred = (K->bits & INNER) && es == 'r';
  for (int f = 0; f < K->nfl; f++) {
    const Link *F = &N->link[K->fl[f]]; int same = F->to == K->to;
    for (int h = e->head[K->fl[f]]; h >= 0;) {
      const Veh *p = &e->veh[h / MREG]; const Reg *r = &p->reg[h % MREG]; int vi = h / MREG; h = r->next;
      if (vi == ego || (wasred && !(p->v > HALT)) || !r->pass) continue;
      int fat = r->at; double fab = r->ab;
      if (imp > 0 && at < r->at) { int b = foebrake(e->time * 1000, at, r->at, imp, r->dist, &fab); fat = (int)(long long)((1. - imp) * (double)r->at + imp * (double)b); }
      if (r->lt < at) { if (same && (at - r->lt < 1000 || unsafemerge(r->ls, as))) return 0; }
      else if (fat > lt + 1000) { if (same && unsafemerge(ls, fab)) return 0; }
      else return 0;
    }
  }
  return 1;
}
static inline double impatience(const Veh *q) { return dmax(0., dmin(1., 0. + (double)(q->wait * 1000) / (double)180000)); }

// ---- cars already on the junction (MSLink::getLeaderInfo, MSVehicle::isLeader, checkLinkLeader, adaptToJunctionLeader)
static int isleader(const Env *e, const Net *N, const Veh *q, const Link *K, const Veh *p, double gap) {
  int j = N->jun[K->ib], fl = p->lane;
  if (!N->in[q->lane] || N->jun[q->lane] != j) return 1;
  if (!N->in[fl] || N->jun[fl] != j) return 1;
  int egot = q->ect, foet = p->et; const Link *E = &N->link[K->entry], *F = &N->link[N->lentry[fl]];
  if (F->from == E->from) { egot = q->ety; foet = p->ety; }
  else {
    int resp, resp2; char s = state(e, E), f = state(e, F);
    if (red(s) || red(f)) {
      if (!red(f) && p->v > HALT && gap < 0) {
        double fv = p->v + ACC, bg = brakegap(fv, 1.0), fg = -gap - LEN - 2 * MINGAP;
        resp = fg < bg; resp2 = !resp;
      } else resp = resp2 = 1;
    } else if (prio(s) != prio(f)) { resp = !prio(s); resp2 = !prio(f); }
    else if (yellow(s) && yellow(f)) { resp = p->v >= q->v; resp2 = q->v >= p->v; }
    else { resp = N->resp[K->idx][F->idx]; resp2 = N->resp[F->idx][K->idx]; }
    if (!resp) { foet = p->ect; egot = q->et; } else if (resp2) { foet = p->ect; egot = q->ect; }
  }
  if (egot == foet) return q->v == p->v ? q->rank < p->rank : q->v < p->v;
  return egot > foet;
}
static inline void adaptleave(Item *t, double v) { t->leave = t->leave < 0 ? v : dmin(t->leave, v); }
static void junctionleaders(Env *e, const Net *N, int vi, const Link *K, int lane, double seen, Item *last, double *v, double *vpass, double *vwait, int *req) {
  const Veh *q = &e->veh[vi];
  for (int i = 0; i < K->nfo; i++) {
    const Foe *f = &K->foe[i]; const Lane *L = &e->ln[f->lane];
    if (!L->n && !L->np) continue;
    double dc = seen - f->lbc, fdc = f->fdc;
    if (dc + f->cw < 0 && !f->st) continue;
    int calm = 0;
    if (f->cont && f->diff) { char s = state(e, &N->link[K->entry]), g = state(e, &N->link[N->lentry[f->lane]]); calm = (s == 'G' || s == 'g') && (g == 'G' || g == 'g'); }
    int fx = N->out[f->lane][0], a = L->n ? L->rear : -1, b = 0;
    while (a >= 0 || b < L->np) {
      int pi; if (a >= 0 && (b >= L->np || e->veh[a].pos < frontof(N, &e->veh[L->part[b]], f->lane))) { pi = a; a = e->veh[a].ahead; } else pi = L->part[b++];
      const Veh *p = &e->veh[pi]; int front = p->lane == f->lane;
      double lb = backon(N, p, f->lane) - 0., lbd = fdc - lb;
      int past = lbd + f->fcw + K->sag < 0, entered = lbd < LEN, noign = f->cont || f->st || f->ss;
      int way = ((!past && dc > 0) || (f->st && dc > lbd - LEN)) && (entered || (f->ss && !entered && fdc < dc)) && (f->flag != 1 || f->ss);
      const Reg *r = findreg(p, fx); int will = r ? r->pass : f->st;
      if (pi == vi) continue;
      if (!way && calm) continue;
      if (dc < -PEPS && !way) continue;
      if (f->ss && q->lane == K->ib && lb + LEN < q->pos - LEN) continue;
      if ((!noign || f->st) && !will && (!r || p->v < HALT) && front && !way) continue;
      double gap;
      if (f->cont && !f->ss) gap = -DBL_MAX;
      else {
        if (past && !f->st) continue;
        double l2 = lbd; if (f->st && l2 < 0) { double mm = f->flbc - f->lbc; if (mm > 0) l2 += mm; }
        gap = dc - MINGAP - l2 - f->fcw;
      }
      double d2 = (front ? noign : (f->st || f->ss)) ? -1 : dc;
      if (!(isleader(e, N, q, K, p, gap) || way)) continue;
      double vs = gap >= 0 ? follow(q->v, gap, p->v) : stopspeed(q->v, seen - N->len[lane] - PEPS);
      if (d2 >= 0) {
        double vstop = stopspeed(q->v, d2 - MINGAP);
        if (gap == -DBL_MAX) vs = dmax(vs, vstop);
        else {
          double ld = d2 - gap, tp = ld / dmax(p->v, HALT), vf = dmax(q->v, 2 * (d2 - MINGAP) / tp - q->v), v2 = q->v + (vf - q->v) / tp;
          vs = dmax(vs, dmin(v2, vstop));
        }
      }
      if (last) adaptleave(last, vs);
      *v = dmin(*v, vs); *vpass = dmin(*vpass, vs);
      if (last) *v = dmax(*v, last->wait);
      if (*v < HALT && (N->pred[p->lane] == N->pred[q->lane] || N->pred[p->lane] == q->lane || p->wait > 5)) { *req = 0; if (last && N->pred[p->lane] == q->lane) last->req = 0; }
    }
  }
  *vwait = dmin(*vwait, *v);
}

// ---- space beyond the junction (MSLane::getSpaceTillLastStanding, MSVehicle::checkRewindLinkLanes)
static double spacetill(const Env *e, const Net *N, int l, int ego, int *stopped) {
  double lens = 0;
  for (int a = e->ln[l].n ? e->ln[l].rear : -1; a >= 0; a = e->veh[a].ahead) {
    const Veh *p = &e->veh[a];
    if (p->v < HALT && a != ego) { *stopped = 1; return (p->pos - LEN) + brakegap(p->v, 1.0) - lens; }
    lens += LGAP;
  }
  return N->len[l] - lens;
}
static void keepclear(Env *e, const Net *N, int vi, int nfront, Item *it, int n) {
  const Veh *q = &e->veh[vi]; double space = 0; space = -(LGAP * nfront); int stopped = 0;
  for (int i = 0; i < n; i++) {
    Item *t = &it[i];
    if (t->link < 0 || stopped) { if (!stopped) t->space += space; else t->space = space; continue; }
    const Link *K = &N->link[t->link];
    if (K->via >= 0) {
      if (K->bits & HASFOES) { space = space - LGAP * e->ln[K->via].n; if (K->via == q->lane) space += LGAP; }
      else space = space + spacetill(e, N, K->via, vi, &stopped);
      t->space = space; continue;
    }
    int l = K->to, last = lastany(e, l);
    if (last < 0 || last == vi) { if (N->len[l] > LEN || (K->bits & HASFOES)) space += N->len[l]; t->space = space; }
    else {
      int st2 = 0; space += spacetill(e, N, l, vi, &st2);
      if (st2) { stopped = 1; t->stopped = 1; }
      t->space = space;
      if (e->veh[last].stuck) { stopped = 1; t->stopped = 1; }
    }
  }
  for (int i = n - 1; i > 0; --i) {
    Item *t = &it[i - 1], *nx = &it[i]; const Link *K = &N->link[t->link];
    int leave = K->via < 0 || nx->link < 0 || nx->req;
    int open = leave && (prio(state(e, K)) || i == 1 || opened(e, N, t->link, t->at, t->as, t->leave < 0 ? t->pass : t->leave, impatience(q), vi));
    int cont = ((K->bits & CONT) || open) && !t->stopped;
    if (!open) { stopped = 1; if (i > 1 && it[i - 2].link >= 0 && (N->link[it[i - 2].link].bits & CONT)) cont = 1; }
    if (cont) t->space = nx->space;
  }
  int rb = -1;
  for (int i = 0; stopped && i < n && rb < 0; i++) if (it[i].link >= 0 && it[i].space - LGAP < 0 && (N->link[it[i].link].bits & HASFOES)) rb = i;
  if (rb != -1 && !(rb == 0 && N->in[q->lane])) {
    double bg = brakegap(q->v, 0.);
    for (; rb < n; rb++) {
      Item *t = &it[rb]; if (t->link < 0) break;
      t->pass = t->wait;
      if (t->dist >= bg + PEPS && (!(N->link[t->link].bits & EXIT) || !it[rb - 1].req)) t->req = 0;
    }
  }
}

// ---- MSVehicle::planMoveInternal
static void plan(Env *e, const Net *N, int vi, int lead, int nfront) {
  Veh *q = &e->veh[vi]; Item *it = IT[vi]; int n = 0;
  const double v0 = q->v, maxV = nextmax(v0), vmc = dmax(v0 - DEC, 0.);
  int lane = q->lane, k = q->k, hadnon = 0, slowed = 0; Item *last = 0;
  double lanemax = dmax(vlane(N, q, lane), vmc), v = dmin(maxV, lanemax);
  const double dist = maxV + brakegap(maxV, 1.0), bd = brakegap(v0, 0);
  double seen = N->len[lane] - q->pos, snon = 0, sint = N->in[lane] ? seen : 0, vpass = dmin(estspeed(seen, v, ACC), lanemax);
  while (1) {
    if (lead >= 0 && lead != vi) {
      const Veh *p = &e->veh[lead]; double pb = backon(N, p, lane), gap = last ? pb + seen - N->len[lane] - MINGAP : pb - q->pos - MINGAP, vs; int onroute = 1;
      if (gap < 0 && last) {
        int bl = p->nfur ? p->fur[p->nfur - 1] : p->lane; onroute = bl == lane || !N->in[bl];
        if (!onroute) { double sd = seen - N->len[lane] - PEPS; int ib = N->link[last->link].ib; if (ib >= 0) sd -= N->len[ib]; vs = stopspeed(v0, sd); }
      }
      if (onroute) vs = follow(v0, gap, p->v);
      if (last) adaptleave(last, follow(last->leave, gap, p->v));
      v = dmin(v, vs); vpass = dmin(vpass, vs);
    }
    if (last) last->wait = dmin(last->wait, v);
    Item *t = &it[n];
    if (!N->nout[lane]) {
      double L = N->len[lane], da = seen + L - L - lanemax, va = dmax(EPS, freespeed(da, lanemax));
      v = dmin(v, va); if (last) adaptleave(last, va);
      memset(t, 0, sizeof *t); t->link = -1; t->wait = v; t->dist = seen; t->space = 1000; n++; break;
    }
    int ki = N->in[lane] ? N->out[lane][0] : N->out[lane][k < 32 ? (q->moves >> (2 * k)) & 3 : 1]; const Link *K = &N->link[ki]; char s = state(e, K);
    int yr = red(s) || yellow(s), canlane = seen >= bd;
    double lso = yr ? 1.0 : prio(s) ? dmin(VIS - PEPS, 1.0) : 0.;
    if (canlane) lso = dmin(lso, seen - bd);
    lso = dmax(PEPS, lso);
    double sd = dmax(0., seen - lso);
    int leaving = N->in[q->lane] && !last, abort = slowed && K->ib < 0, req = (v > SEPS && !abort) || leaving;
    double vwait = dmin(v, stopspeed(v0, sd));
    memset(t, 0, sizeof *t); t->link = (int16_t)ki; t->dist = seen;
    if (yr && canlane) {
      t->pass = v; t->wait = vwait; t->at = e->time * 1000 - 1000 + minarrive(seen, v, vpass); t->as = vwait; t->leave = -1; n++; break;
    }
    if (K->ib >= 0) junctionleaders(e, N, vi, K, lane, seen, last, &v, &vpass, &vwait, &req);
    if (last) adaptleave(last, lanemax);
    double as = vpass; int minor = !prio(s) && bd < seen && !contmajor(e, N, K);
    if (minor && !(seen <= VIS)) {
      double g = VIS - EPS, m = floor(.5 - ((0. + (sqrt(((1.) + (4.0 * ((1. * (2.0 * g / DEC - 0.)) + (0.))))) * -0.5)) / 1.)), h = 0.5 * m * (m - 1) * DEC, r = (g - h) / (m + 0.);
      as = dmin(vpass, estspeed(VIS, m * DEC + r, ACC)); slowed = 1;
    }
    t->at = e->time * 1000 - 1000 + minarrive(seen, v, as);
    double ab = 0; if (seen < brakegap(v, 1.0)) ab = dmin(arrivebrake(seen, v), as);
    int nx = K->via >= 0 ? K->via : K->to;
    t->pass = v; t->wait = vwait; t->req = (uint8_t)req; t->as = as; t->ab = ab; t->leave = dmin(vlane(N, q, nx), estspeed(K->len, as, ACC));
    n++;
    if (K->via < 0) hadnon = 1;
    if ((!req || v <= 0 || seen > dist) && hadnon && snon > dmax(LEN * 5, LEN + sint)) break;
    if (n >= MIT - 1) break;
    if (!N->in[lane]) k++;
    lane = nx; lanemax = vlane(N, q, lane);
    if (lanemax < v) { double va = dmax(freespeed(seen, lanemax), vmc - EPS); v = dmin(va, v); }   // freespeed is never below lanemax
    if (N->in[lane]) sint += N->len[lane]; else snon += N->len[lane];
    lead = lastany(e, lane);
    seen += N->len[lane];
    vpass = dmin(estspeed(N->len[lane], v, ACC), lanemax);
    last = t;
  }
  keepclear(e, N, vi, nfront, it, n);
  NI[vi] = (int16_t)n;
}

// ---- moving (MSVehicle::processLinkApproaches, executeMove, processLaneAdvances, updateFurtherLanes)
static inline void unpart(Env *e, int l, int vi) { Lane *L = &e->ln[l]; for (int i = 0; i < L->np; i++) if (L->part[i] == vi) { for (; i + 1 < L->np; i++) L->part[i] = L->part[i + 1]; L->np--; return; } }
static inline double draw(uint64_t key, int t) { uint64_t z = key + (uint64_t)t * 0xD6E8FEB86659FD93ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31; return (double)(z >> 11) * (1.0 / 9007199254740992.0); }
// returns 1 when the car has left the network
static int move(Env *e, const Net *N, int vi) {
  Veh *q = &e->veh[vi]; const Item *it = IT[vi]; int n = NI[vi];
  double vs = DBL_MAX, vsmin = -DBL_MAX, vsd = 0; int stuck = 0, canmin = 0; const double v0 = q->v, bd = brakegap(v0, 0.);
  for (int i = 0; i < n; i++) {
    const Item *t = &it[i];
    if (t->link >= 0 && t->req) {
      const Link *K = &N->link[t->link]; char s = state(e, K); int yel = yellow(s), can = t->dist > bd || v0 < DEC;
      if (yel && can) { vs = t->wait; stuck = 1; break; }
      int open = yel || opened(e, N, t->link, t->at, t->as, t->leave < 0 ? t->pass : t->leave, can ? impatience(q) : 1, vi);
      if (open && !prio(s) && !contmajor(e, N, K) && !(K->bits & CONT)) {
        if (!(t->dist <= VIS) && (can || !yel)) { vs = t->wait; stuck = 1; break; }
        vsd = t->dist; vsmin = dmin(dmin(vsd + PEPS, t->pass), nextmax(v0)); canmin = can;
      }
      if (open) { vs = t->pass; if (vs < DEC && vs <= t->wait && vs < nextmax(v0)) stuck = 1; }
      else if (!can && K->tl < 0 && t->dist < brakegapd(v0, 0., EDEC)) vs = t->pass;
      else { vs = t->wait; stuck = 1; break; }
      if (N->in[q->lane] && q->et == NEVER) q->et = e->time;
    } else {
      if (t->link >= 0 && N->link[t->link].ib >= 0 && N->in[q->lane] && N->jun[N->link[t->link].ib] == N->jun[q->lane]) { q->et = NEVER; q->ect = NEVER; }
      vs = t->wait;
      if (t->link >= 0 && (vs < v0 || vs < HALT)) stuck = 1;
      break;
    }
  }
  if (vs + EPS < vsmin) {
    if (canmin && vs < v0) { vs = dmin(vs, dmax(dmax(v0 - DEC, 0.), stopspeed(v0, vsd))); vsmin = 0; stuck = 1; } else vsmin = vs;
  }
  q->stuck = (uint8_t)stuck;
  // speed (MSCFModel::finalizeSpeed)
  double vme = dmax(v0 - EDEC, 0.), vmin = dmin(dmax(v0 - DEC, 0.), dmax(vs, vme)), amax = dmax(vlane(N, q, q->lane), vs) * 1. - v0;
  double vm = dmax(vmin, dmin(dmin(v0 + amax, nextmax(v0)), vs));
  if (e->sigma > 0) { double u = draw(q->key, e->time), x = vm - e->sigma * (vm < ACC ? vm : ACC) * u; vm = dmax(vmin, dmax(0., x)); }
  if (vm > 0) vm = dmax(vm, vsmin);
  if (fabs(vm) < SEPS) vm = 0.;
  vm = dmax(vm, 0.);
  double acc = vm - v0; q->v = vm; q->pos += vm;
  if (vm <= HALT && acc <= 0.5 * ACC) q->wait++; else q->wait = 0;
  // lanes
  int16_t passed[8]; int np = 0, start = q->lane;
  for (int i = q->nfur - 1; i >= 0; i--) passed[np++] = q->fur[i];
  passed[np++] = q->lane;
  int gone = 0;
  if (q->pos > N->len[q->lane]) {
    if (N->nout[q->lane]) {
      int ap = q->lane, i = 0;
      while (i < n && q->pos > N->len[ap]) {
        const Item *t = &it[i++]; if (t->link < 0) break;
        const Link *K = &N->link[t->link];
        if (red(state(e, K))) break;
        ap = K->via >= 0 ? K->via : K->to;
        q->pos -= N->len[q->lane]; if (!N->in[q->lane]) q->k++; q->lane = (int16_t)ap;
        if (K->bits & ENTRY) { q->et = e->time; q->ety = e->time; }
        if (!(K->bits & CONT) && (K->bits & (ENTRY | INNER))) { q->ect = e->time; q->et = q->ety; }
        if (K->bits & EXIT) q->et = q->ety = q->ect = NEVER;
        if (!N->nout[ap] && q->pos > N->len[ap] - PEPS) break;
        passed[np++] = (int16_t)ap;
      }
    } else if (!(q->pos > N->len[q->lane] - PEPS) && q->pos < N->len[q->lane] + EPS) q->pos = N->len[q->lane];
  }
  double vmx = dmin(vlane(N, q, q->lane), dmax(VMAX, vm)), tl = vmx > 0 ? (vmx - vm) / vmx : 0; q->loss += tl;
  e->jloss[N->jun[q->lane]] += tl * (1 + SLOW * (q->loss + q->late));
  gone = !N->nout[q->lane] && q->pos > N->len[q->lane] - PEPS;
  for (int i = 0; i < q->nfur; i++) unpart(e, q->fur[i], vi);
  q->nfur = 0;
  if (!gone) {
    if (q->pos > N->len[q->lane]) { q->pos = N->len[q->lane]; q->v = 0; e->lost++; }
    double b = q->pos - LEN;
    for (int i = np - 2; i >= 0 && b < 0; i--) { int l = passed[i]; q->fur[q->nfur++] = (int16_t)l; Lane *L = &e->ln[l]; if (L->np < 4) L->part[L->np++] = (int16_t)vi; b += N->len[l]; }
    q->back = b;
  }
  (void)start; return gone;
}

static inline void unlink_(Env *e, int l, int vi) {
  Lane *L = &e->ln[l]; Veh *q = &e->veh[vi];
  if (q->ahead >= 0) e->veh[q->ahead].behind = q->behind; else L->front = q->behind;
  if (q->behind >= 0) e->veh[q->behind].ahead = q->ahead; else L->rear = q->ahead;
  L->n--;
}
static inline void addrear(Env *e, int l, int vi) {
  Lane *L = &e->ln[l]; Veh *q = &e->veh[vi]; q->behind = -1; q->ahead = L->n ? L->rear : -1;
  if (L->n) e->veh[L->rear].behind = (int16_t)vi; else L->front = (int16_t)vi;
  L->rear = (int16_t)vi; L->n++; e->came[l]++;
}
static inline void sortpart(Env *e, const Net *N, int l) {
  Lane *L = &e->ln[l];
  for (int i = 1; i < L->np; i++) { int16_t x = L->part[i]; double b = backon(N, &e->veh[x], l); int j = i; for (; j > 0 && backon(N, &e->veh[L->part[j - 1]], l) > b; j--) L->part[j] = L->part[j - 1]; L->part[j] = x; }
}

// everyone plans, from where they were at the end of the last second, and announces arrivals at the junctions
static void announce(Env *e, const Net *N) {
  for (int a = 0; a < e->nact; a++) {
    int l = e->act[a]; const Lane *L = &e->ln[l]; int lead = -1, nf = 0, pt = L->np - 1;
    for (int vi = L->front; vi >= 0; vi = e->veh[vi].behind) {
      while (pt >= 0 && frontof(N, &e->veh[L->part[pt]], l) > e->veh[vi].pos) lead = L->part[pt--];
      plan(e, N, vi, lead, nf++); lead = vi;
    }
  }
  for (int k = 0; k < N->nk; k++) e->head[k] = -1;
  for (int a = 0; a < e->nact; a++) for (int vi = e->ln[e->act[a]].front; vi >= 0; vi = e->veh[vi].behind) {
    Veh *q = &e->veh[vi]; const Item *it = IT[vi]; int m = 0;
    for (int i = 0; i < NI[vi] && m < MREG; i++) if (it[i].link >= 0) {
      const Item *t = &it[i]; Reg *r = &q->reg[m]; double ls = t->leave < 0 ? t->pass : t->leave;
      r->as = t->as; r->ls = ls; r->ab = t->ab; r->dist = t->dist; r->at = t->at; r->lt = t->at + ms((N->link[t->link].len + LEN) / dmax(0.5 * (t->as + ls), EPS)); r->link = t->link; r->pass = t->req;
      r->next = e->head[t->link]; e->head[t->link] = (int16_t)(vi * MREG + m); m++;
    }
    q->nreg = (uint8_t)m;
  }
}
// one simulated second with the signals in e->sig
void ts_second(Env *e) {
  const Net *N = &NETS[e->net];
  for (int i = 0; i < N->nl; i++) { int l = N->bynum[i]; if (e->changed[l]) { e->changed[l] = 0; if (!e->active[l] && e->ln[l].n) { e->act[e->nact++] = (int16_t)l; e->active[l] = 1; } } }
  announce(e, N);
  // move
  int16_t buf[MV], into[ML]; int nb = 0, ni = 0, na = 0;
  for (int a = 0; a < e->nact; a++) {
    int l = e->act[a];
    for (int vi = e->ln[l].front; vi >= 0;) {
      int nx = e->veh[vi].behind, gone = move(e, N, vi);
      if (gone) {
        Veh *q = &e->veh[vi]; unlink_(e, l, vi); if (e->trip) e->trip[q->car] = (float)q->loss;
        for (int i = 0; i < q->nreg; i++) { int16_t *h = &e->head[q->reg[i].link]; while (*h >= 0 && *h / MREG != vi) h = &e->veh[*h / MREG].reg[*h % MREG].next; if (*h >= 0) *h = q->reg[i].next; }
        q->nreg = 0; e->freev[e->nfree++] = (int16_t)vi; e->on--; e->done++;
      } else if (e->veh[vi].lane != l) {
        unlink_(e, l, vi); int t = e->veh[vi].lane; buf[nb++] = (int16_t)vi; int i = 0; while (i < ni && into[i] != t) i++; if (i == ni) into[ni++] = (int16_t)t;
      }
      vi = nx;
    }
    if (e->ln[l].n) e->act[na++] = (int16_t)l; else e->active[l] = 0;
  }
  e->nact = na;
  // cars that changed lane join the back of the new one, lanes in order of their name
  for (int i = 1; i < ni; i++) { int16_t x = into[i]; int j = i; for (; j > 0 && N->srank[into[j - 1]] > N->srank[x]; j--) into[j] = into[j - 1]; into[j] = x; }
  for (int i = 0; i < ni; i++) {
    int l = into[i], was = e->ln[l].n; int16_t c[64]; int nc = 0;
    for (int b = 0; b < nb; b++) if (e->veh[buf[b]].lane == l) c[nc++] = buf[b];
    for (int x = 1; x < nc; x++) { int16_t y = c[x]; int j = x; for (; j > 0; j--) { const Veh *A = &e->veh[c[j - 1]], *B = &e->veh[y]; double pa = backon(N, A, l), pb = backon(N, B, l); if (pa > pb || (pa == pb && A->car > B->car)) break; c[j] = c[j - 1]; } c[j] = y; }
    for (int x = 0; x < nc; x++) addrear(e, l, c[x]);
    sortpart(e, N, l);
    if (!was && e->ln[l].n && !e->active[l]) { e->act[e->nact++] = (int16_t)l; e->active[l] = 1; }
  }
  // new cars
  for (int r = 0; r < N->ne; r++) {
    int i = e->next[r]; if (i >= e->ncar[r] || e->cars[r][i].depart > e->time) continue;
    const Car *C = &e->cars[r][i]; int l = N->entry[r], lead = lastany(e, l); double top = dmin(VMAX, N->vm[l] * C->sf), sp = top; int ok = e->on < MV;
    if (lead >= 0) { double gap = backon(N, &e->veh[lead], l) + -(LEN + PEPS) - MINGAP; if (gap < 0) ok = 0; else sp = dmin(sp, safefollow(gap, sp, e->veh[lead].v, 1)); }
    if (ok) {
      int vi = e->nfree ? e->freev[--e->nfree] : e->high++; Veh *q = &e->veh[vi];
      q->pos = LEN + PEPS; q->v = sp; q->loss = 0; q->late = (float)(e->time - C->depart); q->sf = C->sf; q->back = 0; q->key = C->key; q->moves = C->moves; q->car = e->id[r][i]; q->rank = C->rank; q->wait = 0; q->et = q->ety = q->ect = NEVER;
      q->lane = (int16_t)l; q->nfur = 0; q->k = 0; q->stuck = 0; q->nreg = 0; addrear(e, l, vi); if (e->ln[l].n == 1) e->changed[l] = 1;
      e->next[r]++; e->on++; if (e->delay) e->delay[q->car] = (float)(e->time - C->depart);
    }
  }
  e->time++;
}
