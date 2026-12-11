/* C optimizado: estructura de arrays, restrict, sin asignaciones en el lazo, hilos persistentes por
 * repetición con barreras. Cada hilo es dueño de un rango de neuronas postsinápticas, así que el
 * orden de cada suma por neurona es el mismo con 1 o 2 hilos (resultado bit a bit igual). */
#include <math.h>
#include <pthread.h>
#include "setup.h"

#define MAXT 8
typedef struct { pthread_barrier_t b; int T; } Bar;
static inline void bar_wait(Bar *b) { if (b->T > 1) pthread_barrier_wait(&b->b); }

typedef struct { void *st; int tid, steps; void (*fn)(void *, int, int); } Job;
static void *job_main(void *p) { Job *j = (Job *)p; j->fn(j->st, j->tid, j->steps); return 0; }
static void par(void (*fn)(void *, int, int), void *st, int T, int steps) {
    pthread_t th[MAXT]; Job jb[MAXT];
    for (int k = 0; k < T; k++) { jb[k].st = st; jb[k].tid = k; jb[k].steps = steps; jb[k].fn = fn; }
    for (int k = 1; k < T; k++) pthread_create(&th[k], 0, job_main, &jb[k]);
    fn(st, 0, steps);
    for (int k = 1; k < T; k++) pthread_join(th[k], 0);
}
static inline uint32_t lower_bound(const uint32_t *a, uint32_t lo, uint32_t hi, uint32_t key) {
    while (lo < hi) { uint32_t m = lo + (hi - lo) / 2; if (a[m] < key) lo = m + 1; else hi = m; }
    return lo;
}

/* ============================================================================ núcleo a */
typedef struct {
    NetA g; uint64_t seed; int T; Bar bar;
    float *v, *u, *thr, *erate, *bias, *wpv, *sst, *I, *xin;
    int32_t *refr; uint32_t *cnt_e, *cnt_b;
    uint32_t *ein[MAXT], nein[MAXT], *ev[MAXT], nev[MAXT];
    unsigned char *evb[MAXT];
    uint32_t *bcur[MAXT], nbcur[MAXT], *bprev[MAXT], nbprev[MAXT];
    uint64_t t, syn[MAXT];
    uint32_t ne_prev; float pvsum, pvm, fr;
    int nlo[MAXT + 1], jlo[MAXT + 1];
} SA;

static void a_thread(void *p, int tid, int steps) {
    SA *s = (SA *)p;
    const NetA *g = &s->g;
    const int N = g->N, T = s->T, Ka = g->Ka;
    const int nlo = s->nlo[tid], nhi = s->nlo[tid + 1], jlo = s->jlo[tid], jhi = s->jlo[tid + 1];
    float *restrict v = s->v, *restrict u = s->u, *restrict thr = s->thr, *restrict er = s->erate;
    float *restrict I = s->I, *restrict xin = s->xin, *restrict w = g->w;
    const float *restrict pin = g->pin, *restrict ya = g->ya;
    const uint32_t *restrict out_ptr = g->out_ptr, *restrict out_post = g->out_post, *restrict out_sid = g->out_sid;
    const uint32_t *restrict row_ptr = g->row_ptr, *restrict pre = g->pre, *restrict aout = g->aout_post;
    const float pvg_n = A_PV_GAIN / (float)N, cda = (1.0f - A_DA) * A_C, ode = 1.0f - A_DE;
    const float dpos = A_ETA * ((1.0f - A_PB) - A_LAM), dneg = A_ETA * ((0.0f - A_PB) - A_LAM);
    const uint64_t seed = s->seed, t0 = s->t;
    uint64_t syn = 0;
    for (int st = 0; st < steps; st++) {
        const uint64_t t = t0 + st;
        /* P1: entrada de Poisson y su traza; apical (fuga y SST); corriente tónica */
        const float fr_prev = (float)s->ne_prev / (float)N;
        uint32_t *restrict ein = s->ein[tid], ne_in = 0;
        for (int j = jlo; j < jhi; j++) {
            const int sp = unif32(hsh(seed, 1, t, j)) < pin[j];
            xin[j] = xin[j] * A_DP + (float)sp;
            ein[ne_in] = j; ne_in += sp;
        }
        s->nein[tid] = ne_in;
        for (int i = nlo; i < nhi; i++) { u[i] = (u[i] * A_DA + cda) - s->sst[i] * fr_prev; I[i] = s->bias[i]; }
        bar_wait(&s->bar);
        /* P2: propagación por eventos hacia el rango propio de neuronas */
        for (int tt = 0; tt < T; tt++) {
            const uint32_t *e = s->ein[tt];
            for (uint32_t q = 0; q < s->nein[tt]; q++) {
                const uint32_t j = e[q];
                uint32_t a = out_ptr[j], b = out_ptr[j + 1];
                if (T > 1) { if (tid > 0) a = lower_bound(out_post, a, b, nlo); if (tid < T - 1) b = lower_bound(out_post, a, b, nhi); }
                for (uint32_t x = a; x < b; x++) I[out_post[x]] += w[out_sid[x]];
                syn += b - a;
            }
        }
        for (int tt = 0; tt < T; tt++) {
            const uint32_t *bl = s->bprev[tt];
            for (uint32_t q = 0; q < s->nbprev[tt]; q++) {
                uint32_t a = bl[q] * Ka, b = a + Ka;
                if (T > 1) { if (tid > 0) a = lower_bound(aout, a, b, nlo); if (tid < T - 1) b = lower_bound(aout, a, b, nhi); }
                for (uint32_t x = a; x < b; x++) u[aout[x]] += ya[x];
                syn += b - a;
            }
        }
        /* soma, umbral, ráfaga y tasa propia */
        const float pv = s->pvsum * pvg_n;
        uint32_t *restrict evl = s->ev[tid], ne = 0, nb = 0, *restrict bl = s->bcur[tid];
        unsigned char *restrict evb = s->evb[tid];
        for (int i = nlo; i < nhi; i++) {
            float th = thr[i] * A_DTH;
            int spk = 0;
            if (s->refr[i] > 0) s->refr[i]--;
            else {
                float vv = (v[i] * A_DM + I[i]) - s->wpv[i] * pv;
                if (vv >= 1.0f + th) {
                    vv = 0.0f; s->refr[i] = A_REFR; th += A_THR_INC; spk = 1;
                    float hh = 1.0f - er[i] / A_EMAX;
                    if (hh < 0.0f) hh = 0.0f;
                    const float ui = u[i];
                    float pb = 0.0f;
                    if (ui > 0.0f) {
                        const float x = (A_ALPHA * hh) * (ui - A_C) + A_LPB;
                        pb = 0.5f + 0.5f * (x / (1.0f + fabsf(x)));
                    }
                    const int b = pb > 0.0f && unif32(hsh(seed, 2, t, i)) < pb;
                    evl[ne] = i; evb[ne] = (unsigned char)b; ne++;
                    if (b) bl[nb++] = i;
                    s->cnt_e[i]++; s->cnt_b[i] += b;
                }
                v[i] = vv;
            }
            thr[i] = th;
            er[i] = er[i] * A_DE + (float)spk * ode;
        }
        s->nev[tid] = ne; s->nbcur[tid] = nb;
        /* plasticidad por ráfaga en las filas de los eventos propios */
        for (uint32_t q = 0; q < ne; q++) {
            const uint32_t i = evl[q];
            const float d = evb[q] ? dpos : dneg;
            const uint32_t a = row_ptr[i], b = row_ptr[i + 1];
            for (uint32_t x = a; x < b; x++) {
                float nw = w[x] + d * xin[pre[x]];
                nw = nw > A_WMAX ? A_WMAX : nw;
                nw = nw < -A_WMAX ? -A_WMAX : nw;
                w[x] = nw;
            }
            syn += b - a;
        }
        bar_wait(&s->bar);
        /* P3 (un hilo): suma secuencial de la tasa, eventos, ráfagas al paso siguiente */
        if (tid == 0) {
            float acc = 0.0f;
            for (int i = 0; i < N; i++) acc += er[i];
            uint32_t tot = 0;
            for (int k = 0; k < T; k++) {
                tot += s->nev[k];
                uint32_t *x = s->bprev[k]; s->bprev[k] = s->bcur[k]; s->bcur[k] = x;
                s->nbprev[k] = s->nbcur[k];
            }
            s->pvsum = acc; s->pvm = acc / (float)N; s->fr = (float)tot / (float)N; s->ne_prev = tot;
        }
        bar_wait(&s->bar);
        /* P4: homeostasis (Vogels e intrínseca) y SST */
        const float pvm = s->pvm, ks = A_ETA_S * s->fr;
        for (int i = nlo; i < nhi; i++) {
            const float err = er[i] - A_RHO;
            float nw = s->wpv[i] + (A_ETA_PV * err) * pvm;
            s->wpv[i] = nw < 0.0f ? 0.0f : nw;
            s->bias[i] = s->bias[i] - A_ETA_IP * err;
            s->sst[i] = s->sst[i] + ks * (u[i] - A_C);
        }
    }
    s->syn[tid] += syn;
}
static void a_run(void *p, int steps) { SA *s = (SA *)p; par(a_thread, s, s->T, steps); s->t += steps; }
static uint64_t a_syn(void *p) { SA *s = (SA *)p; uint64_t x = 0; for (int k = 0; k < s->T; k++) x += s->syn[k]; return x; }
static void a_state(void *p, Checksum *c) {
    SA *s = (SA *)p; int N = s->g.N;
    cs_add(c, s->v, N, 4); cs_add(c, s->u, N, 4); cs_add(c, s->thr, N, 4); cs_add(c, s->erate, N, 4);
    cs_add(c, s->bias, N, 4); cs_add(c, s->wpv, N, 4); cs_add(c, s->sst, N, 4); cs_add(c, s->refr, N, 4);
    cs_add(c, s->cnt_e, N, 4); cs_add(c, s->cnt_b, N, 4); cs_add(c, s->xin, s->g.Nin, 4);
    cs_add(c, s->g.w, s->g.S, 4); cs_add(c, &s->pvsum, 1, 4);
}
Kern make_a(int N, int K, uint64_t seed, int T) {
    SA *s = (SA *)xcalloc(sizeof(SA));
    s->g = build_a(N, K, seed); s->seed = seed; s->T = T < 1 ? 1 : (T > MAXT ? MAXT : T);
    if (s->T > 1) pthread_barrier_init(&s->bar.b, 0, s->T);
    s->bar.T = s->T;
    float **f[] = {&s->v, &s->u, &s->thr, &s->erate, &s->bias, &s->wpv, &s->sst, &s->I};
    for (int k = 0; k < 8; k++) *f[k] = (float *)xcalloc(4ull * N);
    s->xin = (float *)xcalloc(4ull * N);
    s->refr = (int32_t *)xcalloc(4ull * N); s->cnt_e = (uint32_t *)xcalloc(4ull * N); s->cnt_b = (uint32_t *)xcalloc(4ull * N);
    for (int i = 0; i < N; i++) { s->u[i] = A_C; s->bias[i] = A_BIAS0; s->wpv[i] = 1.0f; }
    for (int k = 0; k <= s->T; k++) { s->nlo[k] = (int)((int64_t)N * k / s->T); s->jlo[k] = (int)((int64_t)N * k / s->T); }
    for (int k = 0; k < s->T; k++) {
        int n = s->nlo[k + 1] - s->nlo[k], m = s->jlo[k + 1] - s->jlo[k];
        s->ein[k] = (uint32_t *)xmalloc(4ull * m); s->ev[k] = (uint32_t *)xmalloc(4ull * n);
        s->evb[k] = (unsigned char *)xmalloc(n); s->bcur[k] = (uint32_t *)xmalloc(4ull * n);
        s->bprev[k] = (uint32_t *)xmalloc(4ull * n);
    }
    Kern k = {s, a_run, a_state, a_syn};
    return k;
}

/* ============================================================================ núcleo b */
typedef struct {
    NetB g; uint64_t seed; int T; Bar bar;
    float *e, *xpre, *spkf, *pt, *I;
    uint64_t t, syn;
    int rlo[MAXT + 1], plo[MAXT + 1];
} SB;

static void b_thread(void *p, int tid, int steps) {
    SB *s = (SB *)p;
    const int rlo = s->rlo[tid], rhi = s->rlo[tid + 1], plo = s->plo[tid], phi = s->plo[tid + 1];
    const uint32_t *restrict rp = s->g.row_ptr, *restrict col = s->g.col;
    float *restrict w = s->g.w, *restrict e = s->e, *restrict xpre = s->xpre, *restrict spkf = s->spkf;
    float *restrict pt = s->pt, *restrict I = s->I;
    const uint64_t seed = s->seed;
    for (int st = 0; st < steps; st++) {
        const uint64_t t = s->t + st;
        for (int j = plo; j < phi; j++) {
            const float sp = unif32(hsh(seed, 11, t, j)) < B_PPRE ? 1.0f : 0.0f;
            spkf[j] = sp; xpre[j] = xpre[j] * B_DP + sp;
        }
        for (int i = rlo; i < rhi; i++) pt[i] = unif32(hsh(seed, 12, t, i)) - 0.5f;
        const float etaM = B_ETA * (unif32(hsh(seed, 13, t, 0)) - 0.5f);
        bar_wait(&s->bar);
        for (int i = rlo; i < rhi; i++) {
            const float pi = pt[i];
            const uint32_t a = rp[i], b = rp[i + 1];
            for (uint32_t x = a; x < b; x++) {     /* vectorizable: gather de xpre */
                const float en = e[x] * B_DE + xpre[col[x]] * pi;
                e[x] = en;
                float wn = w[x] + etaM * en;
                wn = wn > B_WMAX ? B_WMAX : wn;
                wn = wn < -B_WMAX ? -B_WMAX : wn;
                w[x] = wn;
            }
            float acc = 0.0f;                      /* reducción en orden: no se reasocia */
            for (uint32_t x = a; x < b; x++) acc += w[x] * spkf[col[x]];
            I[i] = acc;
        }
        bar_wait(&s->bar);
    }
}
static void b_run(void *p, int steps) {
    SB *s = (SB *)p; par(b_thread, s, s->T, steps); s->t += steps; s->syn += (uint64_t)steps * s->g.S;
}
static uint64_t b_syn(void *p) { return ((SB *)p)->syn; }
static void b_state(void *p, Checksum *c) {
    SB *s = (SB *)p;
    cs_add(c, s->xpre, s->g.N, 4); cs_add(c, s->e, s->g.S, 4); cs_add(c, s->g.w, s->g.S, 4); cs_add(c, s->I, s->g.N, 4);
}
Kern make_b(int N, int K, uint64_t seed, int T) {
    SB *s = (SB *)xcalloc(sizeof(SB));
    s->g = build_b(N, K, seed); s->seed = seed; s->T = T < 1 ? 1 : (T > MAXT ? MAXT : T);
    if (s->T > 1) pthread_barrier_init(&s->bar.b, 0, s->T);
    s->bar.T = s->T;
    s->e = (float *)xcalloc(4ull * s->g.S);
    s->xpre = (float *)xcalloc(4ull * N); s->spkf = (float *)xcalloc(4ull * N);
    s->pt = (float *)xcalloc(4ull * N); s->I = (float *)xcalloc(4ull * N);
    for (int k = 0; k <= s->T; k++) {   /* filas repartidas por cantidad de sinapsis */
        uint64_t target = (uint64_t)s->g.S * k / s->T;
        int lo = 0, hi = N;
        while (lo < hi) { int m = (lo + hi) / 2; if (s->g.row_ptr[m] < target) lo = m + 1; else hi = m; }
        s->rlo[k] = k == s->T ? N : lo;
        s->plo[k] = (int)((int64_t)N * k / s->T);
    }
    s->rlo[0] = 0;
    Kern k = {s, b_run, b_state, b_syn};
    return k;
}

/* ============================================================================ núcleo c */
typedef struct {
    int A; uint64_t seed, t, syn;
    int32_t role[C_KS], firma[C_KS], payer[C_KS], stock[C_KS], sym[C_KS], prev[C_KS], sig[C_KS], cnt[C_KS];
    double uk[C_KS];
    int32_t tab[C_KS][2][4][4];
    int32_t ctx;
    double entrada, disipada;
    int32_t *fuente, *edad, *gusto, *mt, *mcount, *key;
    double *E, *liq1, *liq2, *cor1, *cor2, *C, *gasto;
    int8_t *mval; uint8_t *minv; float *obs;
} SC;

static void c_run(void *p, int steps) {
    SC *s = (SC *)p;
    const int A = s->A, Ks = C_KS;
    const uint64_t seed = s->seed;
    for (int st = 0; st < steps; st++) {
        const uint64_t t = s->t;
        /* 1-2. observación */
        for (int k = 0; k < Ks; k++) s->cnt[k] = 0;
        for (int i = 0; i < A; i++) s->cnt[s->fuente[i]]++;
        for (int i = 0; i < A; i++) {
            float *restrict o = s->obs + (size_t)i * C_NOBS;
            const int f = s->fuente[i];
            memset(o, 0, sizeof(float) * C_NOBS);
            o[f] = 1.0f; o[Ks + s->sym[f]] = 1.0f; o[Ks + 4 + s->prev[f]] = 1.0f;
            const int key = f * 16 + s->prev[f] * 4 + s->sym[f];
            s->key[i] = key;
            const int v = s->mval[(size_t)i * C_NE + key];
            if (v >= 0) o[Ks + 8 + v] = 1.0f;
            for (int k = 0; k < Ks; k++) {
                o[Ks + 12 + k] = (float)s->stock[k] / 4.0f;
                int ot = s->cnt[k] - (k == f); ot = ot < 3 ? ot : 3;
                o[2 * Ks + 12 + k] = (float)ot / 3.0f;
            }
            if (s->gusto[i] >= 0) o[3 * Ks + 12 + s->gusto[i]] = 1.0f;
            o[3 * Ks + 16 + s->ctx] = 1.0f;
            o[3 * Ks + 18] = (float)s->E[i]; o[3 * Ks + 19] = (float)s->C[i];
            o[3 * Ks + 20] = (float)s->liq1[i]; o[3 * Ks + 21] = (float)s->cor1[i];
        }
        /* 3. las fuentes avanzan */
        for (int k = 0; k < Ks; k++) {
            if (s->role[k] == 1 || s->role[k] == 5) s->sig[k] = (int32_t)(hsh(seed, 25, t, k) % 4);
            else s->sig[k] = s->tab[k][s->ctx][s->prev[k]][s->sym[k]];
        }
        /* 4. invalidar lo contradicho */
        for (int i = 0; i < A; i++) {
            const size_t x = (size_t)i * C_NE + s->key[i];
            const int v = s->mval[x];
            if (v >= 0 && v != s->sig[s->fuente[i]]) s->minv[x] = 1;
        }
        /* 5. actos, en orden de agente */
        for (int i = 0; i < A; i++) {
            const uint64_t hh = hsh(seed, 24, t, i);
            const int act = (int)(hh % (Ks + 4)), resp = (int)((hh >> 16) & 3), spikes = (int)((hh >> 24) & 1023);
            s->gusto[i] = -1;
            double g = 0.001;
            const int f = s->fuente[i];
            if (act >= 1 && act <= Ks) {
                if (act - 1 != f) { s->fuente[i] = act - 1; g += 0.0008; }
            } else if (act == Ks + 1) {
                g += 0.0008;
                if (s->payer[f] && s->stock[f] > 0) {
                    const double e = s->uk[f];
                    s->stock[f]--;
                    if (resp == s->sig[f]) s->liq1[i] += e; else s->disipada += e;
                    if (s->role[f] == 2) s->cor1[i] += 0.3;
                    s->gusto[i] = s->firma[f];
                }
            } else if (act == Ks + 2) {
                g += 0.001;
                const size_t x = (size_t)i * C_NE + f * 16 + s->prev[f] * 4 + s->sym[f];
                if (s->mval[x] >= 0 || s->mcount[i] < 48) {
                    if (s->mval[x] < 0) s->mcount[i]++;
                    s->mval[x] = (int8_t)s->sig[f]; s->mt[x] = (int32_t)t; s->minv[x] = 0;
                }
            } else if (act == Ks + 3) {
                g += 0.006;
                int8_t *mv = s->mval + (size_t)i * C_NE; uint8_t *mi = s->minv + (size_t)i * C_NE;
                const int32_t *mt = s->mt + (size_t)i * C_NE;
                int rm = 0;
                for (int x = 0; x < C_NE; x++)
                    if (mv[x] >= 0 && (mi[x] != 0 || mt[x] < (int64_t)t - 300)) { mv[x] = -1; mi[x] = 0; rm++; }
                s->mcount[i] -= rm;
            }
            g = g + (2.0e-5 * (double)spikes + 4.0e-8 * (double)(spikes * 137));
            g = g + 2.0e-5 * (double)s->mcount[i];
            s->gasto[i] = g;
        }
        /* 6. */
        for (int k = 0; k < Ks; k++) { s->prev[k] = s->sym[k]; s->sym[k] = s->sig[k]; }
        /* 7. metabolismo */
        for (int i = 0; i < A; i++) {
            const double f1 = s->liq1[i] / 4.0, f2 = s->liq2[i] / 8.0;
            s->liq1[i] = s->liq1[i] - f1; s->liq2[i] = s->liq2[i] + (f1 - f2);
            const double c1 = s->cor1[i] / 12.0, c2 = s->cor2[i] / 15.0;
            s->cor1[i] = s->cor1[i] - c1; s->cor2[i] = s->cor2[i] + (c1 - c2);
            double E = s->E[i] + f2, C = s->C[i] + c2;
            const int f = s->fuente[i];
            int8_t *mv = s->mval + (size_t)i * C_NE;
            const int key = f * 16 + s->prev[f] * 4 + s->sym[f];
            if (mv[key] >= 0) s->mt[(size_t)i * C_NE + key] = (int32_t)t;
            if (s->mcount[i] > 0 && unif64(hsh(seed, 26, t, i)) < 0.05 * C) {
                const uint64_t hs = hsh(seed, 27, t, i);
                const int slot = (int)(hs % C_NE);
                if (mv[slot] >= 0) mv[slot] = (int8_t)((hs >> 32) & 3);
            }
            double rep = 0.01 * C; rep = C < rep ? C : rep;
            const double costo = s->gasto[i] + rep * 0.02;
            const double pagado = E < costo ? E : costo;
            E = E - pagado;
            if (pagado >= costo - 1e-15) C = C - rep;
            double exc = 0.0;
            if (E > 1.0) { exc = E - 1.0; E = 1.0; }
            s->edad[i]++;
            const int dead = E <= 0.0;
            const double cont = dead ? (E + s->liq1[i]) + s->liq2[i] : 0.0;
            s->disipada += pagado; s->disipada += exc; s->disipada += cont;
            if (dead) {
                E = 0.6; s->liq1[i] = 0.0; s->liq2[i] = 0.0; s->cor1[i] = 0.0; s->cor2[i] = 0.0; C = 0.0;
                s->edad[i] = 0; s->gusto[i] = -1;
                memset(mv, -1, C_NE); memset(s->minv + (size_t)i * C_NE, 0, C_NE); s->mcount[i] = 0;
                s->fuente[i] = (int32_t)(hsh(seed, 29, t, i) % Ks);
                s->entrada += 0.6;
            }
            s->E[i] = E; s->C[i] = C;
        }
        /* 8. regeneración */
        for (int k = 0; k < Ks; k++)
            if (s->payer[k] && s->stock[k] < 4 && unif64(hsh(seed, 28, t, k)) < 0.08) { s->stock[k]++; s->entrada += s->uk[k]; }
        /* 9. contexto */
        if (t % 50 == 49) s->ctx = 1 - s->ctx;
        s->syn += A;
        s->t++;
    }
}
static uint64_t c_syn(void *p) { return ((SC *)p)->syn; }
static void c_state(void *p, Checksum *c) {
    SC *s = (SC *)p; int A = s->A;
    cs_add(c, s->fuente, A, 4); cs_add(c, s->E, A, 8); cs_add(c, s->liq1, A, 8); cs_add(c, s->liq2, A, 8);
    cs_add(c, s->cor1, A, 8); cs_add(c, s->cor2, A, 8); cs_add(c, s->C, A, 8); cs_add(c, s->edad, A, 4);
    cs_add(c, s->gusto, A, 4); cs_add(c, s->mval, (size_t)A * C_NE, 1); cs_add(c, s->mt, (size_t)A * C_NE, 4);
    cs_add(c, s->minv, (size_t)A * C_NE, 1); cs_add(c, s->mcount, A, 4); cs_add(c, s->obs, (size_t)A * C_NOBS, 4);
    cs_add(c, s->stock, C_KS, 4); cs_add(c, s->sym, C_KS, 4); cs_add(c, s->prev, C_KS, 4);
    double sc[2] = {s->disipada, s->entrada}; cs_add(c, sc, 2, 8);
    cs_add(c, &s->ctx, 1, 4);
}
Kern make_c(int A, int K, uint64_t seed, int T) {
    (void)K; (void)T;
    SC *s = (SC *)xcalloc(sizeof(SC));
    static const double unit[6] = {0.08, 0.0, 0.04, 0.0, 0.0, 0.0};
    s->A = A; s->seed = seed;
    for (int k = 0; k < C_KS; k++) {
        s->role[k] = k % 6; s->firma[k] = k % 4; s->payer[k] = s->role[k] < 3; s->uk[k] = unit[s->role[k]];
        for (int x = 0; x < 32; x++) s->tab[k][x / 16][(x / 4) % 4][x % 4] = (int32_t)(hsh(seed, 21, (uint64_t)k * 32 + x, 0) % 4);
        if (s->role[k] != 3) memcpy(s->tab[k][1], s->tab[k][0], sizeof s->tab[k][0]);
        s->sym[k] = (int32_t)(hsh(seed, 22, k, 0) % 4); s->prev[k] = (int32_t)(hsh(seed, 23, k, 0) % 4);
        s->stock[k] = s->payer[k] ? 4 : 0;
    }
    double en = 0.0;
    for (int k = 0; k < C_KS; k++) en += s->stock[k] * s->uk[k];
    s->entrada = en + A * 0.6;
    s->fuente = (int32_t *)xmalloc(4ull * A); s->edad = (int32_t *)xcalloc(4ull * A); s->gusto = (int32_t *)xmalloc(4ull * A);
    s->mcount = (int32_t *)xcalloc(4ull * A); s->key = (int32_t *)xcalloc(4ull * A);
    double **d[] = {&s->E, &s->liq1, &s->liq2, &s->cor1, &s->cor2, &s->C, &s->gasto};
    for (int k = 0; k < 7; k++) *d[k] = (double *)xcalloc(8ull * A);
    s->mval = (int8_t *)xmalloc((size_t)A * C_NE); memset(s->mval, -1, (size_t)A * C_NE);
    s->mt = (int32_t *)xcalloc(4ull * A * C_NE); s->minv = (uint8_t *)xcalloc((size_t)A * C_NE);
    s->obs = (float *)xcalloc(4ull * A * C_NOBS);
    for (int i = 0; i < A; i++) { s->fuente[i] = (int32_t)(hsh(seed, 20, i, 0) % C_KS); s->E[i] = 0.6; s->gusto[i] = -1; }
    Kern k = {s, c_run, c_state, c_syn};
    return k;
}
