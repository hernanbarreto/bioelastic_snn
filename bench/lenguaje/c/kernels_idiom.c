/* C idiomático: arrays de structs, una asignación por fila y por lista de salida, vectores de
 * eventos que crecen con realloc, lazos fusionados, un solo hilo. Misma aritmética y mismo orden
 * de operaciones que la referencia. */
#include <math.h>
#include "setup.h"

typedef struct { uint32_t *d; size_t n, cap; } Vec;
static void push(Vec *v, uint32_t x) {
    if (v->n == v->cap) { v->cap = v->cap ? 2 * v->cap : 16; v->d = (uint32_t *)realloc(v->d, 4 * v->cap); if (!v->d) abort(); }
    v->d[v->n++] = x;
}

/* ============================================================================ núcleo a */
typedef struct { float v, u, thr, erate, bias, wpv, sst, I; int32_t refr; uint32_t cnt_e, cnt_b; } Neuron;
typedef struct { uint32_t pre; float w; } Synapse;
typedef struct { Synapse *syn; uint32_t n; } Row;
typedef struct { uint32_t post; Synapse *syn; } OutLink;
typedef struct { OutLink *links; uint32_t n; float pin, xin; } Input;
typedef struct { uint32_t post; float y; } ALink;

typedef struct {
    int N, Nin, Ka; uint32_t S; uint64_t seed, t, syn;
    Neuron *nrn; Row *rows; Input *in; ALink **apical;
    Vec ein, ev, evb, burst, bprev;
    uint32_t ne_prev; float pvsum;
} IA;

static void ia_run(void *p, int steps) {
    IA *s = (IA *)p;
    const int N = s->N;
    for (int st = 0; st < steps; st++) {
        const uint64_t t = s->t;
        const float fr_prev = (float)s->ne_prev / (float)N;
        s->ein.n = 0;
        for (int j = 0; j < s->Nin; j++) {
            Input *in = &s->in[j];
            int sp = unif32(hsh(s->seed, 1, t, j)) < in->pin;
            in->xin = in->xin * A_DP + (float)sp;
            if (sp) push(&s->ein, j);
        }
        for (int i = 0; i < N; i++) {
            Neuron *n = &s->nrn[i];
            n->u = (n->u * A_DA + (1.0f - A_DA) * A_C) - n->sst * fr_prev;
            n->I = n->bias;
        }
        for (size_t q = 0; q < s->ein.n; q++) {
            Input *in = &s->in[s->ein.d[q]];
            for (uint32_t x = 0; x < in->n; x++) s->nrn[in->links[x].post].I += in->links[x].syn->w;
            s->syn += in->n;
        }
        for (size_t q = 0; q < s->bprev.n; q++) {
            ALink *al = s->apical[s->bprev.d[q]];
            for (int x = 0; x < s->Ka; x++) s->nrn[al[x].post].u += al[x].y;
            s->syn += s->Ka;
        }
        const float pv = s->pvsum * (A_PV_GAIN / (float)N);
        s->ev.n = 0; s->evb.n = 0; s->burst.n = 0;
        for (int i = 0; i < N; i++) {
            Neuron *n = &s->nrn[i];
            n->thr *= A_DTH;
            int spk = 0;
            if (n->refr > 0) n->refr--;
            else {
                n->v = (n->v * A_DM + n->I) - n->wpv * pv;
                if (n->v >= 1.0f + n->thr) {
                    n->v = 0.0f; n->refr = A_REFR; n->thr += A_THR_INC; spk = 1;
                    float hh = 1.0f - n->erate / A_EMAX;
                    if (hh < 0.0f) hh = 0.0f;
                    float pb = 0.0f;
                    if (n->u > 0.0f) {
                        float x = (A_ALPHA * hh) * (n->u - A_C) + A_LPB;
                        pb = 0.5f + 0.5f * (x / (1.0f + fabsf(x)));
                    }
                    int b = pb > 0.0f && unif32(hsh(s->seed, 2, t, i)) < pb;
                    push(&s->ev, i); push(&s->evb, b);
                    if (b) push(&s->burst, i);
                    n->cnt_e++; n->cnt_b += b;
                }
            }
            n->erate = n->erate * A_DE + (float)spk * (1.0f - A_DE);
        }
        for (size_t q = 0; q < s->ev.n; q++) {
            Row *r = &s->rows[s->ev.d[q]];
            float d = s->evb.d[q] ? A_ETA * ((1.0f - A_PB) - A_LAM) : A_ETA * ((0.0f - A_PB) - A_LAM);
            for (uint32_t x = 0; x < r->n; x++) {
                Synapse *sy = &r->syn[x];
                sy->w = sy->w + d * s->in[sy->pre].xin;
                if (sy->w > A_WMAX) sy->w = A_WMAX;
                if (sy->w < -A_WMAX) sy->w = -A_WMAX;
            }
            s->syn += r->n;
        }
        float acc = 0.0f;
        for (int i = 0; i < N; i++) acc += s->nrn[i].erate;
        s->pvsum = acc;
        const float pvm = acc / (float)N, fr = (float)s->ev.n / (float)N;
        for (int i = 0; i < N; i++) {
            Neuron *n = &s->nrn[i];
            float err = n->erate - A_RHO;
            n->wpv = n->wpv + (A_ETA_PV * err) * pvm;
            if (n->wpv < 0.0f) n->wpv = 0.0f;
            n->bias = n->bias - A_ETA_IP * err;
            n->sst = n->sst + (A_ETA_S * fr) * (n->u - A_C);
        }
        Vec tmp = s->bprev; s->bprev = s->burst; s->burst = tmp;
        s->ne_prev = (uint32_t)s->ev.n;
        s->t++;
    }
}
static uint64_t ia_syn(void *p) { return ((IA *)p)->syn; }
static void ia_state(void *p, Checksum *c) {
    IA *s = (IA *)p; int N = s->N;
    float *f = (float *)xmalloc(4ull * (N > (int)s->S ? N : s->S));
#define FIELD(expr) for (int i = 0; i < N; i++) { Neuron *n = &s->nrn[i]; (void)n; memcpy(f + i, &(expr), 4); } cs_add(c, f, N, 4);
    FIELD(n->v) FIELD(n->u) FIELD(n->thr) FIELD(n->erate) FIELD(n->bias) FIELD(n->wpv) FIELD(n->sst)
    FIELD(n->refr) FIELD(n->cnt_e) FIELD(n->cnt_b)
#undef FIELD
    for (int j = 0; j < s->Nin; j++) f[j] = s->in[j].xin;
    cs_add(c, f, s->Nin, 4);
    uint32_t k = 0;
    for (int i = 0; i < N; i++) for (uint32_t x = 0; x < s->rows[i].n; x++) f[k++] = s->rows[i].syn[x].w;
    cs_add(c, f, s->S, 4);
    cs_add(c, &s->pvsum, 1, 4);
    free(f);
}
Kern make_a(int N, int K, uint64_t seed, int T) {
    (void)T;
    NetA g = build_a(N, K, seed);
    IA *s = (IA *)xcalloc(sizeof(IA));
    s->N = N; s->Nin = g.Nin; s->Ka = g.Ka; s->S = g.S; s->seed = seed;
    s->nrn = (Neuron *)xcalloc(sizeof(Neuron) * N);
    for (int i = 0; i < N; i++) { s->nrn[i].u = A_C; s->nrn[i].bias = A_BIAS0; s->nrn[i].wpv = 1.0f; }
    s->rows = (Row *)xmalloc(sizeof(Row) * N);
    for (int i = 0; i < N; i++) {
        Row *r = &s->rows[i]; r->n = g.row_ptr[i + 1] - g.row_ptr[i];
        r->syn = (Synapse *)xmalloc(sizeof(Synapse) * r->n);
        for (uint32_t x = 0; x < r->n; x++) { r->syn[x].pre = g.pre[g.row_ptr[i] + x]; r->syn[x].w = g.w[g.row_ptr[i] + x]; }
    }
    s->in = (Input *)xcalloc(sizeof(Input) * g.Nin);
    for (int j = 0; j < g.Nin; j++) {
        Input *in = &s->in[j]; in->pin = g.pin[j]; in->n = g.out_ptr[j + 1] - g.out_ptr[j];
        in->links = (OutLink *)xmalloc(sizeof(OutLink) * in->n);
        for (uint32_t x = 0; x < in->n; x++) {
            uint32_t pos = g.out_ptr[j] + x, sid = g.out_sid[pos], post = g.out_post[pos];
            in->links[x].post = post; in->links[x].syn = &s->rows[post].syn[sid - g.row_ptr[post]];
        }
    }
    s->apical = (ALink **)xmalloc(sizeof(ALink *) * N);
    for (int b = 0; b < N; b++) {
        s->apical[b] = (ALink *)xmalloc(sizeof(ALink) * g.Ka);
        for (int x = 0; x < g.Ka; x++) { s->apical[b][x].post = g.aout_post[(size_t)b * g.Ka + x]; s->apical[b][x].y = g.ya[(size_t)b * g.Ka + x]; }
    }
    free(g.row_ptr); free(g.pre); free(g.w); free(g.out_ptr); free(g.out_post); free(g.out_sid);
    free(g.aout_post); free(g.ya); free(g.pin);
    Kern k = {s, ia_run, ia_state, ia_syn};
    return k;
}

/* ============================================================================ núcleo b */
typedef struct { uint32_t col; float w, e; } BSyn;
typedef struct { float xpre, spk, I; } Pre;
typedef struct { int N; uint32_t S; uint32_t *row_ptr; BSyn *syn; Pre *pre; uint64_t seed, t, syn_n; } IB;

static void ib_run(void *p, int steps) {
    IB *s = (IB *)p;
    for (int st = 0; st < steps; st++) {
        const uint64_t t = s->t;
        for (int j = 0; j < s->N; j++) {
            s->pre[j].spk = unif32(hsh(s->seed, 11, t, j)) < B_PPRE ? 1.0f : 0.0f;
            s->pre[j].xpre = s->pre[j].xpre * B_DP + s->pre[j].spk;
        }
        const float etaM = B_ETA * (unif32(hsh(s->seed, 13, t, 0)) - 0.5f);
        for (int i = 0; i < s->N; i++) {
            const float pt = unif32(hsh(s->seed, 12, t, i)) - 0.5f;
            float acc = 0.0f;
            for (uint32_t x = s->row_ptr[i]; x < s->row_ptr[i + 1]; x++) {
                BSyn *y = &s->syn[x];
                y->e = y->e * B_DE + s->pre[y->col].xpre * pt;
                y->w = y->w + etaM * y->e;
                if (y->w > B_WMAX) y->w = B_WMAX;
                if (y->w < -B_WMAX) y->w = -B_WMAX;
                acc += y->w * s->pre[y->col].spk;
            }
            s->pre[i].I = acc;
        }
        s->syn_n += s->S;
        s->t++;
    }
}
static uint64_t ib_syn(void *p) { return ((IB *)p)->syn_n; }
static void ib_state(void *p, Checksum *c) {
    IB *s = (IB *)p;
    float *f = (float *)xmalloc(4ull * (s->S > (uint32_t)s->N ? s->S : (uint32_t)s->N));
    for (int j = 0; j < s->N; j++) f[j] = s->pre[j].xpre;
    cs_add(c, f, s->N, 4);
    for (uint32_t x = 0; x < s->S; x++) f[x] = s->syn[x].e;
    cs_add(c, f, s->S, 4);
    for (uint32_t x = 0; x < s->S; x++) f[x] = s->syn[x].w;
    cs_add(c, f, s->S, 4);
    for (int j = 0; j < s->N; j++) f[j] = s->pre[j].I;
    cs_add(c, f, s->N, 4);
    free(f);
}
Kern make_b(int N, int K, uint64_t seed, int T) {
    (void)T;
    NetB g = build_b(N, K, seed);
    IB *s = (IB *)xcalloc(sizeof(IB));
    s->N = N; s->S = g.S; s->row_ptr = g.row_ptr; s->seed = seed;
    s->syn = (BSyn *)xmalloc(sizeof(BSyn) * g.S);
    for (uint32_t x = 0; x < g.S; x++) { s->syn[x].col = g.col[x]; s->syn[x].w = g.w[x]; s->syn[x].e = 0.0f; }
    free(g.col); free(g.w);
    s->pre = (Pre *)xcalloc(sizeof(Pre) * N);
    Kern k = {s, ib_run, ib_state, ib_syn};
    return k;
}

/* ============================================================================ núcleo c */
typedef struct { int8_t val; uint8_t inv; int32_t t; } Entry;
typedef struct {
    int32_t fuente, edad, gusto, mcount;
    double E, liq1, liq2, cor1, cor2, C, gasto;
    Entry mem[C_NE];
    float obs[C_NOBS];
} Agent;
typedef struct { int32_t role, firma, payer, stock, sym, prev, sig; double unit; int32_t tab[2][4][4]; } Source;
typedef struct { int A; uint64_t seed, t, syn; Source src[C_KS]; int32_t ctx; double entrada, disipada; Agent *ag; } IC;

static int mkey(const IC *s, int f) { return f * 16 + s->src[f].prev * 4 + s->src[f].sym; }

static void ic_run(void *p, int steps) {
    IC *s = (IC *)p;
    const int Ks = C_KS;
    for (int st = 0; st < steps; st++) {
        const uint64_t t = s->t;
        int cnt[C_KS] = {0};
        for (int i = 0; i < s->A; i++) cnt[s->ag[i].fuente]++;
        for (int i = 0; i < s->A; i++) {
            Agent *a = &s->ag[i];
            int f = a->fuente;
            memset(a->obs, 0, sizeof a->obs);
            a->obs[f] = 1.0f; a->obs[Ks + s->src[f].sym] = 1.0f; a->obs[Ks + 4 + s->src[f].prev] = 1.0f;
            int v = a->mem[mkey(s, f)].val;
            if (v >= 0) a->obs[Ks + 8 + v] = 1.0f;
            for (int k = 0; k < Ks; k++) {
                a->obs[Ks + 12 + k] = (float)s->src[k].stock / 4.0f;
                int ot = cnt[k] - (k == f);
                a->obs[2 * Ks + 12 + k] = (float)(ot < 3 ? ot : 3) / 3.0f;
            }
            if (a->gusto >= 0) a->obs[3 * Ks + 12 + a->gusto] = 1.0f;
            a->obs[3 * Ks + 16 + s->ctx] = 1.0f;
            a->obs[3 * Ks + 18] = (float)a->E; a->obs[3 * Ks + 19] = (float)a->C;
            a->obs[3 * Ks + 20] = (float)a->liq1; a->obs[3 * Ks + 21] = (float)a->cor1;
        }
        for (int k = 0; k < Ks; k++) {
            Source *r = &s->src[k];
            r->sig = (r->role == 1 || r->role == 5) ? (int32_t)(hsh(s->seed, 25, t, k) % 4) : r->tab[s->ctx][r->prev][r->sym];
        }
        for (int i = 0; i < s->A; i++) {
            Agent *a = &s->ag[i];
            Entry *e = &a->mem[mkey(s, a->fuente)];
            if (e->val >= 0 && e->val != s->src[a->fuente].sig) e->inv = 1;
        }
        for (int i = 0; i < s->A; i++) {
            Agent *a = &s->ag[i];
            uint64_t hh = hsh(s->seed, 24, t, i);
            int act = (int)(hh % (Ks + 4)), resp = (int)((hh >> 16) & 3), spikes = (int)((hh >> 24) & 1023);
            a->gusto = -1;
            double g = 0.001;
            Source *r = &s->src[a->fuente];
            if (act >= 1 && act <= Ks) {
                if (act - 1 != a->fuente) { a->fuente = act - 1; g += 0.0008; }
            } else if (act == Ks + 1) {
                g += 0.0008;
                if (r->payer && r->stock > 0) {
                    r->stock--;
                    if (resp == r->sig) a->liq1 += r->unit; else s->disipada += r->unit;
                    if (r->role == 2) a->cor1 += 0.3;
                    a->gusto = r->firma;
                }
            } else if (act == Ks + 2) {
                g += 0.001;
                Entry *e = &a->mem[mkey(s, a->fuente)];
                if (e->val >= 0 || a->mcount < 48) {
                    if (e->val < 0) a->mcount++;
                    e->val = (int8_t)r->sig; e->t = (int32_t)t; e->inv = 0;
                }
            } else if (act == Ks + 3) {
                g += 0.006;
                for (int x = 0; x < C_NE; x++) {
                    Entry *e = &a->mem[x];
                    if (e->val >= 0 && (e->inv || e->t < (int64_t)t - 300)) { e->val = -1; e->inv = 0; a->mcount--; }
                }
            }
            g = g + (2.0e-5 * (double)spikes + 4.0e-8 * (double)(spikes * 137));
            g = g + 2.0e-5 * (double)a->mcount;
            a->gasto = g;
        }
        for (int k = 0; k < Ks; k++) { s->src[k].prev = s->src[k].sym; s->src[k].sym = s->src[k].sig; }
        for (int i = 0; i < s->A; i++) {
            Agent *a = &s->ag[i];
            double f1 = a->liq1 / 4.0, f2 = a->liq2 / 8.0;
            a->liq1 -= f1; a->liq2 += f1 - f2;
            double c1 = a->cor1 / 12.0, c2 = a->cor2 / 15.0;
            a->cor1 -= c1; a->cor2 += c1 - c2;
            a->E += f2; a->C += c2;
            Entry *e = &a->mem[mkey(s, a->fuente)];
            if (e->val >= 0) e->t = (int32_t)t;
            if (a->mcount > 0 && unif64(hsh(s->seed, 26, t, i)) < 0.05 * a->C) {
                uint64_t hs = hsh(s->seed, 27, t, i);
                Entry *x = &a->mem[hs % C_NE];
                if (x->val >= 0) x->val = (int8_t)((hs >> 32) & 3);
            }
            double rep = fmin(0.01 * a->C, a->C);
            double costo = a->gasto + rep * 0.02;
            double pagado = fmin(costo, a->E);
            a->E -= pagado;
            s->disipada += pagado;
            if (pagado >= costo - 1e-15) a->C -= rep;
            if (a->E > 1.0) { s->disipada += a->E - 1.0; a->E = 1.0; }
            a->edad++;
            if (a->E <= 0.0) {
                s->disipada += (a->E + a->liq1) + a->liq2;
                a->E = 0.6; a->liq1 = a->liq2 = a->cor1 = a->cor2 = a->C = 0.0;
                a->edad = 0; a->gusto = -1; a->mcount = 0;
                for (int x = 0; x < C_NE; x++) { a->mem[x].val = -1; a->mem[x].inv = 0; }
                a->fuente = (int32_t)(hsh(s->seed, 29, t, i) % Ks);
                s->entrada += 0.6;
            }
        }
        for (int k = 0; k < Ks; k++) {
            Source *r = &s->src[k];
            if (r->payer && r->stock < 4 && unif64(hsh(s->seed, 28, t, k)) < 0.08) { r->stock++; s->entrada += r->unit; }
        }
        if (t % 50 == 49) s->ctx = 1 - s->ctx;
        s->syn += s->A;
        s->t++;
    }
}
static uint64_t ic_syn(void *p) { return ((IC *)p)->syn; }
static void ic_state(void *p, Checksum *c) {
    IC *s = (IC *)p; int A = s->A;
    size_t big = (size_t)A * (C_NE > C_NOBS ? C_NE : C_NOBS);
    double *d = (double *)xmalloc(8 * big); int32_t *q = (int32_t *)d; int8_t *b = (int8_t *)d; float *f = (float *)d;
#define I32(expr) for (int i = 0; i < A; i++) { Agent *a = &s->ag[i]; (void)a; q[i] = (expr); } cs_add(c, q, A, 4);
#define F64(expr) for (int i = 0; i < A; i++) { Agent *a = &s->ag[i]; d[i] = (expr); } cs_add(c, d, A, 8);
    I32(a->fuente) F64(a->E) F64(a->liq1) F64(a->liq2) F64(a->cor1) F64(a->cor2) F64(a->C) I32(a->edad) I32(a->gusto)
    for (int i = 0; i < A; i++) for (int x = 0; x < C_NE; x++) b[(size_t)i * C_NE + x] = s->ag[i].mem[x].val;
    cs_add(c, b, (size_t)A * C_NE, 1);
    for (int i = 0; i < A; i++) for (int x = 0; x < C_NE; x++) q[(size_t)i * C_NE + x] = s->ag[i].mem[x].t;
    cs_add(c, q, (size_t)A * C_NE, 4);
    for (int i = 0; i < A; i++) for (int x = 0; x < C_NE; x++) b[(size_t)i * C_NE + x] = (int8_t)s->ag[i].mem[x].inv;
    cs_add(c, b, (size_t)A * C_NE, 1);
    I32(a->mcount)
    for (int i = 0; i < A; i++) memcpy(f + (size_t)i * C_NOBS, s->ag[i].obs, sizeof(float) * C_NOBS);
    cs_add(c, f, (size_t)A * C_NOBS, 4);
#undef I32
#undef F64
    int32_t v[C_KS];
    for (int k = 0; k < C_KS; k++) v[k] = s->src[k].stock;
    cs_add(c, v, C_KS, 4);
    for (int k = 0; k < C_KS; k++) v[k] = s->src[k].sym;
    cs_add(c, v, C_KS, 4);
    for (int k = 0; k < C_KS; k++) v[k] = s->src[k].prev;
    cs_add(c, v, C_KS, 4);
    double sc[2] = {s->disipada, s->entrada}; cs_add(c, sc, 2, 8);
    cs_add(c, &s->ctx, 1, 4);
    free(d);
}
Kern make_c(int A, int K, uint64_t seed, int T) {
    (void)K; (void)T;
    static const double unit[6] = {0.08, 0.0, 0.04, 0.0, 0.0, 0.0};
    IC *s = (IC *)xcalloc(sizeof(IC));
    s->A = A; s->seed = seed;
    double en = 0.0;
    for (int k = 0; k < C_KS; k++) {
        Source *r = &s->src[k];
        r->role = k % 6; r->firma = k % 4; r->payer = r->role < 3; r->unit = unit[r->role];
        for (int x = 0; x < 32; x++) r->tab[x / 16][(x / 4) % 4][x % 4] = (int32_t)(hsh(seed, 21, (uint64_t)k * 32 + x, 0) % 4);
        if (r->role != 3) memcpy(r->tab[1], r->tab[0], sizeof r->tab[0]);
        r->sym = (int32_t)(hsh(seed, 22, k, 0) % 4); r->prev = (int32_t)(hsh(seed, 23, k, 0) % 4);
        r->stock = r->payer ? 4 : 0;
        en += r->stock * r->unit;
    }
    s->entrada = en + A * 0.6;
    s->ag = (Agent *)xcalloc(sizeof(Agent) * A);
    for (int i = 0; i < A; i++) {
        Agent *a = &s->ag[i];
        a->fuente = (int32_t)(hsh(seed, 20, i, 0) % C_KS); a->E = 0.6; a->gusto = -1;
        for (int x = 0; x < C_NE; x++) a->mem[x].val = -1;
    }
    Kern k = {s, ic_run, ic_state, ic_syn};
    return k;
}
