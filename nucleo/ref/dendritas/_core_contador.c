/* DERIVADO de _core.c por nucleo/sync.py (azar por contador). No editar a mano. */
/* Núcleo de la red de piramidales de dos compartimentos (bioelastic.dendritas).
 *
 * Una imagen = T pasos de dt = 1 ms. Neuronas: integración y disparo con fuga en el soma
 * (compartimento basal) y un compartimento apical con fuga. La transmisión sináptica es por
 * eventos: sólo se recorren las columnas de las neuronas que dispararon en el paso.
 *
 * Poblaciones (Payeur et al. 2021): cada unidad es un ensamble de m[l] neuronas con las
 * mismas conexiones y ruido de membrana independiente. Los pesos son por unidad; cada spike
 * presináptico entra con peso w / m[l-1] (el ensamble transmite su tasa media) y la regla
 * suma las contribuciones de las neuronas del ensamble divididas por m[l] (promedio).
 * Con m = 1 es una red de neuronas sueltas.
 *
 *   Meseta graduada (graded = K): el tamaño de la ráfaga es K p redondeado al azar (0..K spikes
 *   extra), en lugar de una ráfaga sí/no; la regla y el feedback usan ese tamaño en [0, 1].
 *   gnorm: el apical se divide por su desvío propio (control de ganancia local por neurona).
 *
 *   evento   cruce de umbral del soma (spike aislado o primer spike de una ráfaga)
 *   ráfaga   evento que coincide con el apical despolarizado (meseta de Ca, Larkum 2013):
 *            p = 0 si u <= 0, si no p = sigmoide(alpha h (u - c - a) + logit(pb))
 *   Demultiplexado por plasticidad de corto plazo, en su límite ideal: hacia adelante viajan
 *   eventos (sinapsis depresivas: la ráfaga pesa como un evento); hacia atrás, ráfagas
 *   (sinapsis facilitadoras: sólo pasa la ráfaga) y eventos hacia la SST.
 *   SST: el flujo de eventos de arriba excita interneuronas que inhiben el apical; su peso
 *   aprende a que la fracción de ráfagas promedie pb (cancela la parte predecible del
 *   feedback y la deriva que produce la curvatura de p(u)). Una componente tónica de la SST
 *   (a, por neurona) lleva la fracción media de ráfagas de cada neurona a pb: sin ella, la
 *   parte media del error de arriba, con la compuerta de eventos, produce una deriva que se
 *   realimenta (la neurona que recibe LTP dispara más y recibe más LTP).
 *   h = 1 - tasa propia / e_max: SST local con sinapsis facilitadoras desde la propia
 *   piramidal; deriva el apical cuando la neurona satura (sin esto las saturadas aprenden
 *   sin fin y la regla no resuelve paridad).
 *   PV: inhibición del soma proporcional a la actividad de la capa; peso por neurona con la
 *   regla de Vogels (homeostasis de tasa) más plasticidad intrínseca del umbral.
 *   Costo por spike (Denève & Machens): cada spike sube el umbral (adaptación) y resta
 *   lambda a la señal de plasticidad.
 *
 * Plasticidad (local): en cada evento postsináptico i (unidad v), para toda unidad
 * presináptica u:   dW_uv += eta (B_i - pb - lambda) xbar_u / m[l]
 * con B_i = 1 si el evento es ráfaga y xbar_u la traza presináptica media del ensamble u
 * (traza de elegibilidad: spikes filtrados con tau_pre). Nada más entra en la regla.
 *
 * Capa de salida: el apical recibe la enseñanza, u = c + g (objetivo_i - tasa propia_i), y el
 * soma un empuje g_soma (objetivo_i - tasa propia_i) (Urbanczik y Senn 2014).
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int L;              /* capas con neuronas (ocultas + salida) */
    int T;              /* pasos por presentación */
    const int *n;       /* n[0..L]: neuronas por capa (n[0] = entrada) */
    const int *m;       /* m[0..L]: neuronas por unidad (m[0] = 1) */
    float **WT;         /* WT[l] (l=1..L): U[l-1] x U[l]  (U = n / m, fila = presináptica) */
    float **YT;         /* YT[l] (l=1..L-1): U[l+1] x U[l] feedback de ráfagas */
    float **ST;         /* ST[l] (l=1..L-1): U[l+1] x U[l] SST sobre el apical */
    float **bias;       /* bias[l]: n[l] corriente tónica del soma (plasticidad intrínseca) */
    float **wpv;        /* wpv[l]: n[l] peso PV -> soma */
    float **abias;      /* abias[l]: n[l] inhibición tónica (SST) del apical */
    float **v, **u, **thr, **xpre, **erate;
    int **refr;
    float **cnt_e, **cnt_b;
    float **rec_e, **rec_b, **rec_u, **rec_x;
    float tau_m, tau_pre, tau_a, tau_e, tau_thr, thr_inc, refr_ms;
    float alpha, c, pb, lam, g, r_hi, r_lo, rate_in;
    const float *eta;
    float eta_s, eta_pv, eta_ip;
    const float *rho;
    float pv_gain, e_max, g_soma, eta_a, noise;
    int graded;         /* 0: ráfaga sí/no; K > 0: meseta graduada, 0..K spikes extra */
    int gnorm;          /* 1: el apical se divide por su desvío propio (ganancia por neurona) */
    float eta_v;
    float **avar;
    int stp;            /* 1: demultiplexado ideal por STD/STF; 0: sin plasticidad de corto plazo */
    int learn_from;
    uint64_t rng[2];
    /* conectividad local: la leen sólo el núcleo Rust y net.py (aquí, para conservar el orden) */
    void **mask, **cout_ptr, **cout_idx, **cin_ptr, **cin_idx;
    int direct;         /* 1: el apical de cada oculta recibe las ráfagas de la salida (YT[l]: U[L] x U[l]) */
    float **LM;         /* LM[l]: n[l] x lg[l], inhibición lateral (<= 0) dentro del grupo de i */
    int *lg;            /* tamaño de grupo por capa (0 o NULL: sin inhibición lateral) */
    float eta_lat, rho_lat;
} Net;

static inline uint64_t xs(uint64_t *s) {
    uint64_t a = s[0], b = s[1];
    s[0] = b; a ^= a << 23; a ^= a >> 17; a ^= b ^ (b >> 26); s[1] = a;
    return a + b;
}
static inline float unif(uint64_t *s) { return (float)((xs(s) >> 40) * (1.0 / 16777216.0)); }
static inline float gauss(uint64_t *s) {   /* aproximación de Irwin-Hall (suma de 4) */
    return (unif(s) + unif(s) + unif(s) + unif(s) - 2.0f) * 1.7320508f;
}
static inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

/* ---- azar por contador (agregado por nucleo/sync.py; ver nucleo/src/lib.rs, mod philox) ----
 * Philox4x32-10 (Random123). clave = rng[0]; contador = (índice, paso, flujo | capa << 8,
 * presentación); rng[1] cuenta las presentaciones. */
static inline void philox4x32_10(uint32_t c[4], uint32_t k0, uint32_t k1) {
    for (int r = 0; r < 10; r++) {
        if (r > 0) { k0 += 0x9E3779B9u; k1 += 0xBB67AE85u; }
        uint64_t p0 = (uint64_t)0xD2511F53u * c[0], p1 = (uint64_t)0xCD9E8D57u * c[2];
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c[1] ^ k0, n2 = (uint32_t)(p0 >> 32) ^ c[3] ^ k1;
        c[0] = n0; c[1] = (uint32_t)p1; c[2] = n2; c[3] = (uint32_t)p0;
    }
}
static inline void ctr_bloque(const Net *N, int t, uint32_t flujo, int i, uint32_t c[4]) {
    c[0] = (uint32_t)i; c[1] = (uint32_t)t; c[2] = flujo; c[3] = (uint32_t)N->rng[1];
    philox4x32_10(c, (uint32_t)N->rng[0], (uint32_t)(N->rng[0] >> 32) ^ (uint32_t)(N->rng[1] >> 32));
}
static inline float ctr_u01(uint32_t w) { return (float)(w >> 8) * (1.0f / 16777216.0f); }
static inline float ctr_unif(const Net *N, int t, uint32_t flujo, int i) {
    uint32_t c[4]; ctr_bloque(N, t, flujo, i, c); return ctr_u01(c[0]);
}
static inline float ctr_gauss(const Net *N, int t, uint32_t flujo, int i) {
    uint32_t c[4]; ctr_bloque(N, t, flujo, i, c);
    return (ctr_u01(c[0]) + ctr_u01(c[1]) + ctr_u01(c[2]) + ctr_u01(c[3]) - 2.0f) * 1.7320508f;
}
#define CTR_ENTRADA 1u
/* entrada de Poisson: la entrada j usa la palabra j % 4 del bloque j / 4; el último bloque se
 * guarda (función pura de clave, presentación, paso y bloque: el caché no cambia resultados) */
static inline float ctr_entrada(const Net *N, int t, int j) {
    static uint64_t c0 = ~0ULL, c1 = ~0ULL; static int ct = -1, cb = -1; static uint32_t cw[4];
    const int b = j >> 2;
    if (ct != t || cb != b || c0 != N->rng[0] || c1 != N->rng[1]) {
        ctr_bloque(N, t, CTR_ENTRADA, b, cw); ct = t; cb = b; c0 = N->rng[0]; c1 = N->rng[1];
    }
    return ctr_u01(cw[j & 3]);
}
#define CTR_RAFAGA(l) (2u | ((uint32_t)(l) << 8))
#define CTR_RUIDO(l) (3u | ((uint32_t)(l) << 8))


#define MAXN 8192
#define MAXL 16

int run(Net *N, const float *x, int label, int classes, int learn) {
    const int L = N->L;
    static int ev[MAXL][MAXN], ne[MAXL];
    static float isb[MAXL][MAXN];   /* tamaño de la ráfaga en [0, 1] (binaria: 0 o 1) */
    static float Iu[MAXN], Au[MAXN], xb[MAXL][MAXN], Li[MAXN];
    const float dm = expf(-1.0f / N->tau_m), dp = expf(-1.0f / N->tau_pre);
    const float da = expf(-1.0f / N->tau_a), de = expf(-1.0f / N->tau_e);
    const float dth = expf(-1.0f / N->tau_thr);
    const float lpb = logf(N->pb / (1.0f - N->pb));
    const float Kx = N->graded > 0 ? (float)N->graded : 1.f;   /* spikes extra de una ráfaga plena */
    if (L >= MAXL) return -1;
    for (int l = 0; l <= L; l++) {
        if (N->n[l] > MAXN) return -2;
        if (l > 0) {
            memset(N->v[l], 0, sizeof(float) * N->n[l]);
            memset(N->thr[l], 0, sizeof(float) * N->n[l]);
            memset(N->erate[l], 0, sizeof(float) * N->n[l]);
            memset(N->refr[l], 0, sizeof(int) * N->n[l]);
            memset(N->cnt_e[l], 0, sizeof(float) * N->n[l]);
            memset(N->cnt_b[l], 0, sizeof(float) * N->n[l]);
            for (int i = 0; i < N->n[l]; i++) N->u[l][i] = N->c;
        }
        memset(N->xpre[l], 0, sizeof(float) * N->n[l]);
    }
    const int per = N->n[L] / classes;     /* neuronas de salida por clase */
    for (int t = 0; t < N->T; t++) {
        /* 1. entrada de Poisson */
        ne[0] = 0;
        for (int j = 0; j < N->n[0]; j++)
            if (x[j] > 0.f && ctr_entrada(N, t, j) < N->rate_in * x[j]) { ev[0][ne[0]++] = j; isb[0][j] = 0; }
        /* 2. de abajo hacia arriba: soma, eventos y ráfagas */
        for (int l = 1; l <= L; l++) {
            const int n = N->n[l], ml = N->m[l], U = n / ml, mp = N->m[l - 1];
            const float *WT = N->WT[l];
            const float inv = 1.0f / mp;
            memset(Iu, 0, sizeof(float) * U);
            for (int q = 0; q < ne[l - 1]; q++) {           /* sinapsis por eventos */
                const float *w = WT + (size_t)(ev[l - 1][q] / mp) * U;
                /* sin STD la ráfaga entra como sus 2 spikes */
                const float k = N->stp ? 1.f : 1.f + Kx * isb[l - 1][ev[l - 1][q]];
                for (int v = 0; v < U; v++) Iu[v] += k * w[v];
            }
            float pv = 0.f;                                  /* PV: actividad de la capa */
            for (int i = 0; i < n; i++) pv += N->erate[l][i];
            pv *= N->pv_gain / n;
            /* inhibición lateral: eventos del paso anterior de la propia capa, dentro del grupo */
            const int g = (N->lg && l < L) ? N->lg[l] : 0;
            if (g > 0) {
                memset(Li, 0, sizeof(float) * n);
                if (t > 0)
                    for (int q = 0; q < ne[l]; q++) {
                        const int j = ev[l][q], base = (j / g) * g, b = j % g;
                        for (int i = base; i < base + g; i++)
                            if (i != j) Li[i] += N->LM[l][(size_t)i * g + b];
                    }
            }
            ne[l] = 0;
            float *vm = N->v[l], *u = N->u[l], *th = N->thr[l];
            for (int i = 0; i < n; i++) {
                th[i] *= dth;
                if (N->refr[l][i] > 0) { N->refr[l][i]--; continue; }
                float I = N->bias[l][i] + Iu[i / ml] * inv - N->wpv[l][i] * pv;
                if (g > 0) I += Li[i];
                if (l == L && label >= 0 && N->g_soma != 0.f) {   /* empuje del maestro */
                    float tgt = (i / per == label) ? N->r_hi : N->r_lo;
                    I += N->g_soma * (tgt - N->erate[L][i]) / N->r_hi;
                }
                if (N->noise > 0.f) I += N->noise * ctr_gauss(N, t, CTR_RUIDO(l), i);
                vm[i] = vm[i] * dm + I;
                if (vm[i] >= 1.0f + th[i]) {
                    vm[i] = 0.f; N->refr[l][i] = (int)N->refr_ms; th[i] += N->thr_inc;
                    float h = (N->e_max > 0.f) ? 1.f - N->erate[l][i] / N->e_max : 1.f;
                    if (h < 0.f) h = 0.f;
                    float p = 0.f;
                    if (u[i] > 0.f) {
                        float z = u[i] - N->c - N->abias[l][i];
                        if (N->gnorm && l < L) {        /* ganancia apical normalizada */
                            N->avar[l][i] += N->eta_v * (z * z - N->avar[l][i]);
                            z /= sqrtf(N->avar[l][i] + 1e-3f);
                        }
                        p = sigm(N->alpha * h * z + lpb);
                    }
                    float b;
                    if (N->graded > 0) {             /* meseta graduada: K spikes extra a lo sumo */
                        float kp = N->graded * p, f = floorf(kp);
                        b = (f + (ctr_unif(N, t, CTR_RAFAGA(l), i) < kp - f ? 1.f : 0.f)) / N->graded;
                    } else b = (p > 0.f && ctr_unif(N, t, CTR_RAFAGA(l), i) < p) ? 1.f : 0.f;
                    ev[l][ne[l]++] = i; isb[l][i] = b;
                    N->cnt_e[l][i] += 1.f; N->cnt_b[l][i] += b;
                }
            }
        }
        /* 3. de arriba hacia abajo: apicales */
        {
            const int n = N->n[L];
            for (int i = 0; i < n; i++) {
                if (label >= 0) {
                    float tgt = (i / per == label) ? N->r_hi : N->r_lo;
                    N->u[L][i] = N->c + N->g * (tgt - N->erate[L][i]) / N->r_hi;
                } else N->u[L][i] = N->c;
            }
        }
        for (int l = L - 1; l >= 1; l--) {
            const int src = N->direct ? L : l + 1;
            const int n = N->n[l], ml = N->m[l], U = n / ml, mu = N->m[src];
            const float inv = 1.0f / mu;
            memset(Au, 0, sizeof(float) * U);
            for (int q = 0; q < ne[src]; q++) {
                const int k = ev[src][q], w = k / mu;
                const float *s = N->ST[l] + (size_t)w * U;
                for (int v = 0; v < U; v++) Au[v] -= s[v];
                /* con STF sólo pasa la ráfaga; sin STP pasan todos los spikes (ráfaga = 2) */
                const float kb = N->stp ? isb[src][k] : 1.f + Kx * isb[src][k];
                if (kb > 0.f) {
                    const float *y = N->YT[l] + (size_t)w * U;
                    for (int v = 0; v < U; v++) Au[v] += kb * y[v];
                }
            }
            float *u = N->u[l];
            for (int i = 0; i < n; i++) u[i] = u[i] * da + (1.f - da) * N->c + Au[i / ml] * inv;
        }
        /* 4. trazas presinápticas (y su media por ensamble) y tasas propias */
        for (int l = 0; l <= L; l++) {
            float *xp = N->xpre[l];
            const int n = N->n[l], ml = N->m[l], U = n / ml;
            for (int i = 0; i < n; i++) xp[i] *= dp;
            for (int q = 0; q < ne[l]; q++) xp[ev[l][q]] += 1.f;
            if (ml == 1) memcpy(xb[l], xp, sizeof(float) * n);
            else {
                memset(xb[l], 0, sizeof(float) * U);
                for (int i = 0; i < n; i++) xb[l][i / ml] += xp[i];
                for (int v = 0; v < U; v++) xb[l][v] /= ml;
            }
            if (l > 0) {
                float *er = N->erate[l];
                for (int i = 0; i < n; i++) er[i] *= de;
                for (int q = 0; q < ne[l]; q++) er[ev[l][q]] += 1.f - de;
            }
        }
        /* registro (tests) */
        for (int l = 0; l <= L; l++) {
            const int n = N->n[l];
            if (N->rec_e && N->rec_e[l]) {
                float *re = N->rec_e[l] + (size_t)t * n, *rb = N->rec_b[l] + (size_t)t * n;
                memset(re, 0, sizeof(float) * n); memset(rb, 0, sizeof(float) * n);
                for (int q = 0; q < ne[l]; q++) { re[ev[l][q]] = 1.f; rb[ev[l][q]] = isb[l][ev[l][q]]; }
            }
            if (N->rec_x && N->rec_x[l]) memcpy(N->rec_x[l] + (size_t)t * n, N->xpre[l], sizeof(float) * n);
            if (l > 0 && N->rec_u && N->rec_u[l]) memcpy(N->rec_u[l] + (size_t)t * n, N->u[l], sizeof(float) * n);
        }
        if (!learn) continue;
        /* 5. plasticidad: sólo señales locales de cada sinapsis */
        /* inhibición lateral anti-hebbiana (Földiák): acotada a <= 0 */
        if (N->eta_lat != 0.f && N->lg)
            for (int l = N->learn_from < 1 ? 1 : N->learn_from; l < L; l++) {
                const int g = N->lg[l];
                if (g <= 0) continue;
                for (int q = 0; q < ne[l]; q++) {
                    const int i = ev[l][q], base = (i / g) * g;
                    for (int b = 0; b < g; b++) {
                        const int j = base + b;
                        if (j == i) continue;
                        const float w = N->LM[l][(size_t)i * g + b] - N->eta_lat * (N->xpre[l][j] - N->rho_lat);
                        N->LM[l][(size_t)i * g + b] = w < 0.f ? w : 0.f;
                    }
                }
            }
        for (int l = N->learn_from; l <= L; l++) {
            const int n = N->n[l], ml = N->m[l], U = n / ml, Up = N->n[l - 1] / N->m[l - 1];
            float *WT = N->WT[l];
            const float *xp = xb[l - 1];
            for (int q = 0; q < ne[l]; q++) {
                const int i = ev[l][q], v = i / ml;
                const float d = N->eta[l] * (isb[l][i] - N->pb - N->lam) / ml;
                for (int j = 0; j < Up; j++) WT[(size_t)j * U + v] += d * xp[j];
            }
            /* homeostasis: Vogels (PV) e intrínseca, hacia la tasa objetivo */
            float pv = 0.f;
            for (int i = 0; i < n; i++) pv += N->erate[l][i];
            pv /= n;
            for (int i = 0; i < n; i++) {
                float err = N->erate[l][i] - N->rho[l];
                N->wpv[l][i] += N->eta_pv * err * pv;
                if (N->wpv[l][i] < 0.f) N->wpv[l][i] = 0.f;
                N->bias[l][i] -= N->eta_ip * err;
            }
        }
        /* SST (fásica por unidad y tónica por neurona) */
        for (int l = 1; l <= L - 1; l++) {
            if (l < N->learn_from) continue;
            const int n = N->n[l], ml = N->m[l], U = n / ml;
            const int src = N->direct ? L : l + 1;
            const int Uu = N->n[src] / N->m[src];
            const float *xu = xb[src];
            for (int q = 0; q < ne[l]; q++) {
                const int i = ev[l][q], v = i / ml;
                const float db = isb[l][i] - N->pb;
                const float d = N->eta_s * db / ml;
                for (int k = 0; k < Uu; k++) N->ST[l][(size_t)k * U + v] += d * xu[k];
                N->abias[l][i] += N->eta_a * db;
            }
        }
    }
    N->rng[1]++;   /* una presentación más (azar por contador) */
    return 0;
}

void seed(Net *N, uint64_t s) { N->rng[0] = s; N->rng[1] = 0; }
