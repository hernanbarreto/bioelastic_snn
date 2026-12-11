/* Núcleo de la red de piramidales de dos compartimentos (bioelastic.dendritas).
 *
 * Una imagen = T pasos de dt = 1 ms. Neuronas: integración y disparo con fuga en el soma
 * (compartimento basal) y un compartimento apical con fuga. La transmisión sináptica es por
 * eventos: sólo se recorren las columnas de las neuronas que dispararon en el paso.
 *
 *   evento   cruce de umbral del soma (spike aislado o primer spike de una ráfaga)
 *   ráfaga   evento que coincide con el apical despolarizado (meseta de Ca, Larkum 2013):
 *            p = 0 si u <= 0, si no p = sigmoide(alpha (u - c) + logit(pb))
 *   hacia adelante viajan eventos (sinapsis con depresión de corto plazo: la ráfaga pesa como
 *   un evento); hacia atrás viajan ráfagas (sinapsis con facilitación: sólo pasa la ráfaga).
 *   SST: el flujo de eventos de arriba excita interneuronas que inhiben el apical; su peso
 *   aprende a que la fracción de ráfagas promedie pb (cancela la parte predecible del
 *   feedback y la deriva que produce la curvatura de p(u)). Una componente tónica de la SST
 *   (abias, por neurona) lleva la fracción media de ráfagas de cada neurona a pb: sin ella, la
 *   parte media del error de arriba, con la compuerta de eventos, produce una deriva que se
 *   realimenta (la neurona que recibe LTP dispara más y recibe más LTP).
 *   PV: inhibición del soma proporcional a la actividad de la capa; peso por neurona con la
 *   regla de Vogels (homeostasis de tasa) más plasticidad intrínseca del umbral.
 *   Costo por spike (Denève & Machens): cada spike sube el umbral (adaptación) y resta
 *   lambda a la señal de plasticidad.
 *
 * Plasticidad (local): en cada evento postsináptico i, para toda sinapsis j
 *   dW_ij = eta * (B_i - pb - lambda) * xpre_j       B_i = 1 si el evento es ráfaga
 * (ráfaga con traza presináptica: LTP; spike aislado: LTD). xpre_j es la traza de
 * elegibilidad presináptica (spikes filtrados con tau_pre). Nada más entra en la regla.
 *
 * Capa de salida: el apical recibe la enseñanza, u = c + g (objetivo_i - tasa propia_i).
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int L;              /* capas con neuronas (ocultas + salida) */
    int T;              /* pasos por presentación */
    const int *n;       /* n[0..L]: n[0] = entrada */
    float **WT;         /* WT[l] (l=1..L): n[l-1] x n[l]   (fila = presináptica) */
    float **YT;         /* YT[l] (l=1..L-1): n[l+1] x n[l] feedback de ráfagas */
    float **ST;         /* ST[l] (l=1..L-1): n[l+1] x n[l] SST sobre el apical */
    float **bias;       /* bias[l]: n[l] corriente tónica del soma (plasticidad intrínseca) */
    float **wpv;        /* wpv[l]: n[l] peso PV -> soma */
    float **abias;      /* abias[l]: inhibición tónica (SST) del apical, homeostasis de ráfagas */
    /* estado (se reinicia en cada presentación salvo los pesos) */
    float **v, **u, **thr, **xpre, **erate;
    int **refr;
    /* salidas */
    float **cnt_e, **cnt_b;
    /* registro opcional (tests): rec_e[l][t*n+i], rec_b, rec_u, rec_x */
    float **rec_e, **rec_b, **rec_u, **rec_x;
    /* parámetros */
    float tau_m, tau_pre, tau_a, tau_e, tau_thr, thr_inc, refr_ms;
    float alpha, c, pb, lam, g, r_hi, r_lo, rate_in;
    const float *eta;   /* eta[l] */
    float eta_s, eta_pv, eta_ip, eta_y, decay;
    const float *rho;   /* tasa objetivo por capa (eventos / ms) */
    float pv_gain, e_max, g_soma, eta_a;
    int fb_learn;       /* 1: feedback Y aprende (Kolen-Pollack local) */
    int learn_from;     /* primera capa plástica (1 = todas; L = sólo salida: reservorio) */
    uint64_t rng[2];
} Net;

static inline uint64_t xs(uint64_t *s) {
    uint64_t a = s[0], b = s[1];
    s[0] = b; a ^= a << 23; a ^= a >> 17; a ^= b ^ (b >> 26); s[1] = a;
    return a + b;
}
static inline float unif(uint64_t *s) { return (float)((xs(s) >> 40) * (1.0 / 16777216.0)); }
static inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

#define MAXN 8192

/* x: entrada en [0,1] (n[0]); label: clase (<0: sin enseñanza); classes: neuronas de salida
 * agrupadas en bloques consecutivos de n[L]/classes; learn: 0/1. */
int run(Net *N, const float *x, int label, int classes, int learn) {
    const int L = N->L;
    static int ev[16][MAXN], ne[16];
    static unsigned char isb[16][MAXN];
    const float dm = expf(-1.0f / N->tau_m), dp = expf(-1.0f / N->tau_pre);
    const float da = expf(-1.0f / N->tau_a), de = expf(-1.0f / N->tau_e);
    const float dth = expf(-1.0f / N->tau_thr);
    const float lpb = logf(N->pb / (1.0f - N->pb));
    static float I[MAXN];
    if (L >= 16) return -1;
    for (int l = 0; l <= L; l++) {
        if (N->n[l] > MAXN) return -2;
        if (l > 0) {
            memset(N->v[l], 0, sizeof(float) * N->n[l]);
            memset(N->thr[l], 0, sizeof(float) * N->n[l]);
            memset(N->erate[l], 0, sizeof(float) * N->n[l]);
            memset(N->refr[l], 0, sizeof(int) * N->n[l]);
            memset(N->cnt_e[l], 0, sizeof(float) * N->n[l]);
            memset(N->cnt_b[l], 0, sizeof(float) * N->n[l]);
            for (int i = 0; i < N->n[l]; i++) N->u[l][i] = (l < L) ? N->c : N->c;
        }
        memset(N->xpre[l], 0, sizeof(float) * N->n[l]);
    }
    const int per = N->n[L] / classes;
    for (int t = 0; t < N->T; t++) {
        /* 1. entrada de Poisson */
        ne[0] = 0;
        for (int j = 0; j < N->n[0]; j++)
            if (x[j] > 0.f && unif(N->rng) < N->rate_in * x[j]) { ev[0][ne[0]++] = j; isb[0][j] = 0; }
        /* 2. de abajo hacia arriba: soma, eventos y ráfagas */
        for (int l = 1; l <= L; l++) {
            const int n = N->n[l], m = N->n[l - 1];
            float *WT = N->WT[l];
            for (int i = 0; i < n; i++) I[i] = N->bias[l][i];
            if (l == L && label >= 0 && N->g_soma != 0.f)   /* empuje somático del maestro */
                for (int i = 0; i < n; i++) {
                    float tgt = (i / per == label) ? N->r_hi : N->r_lo;
                    I[i] += N->g_soma * (tgt - N->erate[L][i]) / N->r_hi;
                }
            for (int q = 0; q < ne[l - 1]; q++) {           /* sinapsis por eventos */
                const float *w = WT + (size_t)ev[l - 1][q] * n;
                for (int i = 0; i < n; i++) I[i] += w[i];
            }
            float pv = 0.f;                                  /* PV: actividad de la capa */
            for (int i = 0; i < n; i++) pv += N->erate[l][i];
            pv *= N->pv_gain / n;
            ne[l] = 0;
            float *v = N->v[l], *u = N->u[l], *th = N->thr[l];
            for (int i = 0; i < n; i++) {
                th[i] *= dth;
                if (N->refr[l][i] > 0) { N->refr[l][i]--; continue; }
                v[i] = v[i] * dm + I[i] - N->wpv[l][i] * pv;
                if (v[i] >= 1.0f + th[i]) {
                    v[i] = 0.f; N->refr[l][i] = (int)N->refr_ms; th[i] += N->thr_inc;
                    float p = 0.f;
                    /* SST local (sinapsis facilitadoras desde la propia piramidal) deriva el
                       apical en proporción a la tasa propia: la ganancia apical cae a cero
                       cuando la neurona satura (sin esto, las saturadas aprenden sin fin). */
                    float h = (N->e_max > 0.f) ? 1.f - N->erate[l][i] / N->e_max : 1.f;
                    if (h < 0.f) h = 0.f;
                    if (u[i] > 0.f) p = sigm(N->alpha * h * (u[i] - N->c - N->abias[l][i]) + lpb);
                    unsigned char b = (p > 0.f && unif(N->rng) < p);
                    ev[l][ne[l]++] = i; isb[l][i] = b;
                    N->cnt_e[l][i] += 1.f; N->cnt_b[l][i] += b;
                }
            }
            (void)m;
        }
        /* 3. de arriba hacia abajo: apicales */
        {   /* salida: enseñanza local (objetivo menos la tasa propia) */
            const int n = N->n[L];
            for (int i = 0; i < n; i++) {
                if (label >= 0) {
                    float tgt = (i / per == label) ? N->r_hi : N->r_lo;
                    N->u[L][i] = N->c + N->g * (tgt - N->erate[L][i]) / N->r_hi;
                } else N->u[L][i] = N->c;
            }
        }
        for (int l = L - 1; l >= 1; l--) {
            const int n = N->n[l];
            float *u = N->u[l];
            for (int i = 0; i < n; i++) u[i] = u[i] * da + (1.f - da) * N->c;
            for (int q = 0; q < ne[l + 1]; q++) {
                const int k = ev[l + 1][q];
                const float *s = N->ST[l] + (size_t)k * n;
                for (int i = 0; i < n; i++) u[i] -= s[i];
                if (isb[l + 1][k]) {
                    const float *y = N->YT[l] + (size_t)k * n;
                    for (int i = 0; i < n; i++) u[i] += y[i];
                }
            }
        }
        /* 4. trazas presinápticas y tasas propias */
        for (int l = 0; l <= L; l++) {
            float *xp = N->xpre[l];
            for (int i = 0; i < N->n[l]; i++) xp[i] *= dp;
            for (int q = 0; q < ne[l]; q++) xp[ev[l][q]] += 1.f;
            if (l > 0) {
                float *er = N->erate[l];
                for (int i = 0; i < N->n[l]; i++) er[i] *= de;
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
        for (int l = N->learn_from; l <= L; l++) {
            const int n = N->n[l], m = N->n[l - 1];
            float *WT = N->WT[l];
            const float *xp = N->xpre[l - 1];
            /* la traza usada es la del paso (incluye el spike presináptico actual) */
            for (int q = 0; q < ne[l]; q++) {
                const int i = ev[l][q];
                const float d = N->eta[l] * ((isb[l][i] ? 1.f : 0.f) - N->pb - N->lam);
                for (int j = 0; j < m; j++) WT[(size_t)j * n + i] += d * xp[j];
                if (N->decay > 0.f)
                    for (int j = 0; j < m; j++) WT[(size_t)j * n + i] *= (1.f - N->decay);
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
        /* SST: regula la tasa de ráfagas. En cada evento de la piramidal i, la sinapsis
           SST(k) -> apical i cambia según si el evento fue ráfaga, por la traza del flujo de
           eventos de arriba que excita a la SST: dS_ik = eta_s (B_i - pb) x_k. En equilibrio
           la fracción de ráfagas promedio es pb (no hay deriva por la curvatura de p(u)).
           Feedback opcional Kolen-Pollack. */
        for (int l = 1; l <= L - 1; l++) {
            if (l < N->learn_from) continue;
            const int n = N->n[l], nu = N->n[l + 1];
            const float *xu = N->xpre[l + 1];
            for (int q = 0; q < ne[l]; q++) {
                const int i = ev[l][q];
                const float db = (isb[l][i] ? 1.f : 0.f) - N->pb;
                const float d = N->eta_s * db;
                for (int k = 0; k < nu; k++) N->ST[l][(size_t)k * n + i] += d * xu[k];
                N->abias[l][i] += N->eta_a * db;     /* componente tónica de la SST */
            }
            if (N->fb_learn) {
                for (int q = 0; q < ne[l + 1]; q++) {
                    const int k = ev[l + 1][q];
                    /* sinapsis de feedback k -> apical i: señal presináptica (ráfaga o no de k)
                       por traza postsináptica de i: el mismo producto que la sinapsis i -> k */
                    const float d = N->eta_y * ((isb[l + 1][k] ? 1.f : 0.f) - N->pb - N->lam);
                    float *y = N->YT[l] + (size_t)k * n;
                    const float *xp = N->xpre[l];
                    for (int i = 0; i < n; i++) y[i] = y[i] * (1.f - N->decay) + d * xp[i];
                }
            }
        }
    }
    return 0;
}

void seed(Net *N, uint64_t s) {
    N->rng[0] = s * 0x9E3779B97F4A7C15ULL + 1; N->rng[1] = (s + 7) * 0xBF58476D1CE4E5B9ULL + 3;
    for (int i = 0; i < 20; i++) xs(N->rng);
}
