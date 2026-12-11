/* Construcción canónica de la conectividad (idéntica a ref_numpy.py). Fuera de la medición. */
#ifndef LENGUAJE_SETUP_H
#define LENGUAJE_SETUP_H
#include <stdlib.h>
#include <string.h>
#include "common.h"

static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) abort(); return p; }
static void *xcalloc(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) abort(); return p; }

/* fan-in acotado: fila i con K/2 + h % (K/2 + 1) sinapsis */
static uint32_t *fanin_ptr(uint64_t seed, uint64_t stream, int N, int K) {
    uint32_t half = K / 2, *ptr = (uint32_t *)xmalloc(sizeof(uint32_t) * (N + 1));
    ptr[0] = 0;
    for (int i = 0; i < N; i++) ptr[i + 1] = ptr[i] + half + (uint32_t)(hsh(seed, stream, i, 0) % (half + 1));
    return ptr;
}

typedef struct {
    int N, Nin, K, Ka; uint32_t S;
    uint32_t *row_ptr, *pre; float *w;
    uint32_t *out_ptr, *out_post, *out_sid;
    uint32_t *aout_post; float *ya;
    float *pin;
} NetA;

static NetA build_a(int N, int K, uint64_t seed) {
    NetA a; a.N = N; a.Nin = N; a.K = K; a.Ka = K / 8 > 0 ? K / 8 : 1;
    a.row_ptr = fanin_ptr(seed, 5, N, K);
    uint32_t S = a.S = a.row_ptr[N];
    a.pre = (uint32_t *)xmalloc(4ull * S); a.w = (float *)xmalloc(4ull * S);
    const float w0 = 8.0f / (float)K;
    for (uint32_t s = 0; s < S; s++) {
        a.pre[s] = (uint32_t)(hsh(seed, 6, s, 0) % (uint64_t)a.Nin);
        a.w[s] = (unif32(hsh(seed, 3, s, 0)) - 0.25f) * w0;
    }
    a.out_ptr = (uint32_t *)xcalloc(4ull * (a.Nin + 1));
    for (uint32_t s = 0; s < S; s++) a.out_ptr[a.pre[s] + 1]++;
    for (int j = 0; j < a.Nin; j++) a.out_ptr[j + 1] += a.out_ptr[j];
    uint32_t *fill = (uint32_t *)xmalloc(4ull * a.Nin);
    memcpy(fill, a.out_ptr, 4ull * a.Nin);
    a.out_post = (uint32_t *)xmalloc(4ull * S); a.out_sid = (uint32_t *)xmalloc(4ull * S);
    for (int i = 0; i < N; i++)
        for (uint32_t s = a.row_ptr[i]; s < a.row_ptr[i + 1]; s++) {
            uint32_t p = fill[a.pre[s]]++;
            a.out_post[p] = (uint32_t)i; a.out_sid[p] = s;
        }
    free(fill);
    size_t na = (size_t)N * a.Ka;
    a.aout_post = (uint32_t *)xmalloc(4 * na); a.ya = (float *)xmalloc(4 * na);
    for (size_t x = 0; x < na; x++) {
        a.aout_post[x] = (uint32_t)(hsh(seed, 7, x, 0) % (uint64_t)N);
        a.ya[x] = (unif32(hsh(seed, 8, x, 0)) - 0.5f) * 0.5f;
    }
    for (int b = 0; b < N; b++) {   /* orden estable por post dentro de cada presináptica */
        uint32_t *p = a.aout_post + (size_t)b * a.Ka; float *y = a.ya + (size_t)b * a.Ka;
        for (int i = 1; i < a.Ka; i++) {
            uint32_t kp = p[i]; float ky = y[i]; int j = i - 1;
            while (j >= 0 && p[j] > kp) { p[j + 1] = p[j]; y[j + 1] = y[j]; j--; }
            p[j + 1] = kp; y[j + 1] = ky;
        }
    }
    a.pin = (float *)xmalloc(4ull * a.Nin);
    for (int j = 0; j < a.Nin; j++) a.pin[j] = A_RATE_IN * unif32(hsh(seed, 4, j, 0));
    return a;
}

typedef struct { int N; uint32_t S; uint32_t *row_ptr, *col; float *w; } NetB;

static NetB build_b(int N, int K, uint64_t seed) {
    NetB b; b.N = N;
    b.row_ptr = fanin_ptr(seed, 15, N, K);
    b.S = b.row_ptr[N];
    b.col = (uint32_t *)xmalloc(4ull * b.S); b.w = (float *)xmalloc(4ull * b.S);
    for (uint32_t s = 0; s < b.S; s++) {
        b.col[s] = (uint32_t)(hsh(seed, 16, s, 0) % (uint64_t)N);
        b.w[s] = (unif32(hsh(seed, 17, s, 0)) - 0.5f) * 0.125f;
    }
    return b;
}
#endif
