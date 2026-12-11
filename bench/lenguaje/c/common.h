/* Común a las versiones en C (y compilable como C++): hash por contador, checksum, banco. */
#ifndef LENGUAJE_COMMON_H
#define LENGUAJE_COMMON_H
#include <stdint.h>
#include <stddef.h>

#define GOLD 0x9E3779B97F4A7C15ULL

static inline uint64_t mix64(uint64_t z) {
    z += GOLD;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint64_t hsh(uint64_t seed, uint64_t stream, uint64_t a, uint64_t b) {
    return mix64(mix64(mix64(seed ^ (stream * GOLD)) ^ a) ^ b);
}
static inline float unif32(uint64_t x) { return (float)(x >> 40) * (1.0f / 16777216.0f); }
static inline double unif64(uint64_t x) { return (double)(x >> 11) * 0x1p-53; }

/* checksum: suma posicional de bits por array, combinada con mix64 */
typedef struct { uint64_t total; int n; uint64_t parts[32]; } Checksum;
static inline void cs_add(Checksum *c, const void *p, size_t n, int size) {
    uint64_t s = 0;
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) {
        uint64_t bits;
        if (size == 8) { uint64_t x; __builtin_memcpy(&x, b + 8 * i, 8); bits = x; }
        else if (size == 4) { uint32_t x; __builtin_memcpy(&x, b + 4 * i, 4); bits = x; }
        else bits = b[i];
        s += (bits ^ ((uint64_t)i * GOLD)) * (2 * (uint64_t)i + 1);
    }
    c->parts[c->n++] = s;
    c->total = mix64(c->total ^ s);
}

typedef struct {
    void *st;
    void (*run)(void *st, int steps);
    void (*state)(void *st, Checksum *c);
    uint64_t (*syn)(void *st);
} Kern;

#ifdef __cplusplus
extern "C" {
#endif
Kern make_a(int N, int K, uint64_t seed, int threads);
Kern make_b(int N, int K, uint64_t seed, int threads);
Kern make_c(int N, int K, uint64_t seed, int threads);
#ifdef __cplusplus
}
#endif

/* parámetros del núcleo a (todas las constantes son exactas en binario) */
#define A_DM 0.9375f
#define A_DP 0.875f
#define A_DA 0.875f
#define A_DE 0.96875f
#define A_DTH 0.984375f
#define A_THR_INC 0.0625f
#define A_REFR 2
#define A_ALPHA 1.0f
#define A_C 2.0f
#define A_PB 0.25f
#define A_LAM 0.0f
#define A_LPB (-1.0f)
#define A_EMAX 0.125f
#define A_RATE_IN 0.0625f
#define A_ETA 0.00390625f
#define A_ETA_PV 0.0078125f
#define A_ETA_IP 0.0001220703125f
#define A_ETA_S 0.0009765625f
#define A_RHO 0.03125f
#define A_PV_GAIN 1.0f
#define A_WMAX 1.0f
#define A_BIAS0 0.015625f
/* núcleo b */
#define B_DP 0.875f
#define B_DE 0.9375f
#define B_PPRE 0.03125f
#define B_ETA 0.0009765625f
#define B_WMAX 1.0f
/* núcleo c */
#define C_KS 16
#define C_NE 256
#define C_NOBS 70
#endif
