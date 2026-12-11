/* Banco: construye el núcleo, calienta, mide reps x pasos con getrusage y saca una línea JSON.
 * Uso: bin <a|b|c> N K pasos reps hilos semilla [calentamiento] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>
#include "common.h"

#ifndef LANG_NAME
#define LANG_NAME "c"
#endif
#ifndef VARIANT
#define VARIANT "opt"
#endif

static double tv(struct timeval t) { return t.tv_sec + t.tv_usec * 1e-6; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* función medida: callgrind cuenta instrucciones sólo dentro de ella (--toggle-collect) */
__attribute__((noinline)) void lenguaje_timed(Kern *k, int steps) { k->run(k->st, steps); }

int main(int argc, char **argv) {
    if (argc < 8) { fprintf(stderr, "uso: %s <a|b|c> N K pasos reps hilos semilla [calent]\n", argv[0]); return 2; }
    char kern = argv[1][0];
    int N = atoi(argv[2]), K = atoi(argv[3]), steps = atoi(argv[4]), reps = atoi(argv[5]), th = atoi(argv[6]);
    uint64_t seed = strtoull(argv[7], 0, 10);
    int warm = argc > 8 ? atoi(argv[8]) : 1;
    struct rusage r0, r1;
    getrusage(RUSAGE_SELF, &r0); double w0 = now();
    Kern k = kern == 'a' ? make_a(N, K, seed, th) : kern == 'b' ? make_b(N, K, seed, th) : make_c(N, K, seed, th);
    getrusage(RUSAGE_SELF, &r1); double w1 = now();
    if (warm > 0) k.run(k.st, warm);
    uint64_t syn0 = k.syn(k.st);
    printf("{\"lang\": \"%s\", \"variant\": \"%s\", \"kernel\": \"%c\", \"N\": %d, \"K\": %d, \"steps\": %d, \"threads\": %d, "
           "\"seed\": %llu, \"warmup\": %d, \"setup_user\": %.6f, \"setup_wall\": %.6f, \"reps\": [",
           LANG_NAME, VARIANT, kern, N, K, steps, th, (unsigned long long)seed, warm,
           tv(r1.ru_utime) - tv(r0.ru_utime), w1 - w0);
    for (int i = 0; i < reps; i++) {
        struct rusage a, b; uint64_t sy = k.syn(k.st);
        getrusage(RUSAGE_SELF, &a); double w = now();
        lenguaje_timed(&k, steps);
        double we = now(); getrusage(RUSAGE_SELF, &b);
        printf("%s{\"user\": %.6f, \"sys\": %.6f, \"wall\": %.6f, \"syn\": %llu}", i ? ", " : "",
               tv(b.ru_utime) - tv(a.ru_utime), tv(b.ru_stime) - tv(a.ru_stime), we - w,
               (unsigned long long)(k.syn(k.st) - sy));
    }
    Checksum c; memset(&c, 0, sizeof c);
    k.state(k.st, &c);
    struct rusage rf; getrusage(RUSAGE_SELF, &rf);
    printf("], \"checksum\": \"%016llx\", \"parts\": [", (unsigned long long)c.total);
    for (int i = 0; i < c.n; i++) printf("%s\"%016llx\"", i ? ", " : "", (unsigned long long)c.parts[i]);
    printf("], \"syn_total\": %llu, \"maxrss_kb\": %ld}\n", (unsigned long long)(k.syn(k.st) - syn0), rf.ru_maxrss);
    return 0;
}
