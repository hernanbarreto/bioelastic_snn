// Banco C++: mismo protocolo y misma salida JSON que c/harness.c.
#include <sys/resource.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include "common.hpp"

#ifndef LANG_NAME
#define LANG_NAME "cpp"
#endif
#ifndef VARIANT
#define VARIANT "opt"
#endif

using namespace len;

static double tv(timeval t) { return t.tv_sec + t.tv_usec * 1e-6; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

extern "C" __attribute__((noinline)) void lenguaje_timed(Kernel *k, int steps) { k->run(steps); }

int main(int argc, char **argv) {
    if (argc < 8) { std::fprintf(stderr, "uso: %s <a|b|c> N K pasos reps hilos semilla [calent]\n", argv[0]); return 2; }
    const char kern = argv[1][0];
    const int N = std::atoi(argv[2]), K = std::atoi(argv[3]), steps = std::atoi(argv[4]), reps = std::atoi(argv[5]),
              th = std::atoi(argv[6]);
    const uint64_t seed = std::strtoull(argv[7], nullptr, 10);
    const int warm = argc > 8 ? std::atoi(argv[8]) : 1;
    rusage r0{}, r1{};
    getrusage(RUSAGE_SELF, &r0);
    const double w0 = now();
    auto k = kern == 'a' ? make_a(N, K, seed, th) : kern == 'b' ? make_b(N, K, seed, th) : make_c(N, K, seed, th);
    getrusage(RUSAGE_SELF, &r1);
    const double w1 = now();
    if (warm > 0) k->run(warm);
    const uint64_t syn0 = k->syn();
    std::printf("{\"lang\": \"%s\", \"variant\": \"%s\", \"kernel\": \"%c\", \"N\": %d, \"K\": %d, \"steps\": %d, \"threads\": %d, "
                "\"seed\": %llu, \"warmup\": %d, \"setup_user\": %.6f, \"setup_wall\": %.6f, \"reps\": [",
                LANG_NAME, VARIANT, kern, N, K, steps, th, (unsigned long long)seed, warm, tv(r1.ru_utime) - tv(r0.ru_utime), w1 - w0);
    for (int i = 0; i < reps; i++) {
        rusage a{}, b{};
        const uint64_t sy = k->syn();
        getrusage(RUSAGE_SELF, &a);
        const double w = now();
        lenguaje_timed(k.get(), steps);
        const double we = now();
        getrusage(RUSAGE_SELF, &b);
        std::printf("%s{\"user\": %.6f, \"sys\": %.6f, \"wall\": %.6f, \"syn\": %llu}", i ? ", " : "", tv(b.ru_utime) - tv(a.ru_utime),
                    tv(b.ru_stime) - tv(a.ru_stime), we - w, (unsigned long long)(k->syn() - sy));
    }
    Checksum c;
    k->state(c);
    rusage rf{};
    getrusage(RUSAGE_SELF, &rf);
    std::printf("], \"checksum\": \"%016llx\", \"parts\": [", (unsigned long long)c.total);
    for (size_t i = 0; i < c.parts.size(); i++) std::printf("%s\"%016llx\"", i ? ", " : "", (unsigned long long)c.parts[i]);
    std::printf("], \"syn_total\": %llu, \"maxrss_kb\": %ld}\n", (unsigned long long)(k->syn() - syn0), rf.ru_maxrss);
    return 0;
}
