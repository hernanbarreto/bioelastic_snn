// Común a las versiones en C++: hash por contador, checksum, construcción canónica, interfaz.
#pragma once
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace len {

constexpr uint64_t GOLD = 0x9E3779B97F4A7C15ULL;
inline uint64_t mix64(uint64_t z) {
    z += GOLD;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
inline uint64_t hsh(uint64_t seed, uint64_t stream, uint64_t a, uint64_t b) {
    return mix64(mix64(mix64(seed ^ (stream * GOLD)) ^ a) ^ b);
}
inline float unif32(uint64_t x) { return static_cast<float>(x >> 40) * (1.0f / 16777216.0f); }
inline double unif64(uint64_t x) { return static_cast<double>(x >> 11) * 0x1p-53; }

struct Checksum {
    uint64_t total = 0;
    std::vector<uint64_t> parts;
    template <class T> void add(const T *p, size_t n) {
        static_assert(sizeof(T) == 1 || sizeof(T) == 4 || sizeof(T) == 8);
        uint64_t s = 0;
        for (size_t i = 0; i < n; i++) {
            uint64_t bits = 0;
            if constexpr (sizeof(T) == 8) { uint64_t x; std::memcpy(&x, p + i, 8); bits = x; }
            else if constexpr (sizeof(T) == 4) { uint32_t x; std::memcpy(&x, p + i, 4); bits = x; }
            else { uint8_t x; std::memcpy(&x, p + i, 1); bits = x; }
            s += (bits ^ (uint64_t(i) * GOLD)) * (2 * uint64_t(i) + 1);
        }
        parts.push_back(s);
        total = mix64(total ^ s);
    }
    template <class T> void add(const std::vector<T> &v) { add(v.data(), v.size()); }
};

struct Kernel {
    virtual ~Kernel() = default;
    virtual void run(int steps) = 0;
    virtual void state(Checksum &c) const = 0;
    virtual uint64_t syn() const = 0;
};
std::unique_ptr<Kernel> make_a(int N, int K, uint64_t seed, int threads);
std::unique_ptr<Kernel> make_b(int N, int K, uint64_t seed, int threads);
std::unique_ptr<Kernel> make_c(int N, int K, uint64_t seed, int threads);

namespace pa {  // núcleo a
constexpr float DM = 0.9375f, DP = 0.875f, DA = 0.875f, DE = 0.96875f, DTH = 0.984375f;
constexpr float THR_INC = 0.0625f, ALPHA = 1.0f, C = 2.0f, PB = 0.25f, LAM = 0.0f, LPB = -1.0f;
constexpr float EMAX = 0.125f, RATE_IN = 0.0625f, ETA = 0.00390625f, ETA_PV = 0.0078125f;
constexpr float ETA_IP = 0.0001220703125f, ETA_S = 0.0009765625f, RHO = 0.03125f, PV_GAIN = 1.0f;
constexpr float WMAX = 1.0f, BIAS0 = 0.015625f;
constexpr int REFR = 2;
}  // namespace pa
namespace pb {  // núcleo b
constexpr float DP = 0.875f, DE = 0.9375f, PPRE = 0.03125f, ETA = 0.0009765625f, WMAX = 1.0f;
}
namespace pc {  // núcleo c
constexpr int KS = 16, NE = 256, NOBS = 70;
constexpr double UNIT[6] = {0.08, 0.0, 0.04, 0.0, 0.0, 0.0};
}

inline std::vector<uint32_t> fanin_ptr(uint64_t seed, uint64_t stream, int N, int K) {
    const uint32_t half = K / 2;
    std::vector<uint32_t> ptr(N + 1, 0);
    for (int i = 0; i < N; i++) ptr[i + 1] = ptr[i] + half + uint32_t(hsh(seed, stream, i, 0) % (half + 1));
    return ptr;
}

struct NetA {
    int N, Nin, K, Ka;
    uint32_t S;
    std::vector<uint32_t> row_ptr, pre, out_ptr, out_post, out_sid, aout_post;
    std::vector<float> w, ya, pin;
};
inline NetA build_a(int N, int K, uint64_t seed) {
    NetA a;
    a.N = N; a.Nin = N; a.K = K; a.Ka = K / 8 > 0 ? K / 8 : 1;
    a.row_ptr = fanin_ptr(seed, 5, N, K);
    const uint32_t S = a.S = a.row_ptr[N];
    a.pre.resize(S); a.w.resize(S);
    const float w0 = 8.0f / float(K);
    for (uint32_t s = 0; s < S; s++) {
        a.pre[s] = uint32_t(hsh(seed, 6, s, 0) % uint64_t(a.Nin));
        a.w[s] = (unif32(hsh(seed, 3, s, 0)) - 0.25f) * w0;
    }
    a.out_ptr.assign(a.Nin + 1, 0);
    for (uint32_t s = 0; s < S; s++) a.out_ptr[a.pre[s] + 1]++;
    for (int j = 0; j < a.Nin; j++) a.out_ptr[j + 1] += a.out_ptr[j];
    std::vector<uint32_t> fill(a.out_ptr.begin(), a.out_ptr.end() - 1);
    a.out_post.resize(S); a.out_sid.resize(S);
    for (int i = 0; i < N; i++)
        for (uint32_t s = a.row_ptr[i]; s < a.row_ptr[i + 1]; s++) {
            const uint32_t p = fill[a.pre[s]]++;
            a.out_post[p] = uint32_t(i); a.out_sid[p] = s;
        }
    const size_t na = size_t(N) * a.Ka;
    a.aout_post.resize(na); a.ya.resize(na);
    for (size_t x = 0; x < na; x++) {
        a.aout_post[x] = uint32_t(hsh(seed, 7, x, 0) % uint64_t(N));
        a.ya[x] = (unif32(hsh(seed, 8, x, 0)) - 0.5f) * 0.5f;
    }
    for (int b = 0; b < N; b++) {  // inserción estable por post
        uint32_t *p = a.aout_post.data() + size_t(b) * a.Ka;
        float *y = a.ya.data() + size_t(b) * a.Ka;
        for (int i = 1; i < a.Ka; i++) {
            const uint32_t kp = p[i]; const float ky = y[i]; int j = i - 1;
            while (j >= 0 && p[j] > kp) { p[j + 1] = p[j]; y[j + 1] = y[j]; j--; }
            p[j + 1] = kp; y[j + 1] = ky;
        }
    }
    a.pin.resize(a.Nin);
    for (int j = 0; j < a.Nin; j++) a.pin[j] = pa::RATE_IN * unif32(hsh(seed, 4, j, 0));
    return a;
}

struct NetB {
    int N;
    uint32_t S;
    std::vector<uint32_t> row_ptr, col;
    std::vector<float> w;
};
inline NetB build_b(int N, int K, uint64_t seed) {
    NetB b;
    b.N = N;
    b.row_ptr = fanin_ptr(seed, 15, N, K);
    b.S = b.row_ptr[N];
    b.col.resize(b.S); b.w.resize(b.S);
    for (uint32_t s = 0; s < b.S; s++) {
        b.col[s] = uint32_t(hsh(seed, 16, s, 0) % uint64_t(N));
        b.w[s] = (unif32(hsh(seed, 17, s, 0)) - 0.5f) * 0.125f;
    }
    return b;
}

}  // namespace len
