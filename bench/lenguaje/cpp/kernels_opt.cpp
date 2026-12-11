// C++ optimizado: estructura de arrays en std::vector, punteros __restrict en los lazos calientes,
// sin asignaciones en el lazo, std::thread y std::barrier (C++20) persistentes por repetición.
// Cada hilo es dueño de un rango de neuronas postsinápticas: 1 y 2 hilos dan el mismo resultado.
#include <algorithm>
#include <barrier>
#include <cmath>
#include <thread>
#include "common.hpp"

namespace len {
namespace {

template <class F> void parallel(int T, int steps, F &&body) {
    if (T == 1) { body(0, steps, [] {}); return; }
    std::barrier bar(T);
    auto sync = [&bar] { bar.arrive_and_wait(); };
    std::vector<std::thread> th;
    for (int k = 1; k < T; k++) th.emplace_back([&, k] { body(k, steps, sync); });
    body(0, steps, sync);
    for (auto &t : th) t.join();
}

// ============================================================================ núcleo a
class KA final : public Kernel {
    NetA g;
    uint64_t seed, t = 0;
    int T;
    std::vector<float> v, u, thr, er, bias, wpv, sst, I, xin;
    std::vector<int32_t> refr;
    std::vector<uint32_t> cnt_e, cnt_b;
    std::vector<std::vector<uint32_t>> ein, ev, bcur, bprev;
    std::vector<std::vector<uint8_t>> evb;
    std::vector<uint32_t> nein, nev, nbcur, nbprev;
    std::vector<uint64_t> synk;
    std::vector<int> nlo;
    uint32_t ne_prev = 0;
    float pvsum = 0.0f, pvm = 0.0f, fr = 0.0f;

    template <class Sync> void body(int tid, int steps, Sync &&sync) {
        using namespace pa;
        const int N = g.N, Ka = g.Ka;
        const int lo = nlo[tid], hi = nlo[tid + 1];
        float *__restrict v_ = v.data(), *__restrict u_ = u.data(), *__restrict thr_ = thr.data(), *__restrict er_ = er.data();
        float *__restrict I_ = I.data(), *__restrict xin_ = xin.data(), *__restrict w = g.w.data();
        const float *__restrict pin = g.pin.data(), *__restrict ya = g.ya.data();
        const uint32_t *__restrict optr = g.out_ptr.data(), *__restrict opost = g.out_post.data(), *__restrict osid = g.out_sid.data();
        const uint32_t *__restrict rptr = g.row_ptr.data(), *__restrict pre = g.pre.data(), *__restrict aout = g.aout_post.data();
        const float pvg_n = PV_GAIN / float(N), cda = (1.0f - DA) * C, ode = 1.0f - DE;
        const float dpos = ETA * ((1.0f - PB) - LAM), dneg = ETA * ((0.0f - PB) - LAM);
        uint64_t syn = 0;
        auto range = [&](const uint32_t *arr, uint32_t a, uint32_t b) {
            if (T > 1) {
                if (tid > 0) a = uint32_t(std::lower_bound(arr + a, arr + b, uint32_t(lo)) - arr);
                if (tid < T - 1) b = uint32_t(std::lower_bound(arr + a, arr + b, uint32_t(hi)) - arr);
            }
            return std::pair{a, b};
        };
        for (int st = 0; st < steps; st++) {
            const uint64_t tt = t + st;
            const float fr_prev = float(ne_prev) / float(N);
            uint32_t *__restrict e_in = ein[tid].data(), n_in = 0;
            for (int j = lo; j < hi; j++) {
                const int sp = unif32(hsh(seed, 1, tt, j)) < pin[j];
                xin_[j] = xin_[j] * DP + float(sp);
                e_in[n_in] = j; n_in += sp;
            }
            nein[tid] = n_in;
            for (int i = lo; i < hi; i++) { u_[i] = (u_[i] * DA + cda) - sst[i] * fr_prev; I_[i] = bias[i]; }
            sync();
            for (int k = 0; k < T; k++)
                for (uint32_t q = 0; q < nein[k]; q++) {
                    const uint32_t j = ein[k][q];
                    auto [a, b] = range(opost, optr[j], optr[j + 1]);
                    for (uint32_t x = a; x < b; x++) I_[opost[x]] += w[osid[x]];
                    syn += b - a;
                }
            for (int k = 0; k < T; k++)
                for (uint32_t q = 0; q < nbprev[k]; q++) {
                    const uint32_t a0 = bprev[k][q] * Ka;
                    auto [a, b] = range(aout, a0, a0 + Ka);
                    for (uint32_t x = a; x < b; x++) u_[aout[x]] += ya[x];
                    syn += b - a;
                }
            const float pv = pvsum * pvg_n;
            uint32_t *__restrict evl = ev[tid].data(), *__restrict bl = bcur[tid].data(), ne = 0, nb = 0;
            uint8_t *__restrict eb = evb[tid].data();
            for (int i = lo; i < hi; i++) {
                float th = thr_[i] * DTH;
                int spk = 0;
                if (refr[i] > 0) refr[i]--;
                else {
                    float vv = (v_[i] * DM + I_[i]) - wpv[i] * pv;
                    if (vv >= 1.0f + th) {
                        vv = 0.0f; refr[i] = REFR; th += THR_INC; spk = 1;
                        float hh = 1.0f - er_[i] / EMAX;
                        if (hh < 0.0f) hh = 0.0f;
                        const float ui = u_[i];
                        float p = 0.0f;
                        if (ui > 0.0f) {
                            const float x = (ALPHA * hh) * (ui - C) + LPB;
                            p = 0.5f + 0.5f * (x / (1.0f + std::fabs(x)));
                        }
                        const int b = p > 0.0f && unif32(hsh(seed, 2, tt, i)) < p;
                        evl[ne] = i; eb[ne] = uint8_t(b); ne++;
                        if (b) bl[nb++] = i;
                        cnt_e[i]++; cnt_b[i] += b;
                    }
                    v_[i] = vv;
                }
                thr_[i] = th;
                er_[i] = er_[i] * DE + float(spk) * ode;
            }
            nev[tid] = ne; nbcur[tid] = nb;
            for (uint32_t q = 0; q < ne; q++) {
                const uint32_t i = evl[q];
                const float d = eb[q] ? dpos : dneg;
                const uint32_t a = rptr[i], b = rptr[i + 1];
                for (uint32_t x = a; x < b; x++) {
                    float nw = w[x] + d * xin_[pre[x]];
                    nw = nw > WMAX ? WMAX : nw;
                    nw = nw < -WMAX ? -WMAX : nw;
                    w[x] = nw;
                }
                syn += b - a;
            }
            sync();
            if (tid == 0) {
                float acc = 0.0f;
                for (int i = 0; i < N; i++) acc += er_[i];
                uint32_t tot = 0;
                for (int k = 0; k < T; k++) { tot += nev[k]; std::swap(bprev[k], bcur[k]); nbprev[k] = nbcur[k]; }
                pvsum = acc; pvm = acc / float(N); fr = float(tot) / float(N); ne_prev = tot;
            }
            sync();
            const float pm = pvm, ks = ETA_S * fr;
            for (int i = lo; i < hi; i++) {
                const float err = er_[i] - RHO;
                const float nw = wpv[i] + (ETA_PV * err) * pm;
                wpv[i] = nw < 0.0f ? 0.0f : nw;
                bias[i] = bias[i] - ETA_IP * err;
                sst[i] = sst[i] + ks * (u_[i] - C);
            }
        }
        synk[tid] += syn;
    }

public:
    KA(int N, int K, uint64_t seed_, int T_) : g(build_a(N, K, seed_)), seed(seed_), T(std::clamp(T_, 1, 8)) {
        v.assign(N, 0.0f); u.assign(N, pa::C); thr.assign(N, 0.0f); er.assign(N, 0.0f); bias.assign(N, pa::BIAS0);
        wpv.assign(N, 1.0f); sst.assign(N, 0.0f); I.assign(N, 0.0f); xin.assign(g.Nin, 0.0f);
        refr.assign(N, 0); cnt_e.assign(N, 0); cnt_b.assign(N, 0);
        nlo.resize(T + 1);
        for (int k = 0; k <= T; k++) nlo[k] = int(int64_t(N) * k / T);
        for (int k = 0; k < T; k++) {
            const size_t n = nlo[k + 1] - nlo[k];
            ein.emplace_back(n); ev.emplace_back(n); bcur.emplace_back(n); bprev.emplace_back(n); evb.emplace_back(n);
        }
        nein.assign(T, 0); nev.assign(T, 0); nbcur.assign(T, 0); nbprev.assign(T, 0); synk.assign(T, 0);
    }
    void run(int steps) override {
        parallel(T, steps, [this](int tid, int s, auto &&sync) { body(tid, s, sync); });
        t += steps;
    }
    uint64_t syn() const override { uint64_t x = 0; for (auto s : synk) x += s; return x; }
    void state(Checksum &c) const override {
        c.add(v); c.add(u); c.add(thr); c.add(er); c.add(bias); c.add(wpv); c.add(sst); c.add(refr);
        c.add(cnt_e); c.add(cnt_b); c.add(xin); c.add(g.w); c.add(&pvsum, 1);
    }
};

// ============================================================================ núcleo b
class KB final : public Kernel {
    NetB g;
    uint64_t seed, t = 0, synn = 0;
    int T;
    std::vector<float> e, xpre, spkf, pt, I;
    std::vector<int> rlo, plo;

    template <class Sync> void body(int tid, int steps, Sync &&sync) {
        using namespace pb;
        const uint32_t *__restrict rp = g.row_ptr.data(), *__restrict col = g.col.data();
        float *__restrict w = g.w.data(), *__restrict e_ = e.data(), *__restrict xp = xpre.data(), *__restrict sk = spkf.data();
        float *__restrict pt_ = pt.data(), *__restrict I_ = I.data();
        for (int st = 0; st < steps; st++) {
            const uint64_t tt = t + st;
            for (int j = plo[tid]; j < plo[tid + 1]; j++) {
                const float sp = unif32(hsh(seed, 11, tt, j)) < PPRE ? 1.0f : 0.0f;
                sk[j] = sp; xp[j] = xp[j] * DP + sp;
            }
            for (int i = rlo[tid]; i < rlo[tid + 1]; i++) pt_[i] = unif32(hsh(seed, 12, tt, i)) - 0.5f;
            const float etaM = ETA * (unif32(hsh(seed, 13, tt, 0)) - 0.5f);
            sync();
            for (int i = rlo[tid]; i < rlo[tid + 1]; i++) {
                const float pi = pt_[i];
                const uint32_t a = rp[i], b = rp[i + 1];
                for (uint32_t x = a; x < b; x++) {
                    const float en = e_[x] * DE + xp[col[x]] * pi;
                    e_[x] = en;
                    float wn = w[x] + etaM * en;
                    wn = wn > WMAX ? WMAX : wn;
                    wn = wn < -WMAX ? -WMAX : wn;
                    w[x] = wn;
                }
                float acc = 0.0f;
                for (uint32_t x = a; x < b; x++) acc += w[x] * sk[col[x]];
                I_[i] = acc;
            }
            sync();
        }
    }

public:
    KB(int N, int K, uint64_t seed_, int T_) : g(build_b(N, K, seed_)), seed(seed_), T(std::clamp(T_, 1, 8)) {
        e.assign(g.S, 0.0f); xpre.assign(N, 0.0f); spkf.assign(N, 0.0f); pt.assign(N, 0.0f); I.assign(N, 0.0f);
        rlo.resize(T + 1); plo.resize(T + 1);
        for (int k = 0; k <= T; k++) {
            const uint64_t target = uint64_t(g.S) * k / T;
            rlo[k] = k == T ? N : int(std::lower_bound(g.row_ptr.begin(), g.row_ptr.begin() + N, target) - g.row_ptr.begin());
            plo[k] = int(int64_t(N) * k / T);
        }
        rlo[0] = 0;
    }
    void run(int steps) override {
        parallel(T, steps, [this](int tid, int s, auto &&sync) { body(tid, s, sync); });
        t += steps; synn += uint64_t(steps) * g.S;
    }
    uint64_t syn() const override { return synn; }
    void state(Checksum &c) const override { c.add(xpre); c.add(e); c.add(g.w); c.add(I); }
};

// ============================================================================ núcleo c
class KC final : public Kernel {
    static constexpr int Ks = pc::KS, NE = pc::NE, NOBS = pc::NOBS;
    int A;
    uint64_t seed, t = 0, synn = 0;
    int32_t role[Ks], firma[Ks], payer[Ks], stock[Ks], sym[Ks], prev[Ks], sig[Ks], cnt[Ks], tab[Ks][2][4][4];
    double uk[Ks];
    int32_t ctx = 0;
    double entrada = 0.0, disipada = 0.0;
    std::vector<int32_t> fuente, edad, gusto, mt, mcount, key;
    std::vector<double> E, liq1, liq2, cor1, cor2, Cc, gasto;
    std::vector<int8_t> mval;
    std::vector<uint8_t> minv;
    std::vector<float> obs;

public:
    KC(int A_, uint64_t seed_) : A(A_), seed(seed_) {
        for (int k = 0; k < Ks; k++) {
            role[k] = k % 6; firma[k] = k % 4; payer[k] = role[k] < 3; uk[k] = pc::UNIT[role[k]];
            for (int x = 0; x < 32; x++) tab[k][x / 16][(x / 4) % 4][x % 4] = int32_t(hsh(seed, 21, uint64_t(k) * 32 + x, 0) % 4);
            if (role[k] != 3) std::memcpy(tab[k][1], tab[k][0], sizeof tab[k][0]);
            sym[k] = int32_t(hsh(seed, 22, k, 0) % 4); prev[k] = int32_t(hsh(seed, 23, k, 0) % 4);
            stock[k] = payer[k] ? 4 : 0;
        }
        double en = 0.0;
        for (int k = 0; k < Ks; k++) en += stock[k] * uk[k];
        entrada = en + A * 0.6;
        fuente.resize(A); edad.assign(A, 0); gusto.assign(A, -1); mcount.assign(A, 0); key.assign(A, 0);
        for (auto *d : {&E, &liq1, &liq2, &cor1, &cor2, &Cc, &gasto}) d->assign(A, 0.0);
        E.assign(A, 0.6);
        mval.assign(size_t(A) * NE, -1); mt.assign(size_t(A) * NE, 0); minv.assign(size_t(A) * NE, 0);
        obs.assign(size_t(A) * NOBS, 0.0f);
        for (int i = 0; i < A; i++) fuente[i] = int32_t(hsh(seed, 20, i, 0) % Ks);
    }
    void run(int steps) override {
        for (int st = 0; st < steps; st++) {
            std::fill(cnt, cnt + Ks, 0);
            for (int i = 0; i < A; i++) cnt[fuente[i]]++;
            for (int i = 0; i < A; i++) {
                float *__restrict o = obs.data() + size_t(i) * NOBS;
                const int f = fuente[i];
                std::fill(o, o + NOBS, 0.0f);
                o[f] = 1.0f; o[Ks + sym[f]] = 1.0f; o[Ks + 4 + prev[f]] = 1.0f;
                const int k0 = f * 16 + prev[f] * 4 + sym[f];
                key[i] = k0;
                const int v = mval[size_t(i) * NE + k0];
                if (v >= 0) o[Ks + 8 + v] = 1.0f;
                for (int k = 0; k < Ks; k++) {
                    o[Ks + 12 + k] = float(stock[k]) / 4.0f;
                    const int ot = std::min(cnt[k] - (k == f), 3);
                    o[2 * Ks + 12 + k] = float(ot) / 3.0f;
                }
                if (gusto[i] >= 0) o[3 * Ks + 12 + gusto[i]] = 1.0f;
                o[3 * Ks + 16 + ctx] = 1.0f;
                o[3 * Ks + 18] = float(E[i]); o[3 * Ks + 19] = float(Cc[i]);
                o[3 * Ks + 20] = float(liq1[i]); o[3 * Ks + 21] = float(cor1[i]);
            }
            for (int k = 0; k < Ks; k++)
                sig[k] = (role[k] == 1 || role[k] == 5) ? int32_t(hsh(seed, 25, t, k) % 4) : tab[k][ctx][prev[k]][sym[k]];
            for (int i = 0; i < A; i++) {
                const size_t x = size_t(i) * NE + key[i];
                if (mval[x] >= 0 && mval[x] != sig[fuente[i]]) minv[x] = 1;
            }
            for (int i = 0; i < A; i++) {
                const uint64_t hh = hsh(seed, 24, t, i);
                const int act = int(hh % (Ks + 4)), resp = int((hh >> 16) & 3), spikes = int((hh >> 24) & 1023);
                gusto[i] = -1;
                double g = 0.001;
                const int f = fuente[i];
                if (act >= 1 && act <= Ks) {
                    if (act - 1 != f) { fuente[i] = act - 1; g += 0.0008; }
                } else if (act == Ks + 1) {
                    g += 0.0008;
                    if (payer[f] && stock[f] > 0) {
                        stock[f]--;
                        if (resp == sig[f]) liq1[i] += uk[f]; else disipada += uk[f];
                        if (role[f] == 2) cor1[i] += 0.3;
                        gusto[i] = firma[f];
                    }
                } else if (act == Ks + 2) {
                    g += 0.001;
                    const size_t x = size_t(i) * NE + f * 16 + prev[f] * 4 + sym[f];
                    if (mval[x] >= 0 || mcount[i] < 48) {
                        if (mval[x] < 0) mcount[i]++;
                        mval[x] = int8_t(sig[f]); mt[x] = int32_t(t); minv[x] = 0;
                    }
                } else if (act == Ks + 3) {
                    g += 0.006;
                    const size_t b = size_t(i) * NE;
                    int rm = 0;
                    for (int x = 0; x < NE; x++)
                        if (mval[b + x] >= 0 && (minv[b + x] != 0 || mt[b + x] < int64_t(t) - 300)) { mval[b + x] = -1; minv[b + x] = 0; rm++; }
                    mcount[i] -= rm;
                }
                g = g + (2.0e-5 * double(spikes) + 4.0e-8 * double(spikes * 137));
                g = g + 2.0e-5 * double(mcount[i]);
                gasto[i] = g;
            }
            for (int k = 0; k < Ks; k++) { prev[k] = sym[k]; sym[k] = sig[k]; }
            for (int i = 0; i < A; i++) {
                const double f1 = liq1[i] / 4.0, f2 = liq2[i] / 8.0;
                liq1[i] = liq1[i] - f1; liq2[i] = liq2[i] + (f1 - f2);
                const double c1 = cor1[i] / 12.0, c2 = cor2[i] / 15.0;
                cor1[i] = cor1[i] - c1; cor2[i] = cor2[i] + (c1 - c2);
                double e = E[i] + f2, C = Cc[i] + c2;
                const int f = fuente[i];
                int8_t *mv = mval.data() + size_t(i) * NE;
                const int k0 = f * 16 + prev[f] * 4 + sym[f];
                if (mv[k0] >= 0) mt[size_t(i) * NE + k0] = int32_t(t);
                if (mcount[i] > 0 && unif64(hsh(seed, 26, t, i)) < 0.05 * C) {
                    const uint64_t hs = hsh(seed, 27, t, i);
                    const int slot = int(hs % NE);
                    if (mv[slot] >= 0) mv[slot] = int8_t((hs >> 32) & 3);
                }
                double rep = 0.01 * C; rep = C < rep ? C : rep;
                const double costo = gasto[i] + rep * 0.02;
                const double pagado = e < costo ? e : costo;
                e = e - pagado;
                if (pagado >= costo - 1e-15) C = C - rep;
                double exc = 0.0;
                if (e > 1.0) { exc = e - 1.0; e = 1.0; }
                edad[i]++;
                const bool dead = e <= 0.0;
                const double cont = dead ? (e + liq1[i]) + liq2[i] : 0.0;
                disipada += pagado; disipada += exc; disipada += cont;
                if (dead) {
                    e = 0.6; liq1[i] = liq2[i] = cor1[i] = cor2[i] = 0.0; C = 0.0;
                    edad[i] = 0; gusto[i] = -1; mcount[i] = 0;
                    std::fill(mv, mv + NE, int8_t(-1));
                    std::fill(minv.begin() + size_t(i) * NE, minv.begin() + size_t(i + 1) * NE, uint8_t(0));
                    fuente[i] = int32_t(hsh(seed, 29, t, i) % Ks);
                    entrada += 0.6;
                }
                E[i] = e; Cc[i] = C;
            }
            for (int k = 0; k < Ks; k++)
                if (payer[k] && stock[k] < 4 && unif64(hsh(seed, 28, t, k)) < 0.08) { stock[k]++; entrada += uk[k]; }
            if (t % 50 == 49) ctx = 1 - ctx;
            synn += A;
            t++;
        }
    }
    uint64_t syn() const override { return synn; }
    void state(Checksum &c) const override {
        c.add(fuente); c.add(E); c.add(liq1); c.add(liq2); c.add(cor1); c.add(cor2); c.add(Cc); c.add(edad); c.add(gusto);
        c.add(mval); c.add(mt); c.add(minv); c.add(mcount); c.add(obs);
        c.add(stock, Ks); c.add(sym, Ks); c.add(prev, Ks);
        const double sc[2] = {disipada, entrada};
        c.add(sc, 2); c.add(&ctx, 1);
    }
};

}  // namespace

std::unique_ptr<Kernel> make_a(int N, int K, uint64_t seed, int T) { return std::make_unique<KA>(N, K, seed, T); }
std::unique_ptr<Kernel> make_b(int N, int K, uint64_t seed, int T) { return std::make_unique<KB>(N, K, seed, T); }
std::unique_ptr<Kernel> make_c(int N, int, uint64_t seed, int) { return std::make_unique<KC>(N, seed); }

}  // namespace len
