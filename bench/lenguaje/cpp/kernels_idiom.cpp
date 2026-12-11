// C++ idiomático: structs en std::vector, vector de vectores por fila y por lista de salida,
// referencias, range-for, push_back en vectores de eventos que se limpian en cada paso, un hilo.
#include <algorithm>
#include <array>
#include <cmath>
#include "common.hpp"

namespace len {
namespace {

// ============================================================================ núcleo a
struct Neuron { float v = 0, u = pa::C, thr = 0, erate = 0, bias = pa::BIAS0, wpv = 1, sst = 0, I = 0; int32_t refr = 0; uint32_t cnt_e = 0, cnt_b = 0; };
struct Synapse { uint32_t pre; float w; };
struct OutLink { uint32_t post; uint32_t idx; };  // idx: posición dentro de la fila de post
struct Input { std::vector<OutLink> out; float pin = 0, xin = 0; };
struct ALink { uint32_t post; float y; };

class IA final : public Kernel {
    int N, Ka;
    uint64_t seed, t = 0, synn = 0;
    std::vector<Neuron> nrn;
    std::vector<std::vector<Synapse>> rows;
    std::vector<Input> in;
    std::vector<std::vector<ALink>> apical;
    std::vector<uint32_t> ein, ev, burst, bprev;
    std::vector<bool> evb;
    uint32_t ne_prev = 0;
    float pvsum = 0.0f;

public:
    IA(int N_, int K, uint64_t seed_) : N(N_), seed(seed_) {
        NetA g = build_a(N_, K, seed_);
        Ka = g.Ka;
        nrn.resize(N);
        rows.resize(N);
        for (int i = 0; i < N; i++)
            for (uint32_t s = g.row_ptr[i]; s < g.row_ptr[i + 1]; s++) rows[i].push_back({g.pre[s], g.w[s]});
        in.resize(g.Nin);
        for (int j = 0; j < g.Nin; j++) {
            in[j].pin = g.pin[j];
            for (uint32_t p = g.out_ptr[j]; p < g.out_ptr[j + 1]; p++) {
                const uint32_t post = g.out_post[p];
                in[j].out.push_back({post, g.out_sid[p] - g.row_ptr[post]});
            }
        }
        apical.resize(N);
        for (int b = 0; b < N; b++)
            for (int x = 0; x < Ka; x++) apical[b].push_back({g.aout_post[size_t(b) * Ka + x], g.ya[size_t(b) * Ka + x]});
    }
    void run(int steps) override {
        using namespace pa;
        for (int st = 0; st < steps; st++) {
            const float fr_prev = float(ne_prev) / float(N);
            ein.clear();
            for (size_t j = 0; j < in.size(); j++) {
                auto &x = in[j];
                const bool sp = unif32(hsh(seed, 1, t, j)) < x.pin;
                x.xin = x.xin * DP + float(sp);
                if (sp) ein.push_back(uint32_t(j));
            }
            for (auto &n : nrn) { n.u = (n.u * DA + (1.0f - DA) * C) - n.sst * fr_prev; n.I = n.bias; }
            for (auto j : ein) {
                for (const auto &l : in[j].out) nrn[l.post].I += rows[l.post][l.idx].w;
                synn += in[j].out.size();
            }
            for (auto b : bprev) {
                for (const auto &l : apical[b]) nrn[l.post].u += l.y;
                synn += apical[b].size();
            }
            const float pv = pvsum * (PV_GAIN / float(N));
            ev.clear(); evb.clear(); burst.clear();
            for (int i = 0; i < N; i++) {
                auto &n = nrn[i];
                n.thr *= DTH;
                bool spk = false;
                if (n.refr > 0) n.refr--;
                else {
                    n.v = (n.v * DM + n.I) - n.wpv * pv;
                    if (n.v >= 1.0f + n.thr) {
                        n.v = 0.0f; n.refr = REFR; n.thr += THR_INC; spk = true;
                        const float hh = std::max(1.0f - n.erate / EMAX, 0.0f);
                        float p = 0.0f;
                        if (n.u > 0.0f) {
                            const float x = (ALPHA * hh) * (n.u - C) + LPB;
                            p = 0.5f + 0.5f * (x / (1.0f + std::fabs(x)));
                        }
                        const bool b = p > 0.0f && unif32(hsh(seed, 2, t, i)) < p;
                        ev.push_back(i); evb.push_back(b);
                        if (b) burst.push_back(i);
                        n.cnt_e++; n.cnt_b += b;
                    }
                }
                n.erate = n.erate * DE + float(spk) * (1.0f - DE);
            }
            for (size_t q = 0; q < ev.size(); q++) {
                const float d = evb[q] ? ETA * ((1.0f - PB) - LAM) : ETA * ((0.0f - PB) - LAM);
                for (auto &s : rows[ev[q]]) s.w = std::clamp(s.w + d * in[s.pre].xin, -WMAX, WMAX);
                synn += rows[ev[q]].size();
            }
            float acc = 0.0f;
            for (const auto &n : nrn) acc += n.erate;
            pvsum = acc;
            const float pvm = acc / float(N), fr = float(ev.size()) / float(N);
            for (auto &n : nrn) {
                const float err = n.erate - RHO;
                n.wpv = std::max(n.wpv + (ETA_PV * err) * pvm, 0.0f);
                n.bias = n.bias - ETA_IP * err;
                n.sst = n.sst + (ETA_S * fr) * (n.u - C);
            }
            std::swap(bprev, burst);
            ne_prev = uint32_t(ev.size());
            t++;
        }
    }
    uint64_t syn() const override { return synn; }
    void state(Checksum &c) const override {
        auto field = [&](auto get) {
            using T = decltype(get(nrn[0]));
            std::vector<T> f;
            for (const auto &n : nrn) f.push_back(get(n));
            c.add(f);
        };
        field([](const Neuron &n) { return n.v; }); field([](const Neuron &n) { return n.u; });
        field([](const Neuron &n) { return n.thr; }); field([](const Neuron &n) { return n.erate; });
        field([](const Neuron &n) { return n.bias; }); field([](const Neuron &n) { return n.wpv; });
        field([](const Neuron &n) { return n.sst; }); field([](const Neuron &n) { return n.refr; });
        field([](const Neuron &n) { return n.cnt_e; }); field([](const Neuron &n) { return n.cnt_b; });
        std::vector<float> f;
        for (const auto &x : in) f.push_back(x.xin);
        c.add(f);
        f.clear();
        for (const auto &r : rows) for (const auto &s : r) f.push_back(s.w);
        c.add(f);
        c.add(&pvsum, 1);
    }
};

// ============================================================================ núcleo b
struct BSyn { uint32_t col; float w, e = 0.0f; };
struct Pre { float xpre = 0, spk = 0, I = 0; };

class IB final : public Kernel {
    std::vector<std::vector<BSyn>> rows;
    std::vector<Pre> pre;
    uint64_t seed, t = 0, synn = 0, S;

public:
    IB(int N, int K, uint64_t seed_) : seed(seed_) {
        NetB g = build_b(N, K, seed_);
        S = g.S;
        rows.resize(N); pre.resize(N);
        for (int i = 0; i < N; i++)
            for (uint32_t s = g.row_ptr[i]; s < g.row_ptr[i + 1]; s++) rows[i].push_back({g.col[s], g.w[s]});
    }
    void run(int steps) override {
        using namespace pb;
        for (int st = 0; st < steps; st++) {
            for (size_t j = 0; j < pre.size(); j++) {
                pre[j].spk = unif32(hsh(seed, 11, t, j)) < PPRE ? 1.0f : 0.0f;
                pre[j].xpre = pre[j].xpre * DP + pre[j].spk;
            }
            const float etaM = ETA * (unif32(hsh(seed, 13, t, 0)) - 0.5f);
            for (size_t i = 0; i < rows.size(); i++) {
                const float pt = unif32(hsh(seed, 12, t, i)) - 0.5f;
                float acc = 0.0f;
                for (auto &s : rows[i]) {
                    s.e = s.e * DE + pre[s.col].xpre * pt;
                    s.w = std::clamp(s.w + etaM * s.e, -WMAX, WMAX);
                    acc += s.w * pre[s.col].spk;
                }
                pre[i].I = acc;
            }
            synn += S;
            t++;
        }
    }
    uint64_t syn() const override { return synn; }
    void state(Checksum &c) const override {
        std::vector<float> f;
        for (const auto &p : pre) f.push_back(p.xpre);
        c.add(f); f.clear();
        for (const auto &r : rows) for (const auto &s : r) f.push_back(s.e);
        c.add(f); f.clear();
        for (const auto &r : rows) for (const auto &s : r) f.push_back(s.w);
        c.add(f); f.clear();
        for (const auto &p : pre) f.push_back(p.I);
        c.add(f);
    }
};

// ============================================================================ núcleo c
struct Entry { int8_t val = -1; uint8_t inv = 0; int32_t t = 0; };
struct Agent {
    int32_t fuente = 0, edad = 0, gusto = -1, mcount = 0;
    double E = 0.6, liq1 = 0, liq2 = 0, cor1 = 0, cor2 = 0, C = 0, gasto = 0;
    std::array<Entry, pc::NE> mem{};
    std::array<float, pc::NOBS> obs{};
};
struct Source { int32_t role, firma, stock, sym, prev, sig; bool payer; double unit; int32_t tab[2][4][4]; };

class IC final : public Kernel {
    static constexpr int Ks = pc::KS;
    uint64_t seed, t = 0, synn = 0;
    std::array<Source, Ks> src{};
    std::vector<Agent> ag;
    int32_t ctx = 0;
    double entrada = 0.0, disipada = 0.0;
    int key(int f) const { return f * 16 + src[f].prev * 4 + src[f].sym; }

public:
    IC(int A, uint64_t seed_) : seed(seed_), ag(A) {
        double en = 0.0;
        for (int k = 0; k < Ks; k++) {
            auto &r = src[k];
            r.role = k % 6; r.firma = k % 4; r.payer = r.role < 3; r.unit = pc::UNIT[r.role];
            for (int x = 0; x < 32; x++) r.tab[x / 16][(x / 4) % 4][x % 4] = int32_t(hsh(seed, 21, uint64_t(k) * 32 + x, 0) % 4);
            if (r.role != 3) std::memcpy(r.tab[1], r.tab[0], sizeof r.tab[0]);
            r.sym = int32_t(hsh(seed, 22, k, 0) % 4); r.prev = int32_t(hsh(seed, 23, k, 0) % 4);
            r.stock = r.payer ? 4 : 0;
            en += r.stock * r.unit;
        }
        entrada = en + A * 0.6;
        for (size_t i = 0; i < ag.size(); i++) ag[i].fuente = int32_t(hsh(seed, 20, i, 0) % Ks);
    }
    void run(int steps) override {
        for (int st = 0; st < steps; st++) {
            std::array<int, Ks> cnt{};
            for (const auto &a : ag) cnt[a.fuente]++;
            for (auto &a : ag) {
                const int f = a.fuente;
                a.obs.fill(0.0f);
                a.obs[f] = 1.0f; a.obs[Ks + src[f].sym] = 1.0f; a.obs[Ks + 4 + src[f].prev] = 1.0f;
                const int v = a.mem[key(f)].val;
                if (v >= 0) a.obs[Ks + 8 + v] = 1.0f;
                for (int k = 0; k < Ks; k++) {
                    a.obs[Ks + 12 + k] = float(src[k].stock) / 4.0f;
                    a.obs[2 * Ks + 12 + k] = float(std::min(cnt[k] - (k == f), 3)) / 3.0f;
                }
                if (a.gusto >= 0) a.obs[3 * Ks + 12 + a.gusto] = 1.0f;
                a.obs[3 * Ks + 16 + ctx] = 1.0f;
                a.obs[3 * Ks + 18] = float(a.E); a.obs[3 * Ks + 19] = float(a.C);
                a.obs[3 * Ks + 20] = float(a.liq1); a.obs[3 * Ks + 21] = float(a.cor1);
            }
            for (int k = 0; k < Ks; k++) {
                auto &r = src[k];
                r.sig = (r.role == 1 || r.role == 5) ? int32_t(hsh(seed, 25, t, k) % 4) : r.tab[ctx][r.prev][r.sym];
            }
            for (auto &a : ag) {
                auto &e = a.mem[key(a.fuente)];
                if (e.val >= 0 && e.val != src[a.fuente].sig) e.inv = 1;
            }
            for (size_t i = 0; i < ag.size(); i++) {
                auto &a = ag[i];
                const uint64_t hh = hsh(seed, 24, t, i);
                const int act = int(hh % (Ks + 4)), resp = int((hh >> 16) & 3), spikes = int((hh >> 24) & 1023);
                a.gusto = -1;
                double g = 0.001;
                auto &r = src[a.fuente];
                if (act >= 1 && act <= Ks) {
                    if (act - 1 != a.fuente) { a.fuente = act - 1; g += 0.0008; }
                } else if (act == Ks + 1) {
                    g += 0.0008;
                    if (r.payer && r.stock > 0) {
                        r.stock--;
                        if (resp == r.sig) a.liq1 += r.unit; else disipada += r.unit;
                        if (r.role == 2) a.cor1 += 0.3;
                        a.gusto = r.firma;
                    }
                } else if (act == Ks + 2) {
                    g += 0.001;
                    auto &e = a.mem[key(a.fuente)];
                    if (e.val >= 0 || a.mcount < 48) {
                        if (e.val < 0) a.mcount++;
                        e = {int8_t(r.sig), 0, int32_t(t)};
                    }
                } else if (act == Ks + 3) {
                    g += 0.006;
                    for (auto &e : a.mem)
                        if (e.val >= 0 && (e.inv || e.t < int64_t(t) - 300)) { e.val = -1; e.inv = 0; a.mcount--; }
                }
                g = g + (2.0e-5 * double(spikes) + 4.0e-8 * double(spikes * 137));
                g = g + 2.0e-5 * double(a.mcount);
                a.gasto = g;
            }
            for (auto &r : src) { r.prev = r.sym; r.sym = r.sig; }
            for (size_t i = 0; i < ag.size(); i++) {
                auto &a = ag[i];
                const double f1 = a.liq1 / 4.0, f2 = a.liq2 / 8.0;
                a.liq1 -= f1; a.liq2 += f1 - f2;
                const double c1 = a.cor1 / 12.0, c2 = a.cor2 / 15.0;
                a.cor1 -= c1; a.cor2 += c1 - c2;
                a.E += f2; a.C += c2;
                if (auto &e = a.mem[key(a.fuente)]; e.val >= 0) e.t = int32_t(t);
                if (a.mcount > 0 && unif64(hsh(seed, 26, t, i)) < 0.05 * a.C) {
                    const uint64_t hs = hsh(seed, 27, t, i);
                    auto &e = a.mem[hs % pc::NE];
                    if (e.val >= 0) e.val = int8_t((hs >> 32) & 3);
                }
                const double rep = std::min(0.01 * a.C, a.C);
                const double costo = a.gasto + rep * 0.02;
                const double pagado = std::min(costo, a.E);
                a.E -= pagado;
                disipada += pagado;
                if (pagado >= costo - 1e-15) a.C -= rep;
                if (a.E > 1.0) { disipada += a.E - 1.0; a.E = 1.0; }
                a.edad++;
                if (a.E <= 0.0) {
                    disipada += (a.E + a.liq1) + a.liq2;
                    const auto fu = int32_t(hsh(seed, 29, t, i) % Ks);
                    const auto mem_old = a.mem;
                    const auto obs_old = a.obs;
                    a = Agent{};
                    for (int x = 0; x < pc::NE; x++) a.mem[x].t = mem_old[x].t;  // la marca de tiempo no se borra
                    a.obs = obs_old;
                    a.fuente = fu;
                    entrada += 0.6;
                }
            }
            for (auto &r : src)
                if (r.payer && r.stock < 4 && unif64(hsh(seed, 28, t, uint64_t(&r - src.data()))) < 0.08) { r.stock++; entrada += r.unit; }
            if (t % 50 == 49) ctx = 1 - ctx;
            synn += ag.size();
            t++;
        }
    }
    uint64_t syn() const override { return synn; }
    void state(Checksum &c) const override {
        auto I32 = [&](auto get) { std::vector<int32_t> f; for (const auto &a : ag) f.push_back(get(a)); c.add(f); };
        auto F64 = [&](auto get) { std::vector<double> f; for (const auto &a : ag) f.push_back(get(a)); c.add(f); };
        I32([](const Agent &a) { return a.fuente; });
        F64([](const Agent &a) { return a.E; }); F64([](const Agent &a) { return a.liq1; }); F64([](const Agent &a) { return a.liq2; });
        F64([](const Agent &a) { return a.cor1; }); F64([](const Agent &a) { return a.cor2; }); F64([](const Agent &a) { return a.C; });
        I32([](const Agent &a) { return a.edad; }); I32([](const Agent &a) { return a.gusto; });
        std::vector<int8_t> b; std::vector<int32_t> q; std::vector<uint8_t> u; std::vector<float> f;
        for (const auto &a : ag) for (const auto &e : a.mem) { b.push_back(e.val); q.push_back(e.t); u.push_back(e.inv); }
        c.add(b); c.add(q); c.add(u);
        I32([](const Agent &a) { return a.mcount; });
        for (const auto &a : ag) f.insert(f.end(), a.obs.begin(), a.obs.end());
        c.add(f);
        std::vector<int32_t> s;
        for (const auto &r : src) s.push_back(r.stock);
        c.add(s); s.clear();
        for (const auto &r : src) s.push_back(r.sym);
        c.add(s); s.clear();
        for (const auto &r : src) s.push_back(r.prev);
        c.add(s);
        const double sc[2] = {disipada, entrada};
        c.add(sc, 2); c.add(&ctx, 1);
    }
};

}  // namespace

std::unique_ptr<Kernel> make_a(int N, int K, uint64_t seed, int) { return std::make_unique<IA>(N, K, seed); }
std::unique_ptr<Kernel> make_b(int N, int K, uint64_t seed, int) { return std::make_unique<IB>(N, K, seed); }
std::unique_ptr<Kernel> make_c(int N, int, uint64_t seed, int) { return std::make_unique<IC>(N, seed); }

}  // namespace len
