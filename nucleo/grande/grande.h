// La corteza de UNA red grande: lo que crece con el cuadrado de las unidades. Lo demás (actor, crítico, marco, suficiencia, ramas, hipocampo) decide
// en la CPU, en nucleo/tasas, y acá pide cuatro cosas: propagar, aprender, copiar la red a un lugar y traer los pesos.
// El algoritmo es uno solo. Las cuentas las pone M: cpu.cpp con lazos, placa.cu con cuBLAS y núcleos propios. Es red.rs, modos.rs y profunda.rs
// (`volver`), en 32 bits: coincide con el núcleo salvo el redondeo.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>
typedef int64_t i64;
#ifndef GR_FN
#define GR_FN
#endif

enum { GR_CAPAS = 8, GR_HEBB = 64 };
// Todo en 64 bits para que C y Rust vean lo mismo.
struct ConfGrande {
    i64 capas, tam[GR_CAPAS + 1], k[GR_CAPAS + 1];          // k: neuronas laterales que frenan los modos fuertes de la entrada de cada capa; 0, no hay
    double eta, amp, resolucion, eps_modos;
};

// M da: reservar, soltar, subir, bajar, copiar; por(m, n, A, x, y): y = A x; producto(...); resolver(k, A, y): (I + L) y = y; para(n, f): f(i) para
// cada i; sumar(n, f, d): d[0] = suma de f(i). `d` vive donde viven los datos; se baja todo junto al final.
template <class M> struct Grande {
    ConfGrande c;
    M m;
    struct Pesos { std::vector<float*> w, b, y; };
    std::map<i64, Pesos> lugar;                                                                          // 0: la red viva
    struct Modos { int n, k; float *h, *u, *a, *lam, *buf, *y, *z, *yb, *cc, *d1, *d2; bool al_dia, hay, hay_p; int nbuf; double pot, potencia; } mo[GR_CAPAS + 1];
    float *act[GR_CAPAS + 1], *d[GR_CAPAS + 1], *x, *xp, *sale;
    std::vector<float> aca;

    int n(int l) const { return (int)c.tam[l]; }
    int L() const { return (int)c.capas; }

    Pesos nuevos() {
        Pesos p;
        p.w.resize(L() + 1), p.b.resize(L() + 1), p.y.resize(L() + 1);
        for (int l = 1; l <= L(); l++) {
            p.w[l] = m.reservar((size_t)n(l) * n(l - 1)), p.b[l] = m.reservar(n(l));
            if (l < L()) p.y[l] = m.reservar((size_t)n(l) * n(l + 1));
        }
        return p;
    }
    void armar() {
        int mayor = 0;
        for (int l = 0; l <= L(); l++) {
            act[l] = m.reservar(n(l)), d[l] = m.reservar(n(l));
            mayor = n(l) > mayor ? n(l) : mayor;
        }
        x = m.reservar(mayor + 1), xp = m.reservar(mayor + 1), sale = m.reservar(4 * (GR_CAPAS + 1));
        for (int l = 1; l <= L(); l++) {
            Modos& q = mo[l];
            memset(&q, 0, sizeof q);
            q.n = n(l - 1) + 1, q.k = (int)c.k[l];
            if (!q.k) continue;
            size_t kn = (size_t)q.k * q.n;
            q.h = m.reservar(kn), q.u = m.reservar(kn), q.a = m.reservar((size_t)q.k * q.k), q.lam = m.reservar(q.k), q.buf = m.reservar((size_t)GR_HEBB * q.n);
            q.y = m.reservar(q.k), q.z = m.reservar(q.k), q.yb = m.reservar((size_t)GR_HEBB * q.k), q.cc = m.reservar((size_t)q.k * q.k);
            q.d1 = m.reservar(kn), q.d2 = m.reservar(kn);
        }
    }
    Grande(const ConfGrande& c_, const float* w, const float* b, const float* y, const float* h) : c(c_) {
        armar();
        Pesos& p = lugar[0] = nuevos();
        for (int l = 1; l <= L(); l++) {
            size_t nw = (size_t)n(l) * n(l - 1), ny = l < L() ? (size_t)n(l) * n(l + 1) : 0;
            m.subir(p.w[l], w, nw), m.subir(p.b[l], b, n(l));
            if (ny) m.subir(p.y[l], y, ny);
            w += nw, b += n(l), y += ny;
            if (mo[l].k) m.subir(mo[l].h, h, (size_t)mo[l].k * mo[l].n), h += (size_t)mo[l].k * mo[l].n;
        }
    }
    void copiar_pesos(const Pesos& de, Pesos& a) {
        for (int l = 1; l <= L(); l++) {
            m.copiar(a.w[l], de.w[l], (size_t)n(l) * n(l - 1)), m.copiar(a.b[l], de.b[l], n(l));
            if (l < L()) m.copiar(a.y[l], de.y[l], (size_t)n(l) * n(l + 1));
        }
    }
    Grande(const Grande& o) : c(o.c) {
        armar();
        for (auto& p : o.lugar) copiar_pesos(p.second, lugar[p.first] = nuevos());
        for (int l = 1; l <= L(); l++) {
            Modos &q = mo[l], v = o.mo[l];
            if (!q.k) continue;
            size_t kn = (size_t)q.k * q.n;
            m.copiar(q.h, v.h, kn), m.copiar(q.lam, v.lam, q.k), m.copiar(q.buf, v.buf, (size_t)GR_HEBB * q.n);
            q.al_dia = false, q.hay = v.hay, q.hay_p = v.hay_p, q.nbuf = v.nbuf, q.pot = v.pot, q.potencia = v.potencia;
        }
    }
    ~Grande() { m.soltar_todo(); }
    void copiar(i64 de, i64 a) {
        if (!lugar.count(a)) lugar[a] = nuevos();
        copiar_pesos(lugar.at(de), lugar[a]);
    }
    void borrar(i64 cual) {
        auto i = lugar.find(cual);
        if (i == lugar.end()) return;
        for (auto* v : {&i->second.w, &i->second.b, &i->second.y}) for (float* p : *v) if (p) m.soltar(p);
        lugar.erase(i);
    }
    void traer(float* w, float* b, float* y, float* h) {
        Pesos& p = lugar[0];
        for (int l = 1; l <= L(); l++) {
            size_t nw = (size_t)n(l) * n(l - 1), ny = l < L() ? (size_t)n(l) * n(l + 1) : 0;
            m.bajar(w, p.w[l], nw), m.bajar(b, p.b[l], n(l));
            if (ny) m.bajar(y, p.y[l], ny);
            w += nw, b += n(l), y += ny;
            if (mo[l].k) m.bajar(h, mo[l].h, (size_t)mo[l].k * mo[l].n), h += (size_t)mo[l].k * mo[l].n;
        }
    }

    // ------------------------------------------------------------------ percibir
    // e: las actividades de todas las capas, una detrás de otra; entra la primera y salen las demás.
    void propagar(float* e) {
        Pesos& p = lugar[0];
        m.subir(act[0], e, n(0));
        for (int l = 1; l <= L(); l++) {
            float *z = act[l], *b = p.b[l];
            m.por(n(l), n(l - 1), p.w[l], act[l - 1], z);
            m.para(n(l), [=] GR_FN(i64 i) { z[i] = 1.0f / (1.0f + expf(-(4.0f * (z[i] + b[i]) - 2.0f))); });
        }
        float* s = e + n(0);
        for (int l = 1; l <= L(); l++) m.bajar(s, act[l], n(l)), s += n(l);
    }

    // ------------------------------------------------------------------ los modos fuertes, frenados
    void base(Modos& q) {
        float *h = q.h, *u = q.u, *a = q.a;
        int n = q.n, k = q.k;
        m.filas(k, n, h, q.z);                                      // z[i] = suma de h[i]^2
        float* z = q.z;
        m.para((i64)k * n, [=] GR_FN(i64 i) { u[i] = h[i] / (sqrtf(z[i / n]) + 1e-12f); });
        m.producto(k, n, k, u, u, a, false, true);                 // a = u u^T; `resolver` mira solo la parte de abajo
        q.al_dia = true;
    }
    void hebb(Modos& q) {
        q.nbuf = 0;
        if (!q.hay_p || q.potencia == 0.0) return;
        int n = q.n, k = q.k;
        float *h = q.h, *c_ = q.cc, *d1 = q.d1, *d2 = q.d2, *z = q.z;
        m.producto(GR_HEBB, n, k, q.buf, h, q.yb, false, true);
        m.producto(k, GR_HEBB, k, q.yb, q.yb, c_, true, false);
        m.para((i64)k * k, [=] GR_FN(i64 i) { if (i % k > i / k) c_[i] = 0.0f; });
        m.producto(k, GR_HEBB, n, q.yb, q.buf, d1, true, false);
        m.producto(k, k, n, c_, h, d2, false, false);
        float g = (float)((0.5 / q.potencia) / GR_HEBB);
        m.para((i64)k * n, [=] GR_FN(i64 i) { h[i] += (d1[i] - d2[i]) * g; });
        m.filas(k, n, h, z);
        m.para((i64)k * n, [=] GR_FN(i64 i) { float r = sqrtf(z[i / n]); if (r > 1.5f) h[i] *= 1.5f / r; });
        q.al_dia = false;
    }
    // La entrada de la capa (x, con el 1 del sesgo), frenada, en xp. p2: |x|^2. Deja en s la suma de la actividad lateral. Devuelve si el circuito aprendió.
    bool traza(Modos& q, double p2, bool observa, float* s) {
        int n = q.n, k = q.k;
        if (!q.al_dia) base(q);
        float *y = q.y, *z = q.z, *lam = q.lam, *x_ = x, *xp_ = xp;
        m.por(k, n, q.u, x, y);
        m.resolver(k, q.a, y);
        if (q.hay) {
            double me = q.pot / n;
            float num = (float)((1.0 + c.eps_modos) * me), em = (float)(c.eps_modos * me);
            m.para(k, [=] GR_FN(i64 i) { float g = num / (lam[i] + em); z[i] = y[i] * (1.0f - (g < 1.0f ? g : 1.0f)); });
            m.por_t(k, n, q.u, z, xp);
            m.para(n, [=] GR_FN(i64 i) { xp_[i] = x_[i] - xp_[i]; });
        } else {
            m.copiar(xp, x, n);
        }
        bool hay = q.hay, aprendio = false;
        if (observa) {
            float a = (float)(1.0 / 2000.0);
            m.para(k, [=] GR_FN(i64 i) { float y2 = y[i] * y[i]; lam[i] = hay ? lam[i] + a * (y2 - lam[i]) : y2; });
            q.pot = hay ? q.pot + (1.0 / 2000.0) * (p2 - q.pot) : p2, q.hay = true;
            q.potencia = q.hay_p ? q.potencia + 1e-3 * (p2 - q.potencia) : p2, q.hay_p = true;
            m.copiar(q.buf + (size_t)q.nbuf * n, x, n);
        }
        m.por(k, n, q.h, x, z);
        m.sumar(k, [=] GR_FN(i64 i) { return fabsf(z[i]); }, s);
        if (observa && ++q.nbuf == GR_HEBB) hebb(q), aprendio = true;
        return aprendio;
    }

    // ------------------------------------------------------------------ aprender
    // Un evento: las actividades e y el símbolo que llegó. r, por capa: sinapsis de ida que cambian, de vuelta, actividad lateral sobre |x|, sinapsis laterales.
    void aprender(const float* e, int simbolo, int observa, double* r) {
        Pesos& p = lugar[0];
        const float* s = e;
        double p2[GR_CAPAS + 1];
        for (int l = 0; l <= L(); l++) {
            m.subir(act[l], s, n(l));
            p2[l] = 1.0;
            for (int i = 0; i < n(l); i++) p2[l] += (double)s[i] * s[i];
            s += n(l);
        }
        float amp = (float)c.amp, eta = (float)c.eta, res = (float)c.resolucion;
        float *o = act[L()], *dl = d[L()];
        m.para(n(L()), [=] GR_FN(i64 i) { dl[i] = (i == simbolo ? 1.0f : 0.0f) - o[i]; });
        for (int l = L() - 1; l >= 1; l--) {
            float *v = d[l], *a = act[l];
            m.por(n(l), n(l + 1), p.y[l], d[l + 1], v);
            m.para(n(l), [=] GR_FN(i64 i) {
                float q = 0.5f + amp * (4.0f * (1.0f - a[i])) * v[i];
                q = q < 0.0f ? 0.0f : q > 1.0f ? 1.0f : q;
                v[i] = (q - 0.5f) * a[i] / amp;
            });
        }
        for (int l = 1; l <= L(); l++) {
            int N = n(l - 1), K = n(l);
            float *a = act[l - 1], *x_ = x, *t = x, *di = d[l], *w = p.w[l], *b = p.b[l], *y = l > 1 ? p.y[l - 1] : nullptr, *q = sale + 4 * l;
            m.para(N + 1, [=] GR_FN(i64 i) { x_[i] = i < N ? a[i] : 1.0f; });
            r[4 * l + 3] = 0.0;
            if (mo[l].k) {
                if (traza(mo[l], p2[l - 1], observa, q + 2)) r[4 * l + 3] = (double)mo[l].k * mo[l].n;
                t = xp;
            }
            // el cambio de ida y, con el mismo producto, el de la vuelta
            m.sumar((i64)K * N, [=] GR_FN(i64 i) {
                i64 f = i / N, j = i % N;
                float u = eta * (di[f] * t[j]);
                if (!(fabsf(u) >= res)) return 0.0f;
                w[i] += u;
                if (y) y[j * K + f] += u;
                return 1.0f;
            }, q);
            m.para(K, [=] GR_FN(i64 i) { b[i] += eta * (di[i] * t[N]); });
        }
        aca.resize(4 * (L() + 1));
        m.bajar(aca.data(), sale, aca.size());
        for (int l = 1; l <= L(); l++) {
            r[4 * l] = aca[4 * l];
            r[4 * l + 1] = l > 1 ? aca[4 * l] : 0.0;
            r[4 * l + 2] = mo[l].k ? aca[4 * l + 2] / (std::sqrt(p2[l - 1]) + 1e-12) : 0.0;
        }
    }
};

#define GR_ENTRADAS(M)                                                                                                                              \
    extern "C" {                                                                                                                                    \
    void* grande_nace(const ConfGrande* c, const float* w, const float* b, const float* y, const float* h) { return new Grande<M>(*c, w, b, y, h); } \
    void* grande_clona(const void* g) { return new Grande<M>(*(const Grande<M>*)g); }                                                              \
    void grande_muere(void* g) { delete (Grande<M>*)g; }                                                                                           \
    void grande_propaga(void* g, float* e) { ((Grande<M>*)g)->propagar(e); }                                                                       \
    void grande_aprende(void* g, const float* e, int s, int observa, double* r) { ((Grande<M>*)g)->aprender(e, s, observa, r); }                    \
    void grande_copia(void* g, i64 de, i64 a) { ((Grande<M>*)g)->copiar(de, a); }                                                                  \
    void grande_borra(void* g, i64 cual) { ((Grande<M>*)g)->borrar(cual); }                                                                        \
    void grande_trae(void* g, float* w, float* b, float* y, float* h) { ((Grande<M>*)g)->traer(w, b, y, h); }                                     \
    }
