// Una vida del default, y con la corteza profunda, por paquetes: cerebro, señales, sueño y mundo. Es nucleo/tasas con `exacto=False`, cuenta por
// cuenta y en el mismo orden (agente.rs, cerebro.rs, modos.rs, hipocampo.rs, profunda.rs); los tests piden igualdad bit a bit.
#pragma once
#include "plano.h"
#include "productos.h"

// Los arreglos de un grupo de vidas. c0 es el carril de este hilo en la placa; en CPU, 0.
struct Vida {
    const Plano& q;
    const Conf& c;
    uint8_t* b;
    int c0;

    DENTRO_ Vida(const Plano& p, uint8_t* bloque, int carril) : q(p), c(p.c), b(bloque), c0(carril) {}
    template <class T> DENTRO_ T* t(Campo f, size_t i = 0) const { return (T*)(b + q.en[f] * A) + i * A + c0; }
    template <class T> DENTRO_ Tira<T> s(Campo f, int carril) const {
        return Tira<T>((T*)(b + q.en[f] * A) + (TODO_TEJIDO ? (size_t)(c0 + carril) : (size_t)carril * q.largo[f]));
    }
#define F(n, i) t<float>(F_##n, i)
#define Z(n, i) t<R>(F_##n, i)
#define D(n, i) t<double>(F_##n, i)
#define I(n, i) t<int32_t>(F_##n, i)

    DENTRO_ void cuenta(int k, vd v) const { guarda(D(CUENTA, k), carga(D(CUENTA, k)) + v); }
    DENTRO_ void cuenta(int k, mf m, vd v) const { cuenta(k, si(a64(m), v, vd(0.0))); }

    // ------------------------------------------------------------------ azar: PCG64 de NumPy
    DENTRO_ u64* azar(int cual, int carril) const { return t<u64>(F_AZAR, 6 * cual) + carril; }
    DENTRO_ static u64 u64_de(u64* e) {
        typedef unsigned __int128 u128;
        u128 s = ((u128)e[0] << 64) | e[A], inc = ((u128)e[2 * A] << 64) | e[3 * A];
        s = s * (((u128)2549297995355413924ull << 64) | 4865540595714422341ull) + inc;
        e[0] = (u64)(s >> 64), e[A] = (u64)s;
        u64 x = e[0] ^ e[A];
        int g = (int)(e[0] >> 58);
        return (x >> g) | (x << ((64 - g) & 63));
    }
    DENTRO_ static double uniforme(u64* e) { return (double)(u64_de(e) >> 11) * (1.0 / 9007199254740992.0); }
    DENTRO_ static uint32_t u32_de(u64* e) {
        if (e[4 * A]) {
            e[4 * A] = 0;
            return (uint32_t)e[5 * A];
        }
        u64 x = u64_de(e);
        e[4 * A] = 1, e[5 * A] = x >> 32;
        return (uint32_t)x;
    }
    // Entero en [0, n), por Lemire.
    DENTRO_ static int entero(u64* e, uint32_t n) {
        if (n <= 1) return 0;
        u64 m = (u64)u32_de(e) * n;
        if ((uint32_t)m < n) {
            uint32_t umbral = (0u - n) % n;
            while ((uint32_t)m < umbral) m = (u64)u32_de(e) * n;
        }
        return (int)(m >> 32);
    }

    // ------------------------------------------------------------------ corteza
    // Propaga lo que hay en la entrada de `e`.
    DENTRO_ void propagar(float* e) const {
        for (int l = 1; l <= q.L; l++) {
            int n = (int)c.tam[l - 1], m = (int)c.tam[l];
            const float *w = F(W, q.w0[l]), *b_ = F(B, q.b0[l]), *x = EN(e, q.e0[l - 1]);
            float* s = EN(e, q.e0[l]);
            for (int j = 0; j < m; j++) {
                vf z = fila32(EN(w, j * n), x, n, modo_de(j, m));
                z = -(vf(4.0f) * (z + carga(EN(b_, j))) - vf(2.0f));
                guarda(EN(s, j), vf(1.0f) / (vf(1.0f) + exp_(z)));
            }
        }
    }
    DENTRO_ vd spikes(const float* e) const {
        vf s(0.0f);
        for (int l = 1; l <= q.L; l++) {
            const float* x = EN(e, q.e0[l]);
            s = s + suma<vf>((int)c.tam[l], [=] FN_LAMBDA(int i) { return carga(EN(x, i)); });
        }
        return redondea(vd(c.k_spk) * d_de(s));
    }
    // 1 - p(clase), con la salida en `e`.
    DENTRO_ vr error_de(const float* e, vi clase) const {
        const float* o = EN(e, q.e0[q.L]);
        vr s = vr(0.0f) + (((vr(-0.0f) + r_de(carga(o))) + r_de(carga(EN(o, 1)))) + r_de(carga(EN(o, 2)))) + r_de(carga(EN(o, 3)));
        vr mio(0.0f);
        for (int i = 0; i < 4; i++) mio = si(ar(clase == vi(i)), r_de(carga(EN(o, i))), mio);
        return vr(1.0f) - (mio + vr((R)c.eps_pred)) / (s + vr((R)(4.0 * c.eps_pred)));
    }
    DENTRO_ void deltas(const float* e, vi clase, float* d) const {
        const vf amp((float)c.amp);
        int L = q.L;
        for (int i = 0; i < 4; i++) guarda(EN(d, q.e0[L] + i), si(clase == vi(i), 1.0f, 0.0f) - carga(EN(e, q.e0[L] + i)));
        for (int l = L - 1; l >= 1; l--) {
            int n = (int)c.tam[l], m = (int)c.tam[l + 1];
            const float *y = F(Y, q.y0[l]), *x = EN(e, q.e0[l]), *arriba = EN(d, q.e0[l + 1]);
            for (int j = 0; j < n; j++) {
                vf v = fila32(EN(y, j * m), arriba, m, modo_de(j, n)), a = carga(EN(x, j));
                vf p = acota(vf(0.5f) + amp * (vf(4.0f) * (vf(1.0f) - a)) * v, vf(0.0f), vf(1.0f));
                guarda(EN(d, q.e0[l] + j), (p - vf(0.5f)) * a / amp);
            }
        }
    }
    // W[l] += eta d x^T en los carriles de m, sinapsis por sinapsis si el cambio llega a la resolución; con la corteza profunda, además la vuelta
    // cambia con el mismo producto. d2 y t2: el otro producto, el de lo que viene, en los carriles de mas. Devuelve cuántas cambian.
    DENTRO_ vd aplicar(mf m, int l, const float* d, const float* x, mf mas, const float* d2, const float* t2) const {
        int n = (int)c.tam[l - 1], k = (int)c.tam[l];
        const vf eta((float)c.eta), res((float)c.resolucion), cero(0.0f);
        float *w = F(W, q.w0[l]), *b_ = F(B, q.b0[l]), *dw = c.con_profundidad ? F(T_DW, 0) : nullptr;
        bool hay = d2 != nullptr && alguno(mas);
        vd total(0.0);
        for (int i = 0; i < k; i++) {
            vf di = carga(EN(d, i)), di2 = hay ? carga(EN(d2, i)) : cero;
            vi cambian(0);
            for (int j = 0; j < n; j++) {
                vf u = eta * (di * carga(EN(x, j)));
                if (hay) u = si(mas, u + eta * (di2 * carga(EN(t2, j))), u);
                mf si_ = m & (valor_abs(u) >= res);
                vf v = si(si_, u, cero);
                float* p = EN(w, i * n + j);
                guarda(p, carga(p) + v);
                if (dw) guarda(EN(dw, i * n + j), v);
                cambian = cambian + si(si_, 1, 0);
            }
            total = total + d_de(cambian);
            vf u = eta * (di * carga(EN(x, n)));
            if (hay) u = si(mas, u + eta * (di2 * carga(EN(t2, n))), u);
            guarda(EN(b_, i), carga(EN(b_, i)) + si(m, u, cero));
        }
        return total;
    }
    DENTRO_ vd volver(mf m, int l) const {
        int n = (int)c.tam[l - 1], k = (int)c.tam[l];
        vf g = si(m, (float)(1.0 - c.olvido), 1.0f);
        const float* dw = F(T_DW, 0);
        if (c.olvido != 0.0) {
            float* w = F(W, q.w0[l]);
            for (int i = 0; i < k * n; i++) guarda(EN(w, i), carga(EN(w, i)) * g);
        }
        if (l < 2) return vd(0.0);
        float* y = F(Y, q.y0[l - 1]);
        vi cambian(0);
        for (int i = 0; i < k; i++)
            for (int j = 0; j < n; j++) {
                vf v = carga(EN(dw, i * n + j));
                float* p = EN(y, j * k + i);
                guarda(p, (c.olvido != 0.0 ? carga(p) * g : carga(p)) + si(m, v, vf(0.0f)));
                cambian = cambian + si(m & (v != vf(0.0f)), 1, 0);
            }
        return d_de(cambian);
    }

    // ------------------------------------------------------------------ los modos: el circuito lateral de una capa
    // Las filas de H normalizadas y la matriz de la desinflación, de una vida.
    DENTRO_ void base_de(int l, int v) const {
        int n = (int)c.tam[l - 1] + 1, k = q.k[l];
        const float* h = F(H, q.h0[l]) + v;
        Tira<R> u = s<R>(F_C_U, v);
        R *ut = Z(U, q.h0[l]) + v, *a = Z(AT, q.a0[l]) + v;
        for (int i = 0; i < k; i++) {
            const float* f = EN(h, i * n);
            R norma = raiz1(suma<R>(n, [=] FN_LAMBDA(int j) { return (R)f[j * A] * (R)f[j * A]; })) + (R)1e-12;
            for (int j = 0; j < n; j++) u[i * n + j] = (R)f[j * A] / norma;
        }
        for (int i = 0; i < k * n; i++) ut[i * A] = u[i];
        // la parte inferior de U @ U^T, fila por fila: U^T está en C_UT
        Tira<R> tr = s<R>(F_C_UT, v), fila = s<R>(F_C_FILA, v);
        for (int i = 0; i < k; i++)
            for (int j = 0; j < n; j++) tr[j * k + i] = u[i * n + j];
        for (int i = 1; i < k; i++) {
            cadena<R>(u + i * n, 1, tr, n, k, 0, i, fila);
            for (int j = 0; j < i; j++) a[(i * k + j) * A] = fila[j];
        }
        I(AL_DIA, l)[v] = 1;
    }
    // Un paso de la regla de Sanger con las últimas 64 entradas de una vida.
    DENTRO_ void hebb_de(int l, int v) const {
        R p = Z(POTENCIA, l)[v];
        if (p == (R)0) return;
        int n = (int)c.tam[l - 1] + 1, k = q.k[l];
        Tira<float> buf = s<float>(F_BUF, v) + (size_t)LOTE_HEBB * q.x0[l];
        Tira<float> h = s<float>(F_C_H, v), ht = s<float>(F_C_HT, v), yb = s<float>(F_C_YB, v), yt = s<float>(F_C_YBT, v), cc = s<float>(F_C_C, v),
                    d1 = s<float>(F_C_D1, v), d2 = s<float>(F_C_D2, v);
        float* he = F(H, q.h0[l]) + v;
        for (int i = 0; i < k; i++)
            for (int j = 0; j < n; j++) ht[j * k + i] = h[i * n + j] = he[(i * n + j) * A];
        sgemm(buf, ht, LOTE_HEBB, n, k, yb);
        for (int i = 0; i < LOTE_HEBB; i++)
            for (int j = 0; j < k; j++) yt[j * LOTE_HEBB + i] = yb[i * k + j];
        for (int i = 0; i < k; i++) {
            cadena<float>(yb + i, k, yb, LOTE_HEBB, k, 0, i + 1, cc + i * k);
            for (int j = i + 1; j < k; j++) cc[i * k + j] = 0.0f;
        }
        sgemm(yt, buf, k, LOTE_HEBB, n, d1);
        sgemm(cc, h, k, k, n, d2);
        float g = (float)(((R)0.5 / p) / (R)LOTE_HEBB);
        for (int i = 0; i < k * n; i++) h[i] = h[i] + (d1[i] - d2[i]) * g;
        float mayor_ = -INFINITY;
        for (int i = 0; i < k; i++) {
            Tira<float> f = h + i * n;
            yb[i] = raiz1(suma<float>(n, [=] FN_LAMBDA(int j) { return f[j] * f[j]; }));
            mayor_ = yb[i] > mayor_ ? yb[i] : mayor_;
        }
        if (mayor_ > 1.5f) {
            for (int i = 0; i < k; i++) {
                float g_ = 1.5f / (yb[i] > 1e-12f ? yb[i] : 1e-12f);
                g_ = g_ < 1.0f ? g_ : 1.0f;
                for (int j = 0; j < n; j++) h[i * n + j] *= g_;
            }
            I(ACOTADOS, l)[v]++;
        }
        for (int i = 0; i < k * n; i++) he[i * A] = h[i];
        D(SYN_H, l)[v] += (double)(k * n);
        I(AL_DIA, l)[v] = 0;
    }
    // La entrada de la capa l con los modos fuertes frenados, en T_XP; en los carriles de m, y si observa, el circuito aprende. Devuelve los
    // spikes laterales que se cobran.
    DENTRO_ vd traza(mf m, int l, bool observa) const {
        int n = (int)c.tam[l - 1] + 1, k = q.k[l];
        mf vieja = m & (carga(I(AL_DIA, l)) == vi(0));
        if (alguno(vieja)) CARRILES(v, vieja) base_de(l, v);
        const float* x = F(T_XA, 0);
        const R *u = Z(U, q.h0[l]), *a = Z(AT, q.a0[l]);
        R *x8 = Z(T_X8, 0), *y = Z(T_Y, 0), *z = Z(T_Z, 0), *freno = Z(T_FRENO, 0), *lam = Z(LAM, q.k0[l]);
        for (int i = 0; i < n; i++) guarda(EN(x8, i), r_de(carga(EN(x, i))));
        dgemv(u, x8, k, n, y);
        resolver_unitaria(a, y, k);
        mf con = carga(I(CON_POT, l)) != vi(0);
        mr mr_ = ar(m), con_ = ar(con);
        vr pot = carga(Z(POT, l)), q_ = pot / vr((R)n), eps((R)c.eps_modos);
        vr num = (vr((R)(1.0 + c.eps_modos))) * q_, em = eps * q_;
        for (int i = 0; i < k; i++) {
            vr g = menor(num / si(con_, carga(EN(lam, i)) + em, vr((R)1)), vr((R)1));
            guarda(EN(z, i), carga(EN(y, i)) * (vr((R)1) - g));
        }
        dgevm(z, u, k, n, freno);
        float* xp = F(T_XP, 0);
        for (int i = 0; i < n; i++) guarda(EN(xp, i), si(con, f_de(carga(EN(x8, i)) - carga(EN(freno, i))), carga(EN(x, i))));
        const R* x8_ = x8;
        vr p2 = suma<vr>(n, [=] FN_LAMBDA(int i) { return carga(EN(x8_, i)) * carga(EN(x8_, i)); });
        vr nx = raiz(p2) + vr((R)1e-12);
        const float* h = F(H, q.h0[l]);
        if (!observa) {
            // la actividad lateral de la que duerme se calcula en la precisión de la lectura
            for (int j = 0; j < k; j++) guarda(EN(z, j), valor_abs(fila_h64(EN(h, j * n), x8, n, modo_de(j, k))));
            const R* z_ = z;
            vd s0 = carga(D(SPK_SO, l));
            vd s1 = s0 + vd(25.0) * d_de(suma<vr>(k, [=] FN_LAMBDA(int i) { return carga(EN(z_, i)); }) / nx);
            s1 = si(a64(m), s1, s0);
            guarda(D(SPK_SO, l), s1);
            return redondea(s1 - s0);
        }
        vr w((R)(1.0 - (1.0 - 1.0 / 2000.0))), w2((R)(1.0 - (1.0 - 1e-3)));
        for (int i = 0; i < k; i++) {
            vr v = carga(EN(y, i)), la = carga(EN(lam, i)), y2 = v * v;
            guarda(EN(lam, i), si(mr_, si(con_, la + w * (y2 - la), y2), la));
        }
        vr p = carga(Z(POTENCIA, l));
        guarda(Z(POT, l), si(mr_, si(con_, pot + w * (p2 - pot), p2), pot));
        guarda(Z(POTENCIA, l), si(mr_, si(con_, p + w2 * (p2 - p), p2), p));
        guarda(I(CON_POT, l), si(m, 1, carga(I(CON_POT, l))));
        float* yf = F(T_V, 0);
        for (int j = 0; j < k; j++) guarda(EN(yf, j), valor_abs(fila32(EN(h, j * n), x, n, modo_de(j, k))));
        const float* yf_ = yf;
        vd s0 = carga(D(SPK_L, l));
        vd s1 = s0 + vd(25.0) * d_de(r_de(suma<vf>(k, [=] FN_LAMBDA(int i) { return carga(EN(yf_, i)); })) / nx);
        s1 = si(a64(m), s1, s0);
        guarda(D(SPK_L, l), s1);
        CARRILES(v, m) {
            int32_t* nb = I(NBUF, l) + v;
            Tira<float> f = s<float>(F_BUF, v) + (size_t)LOTE_HEBB * q.x0[l] + (size_t)*nb * n;
            for (int i = 0; i < n; i++) f[i] = x[i * A + v];
            if (++*nb == LOTE_HEBB) {
                *nb = 0;
                hebb_de(l, v);
            }
        }
        return redondea(s1 - s0);
    }
    // Una fila de H, que está en 32 bits, por x en la precisión de la lectura: fila64 con la conversión adentro.
    DENTRO_ vr fila_h64(const float* a, const R* x, int n, int modo) const {
        int nb = n & ~3, r = n - nb;
        vr y(0.0f), k[4];
        ABRE for (int j = 0; j < 4; j++) k[j] = vr(0.0f);
        if (nb) {
            if (modo == 0) {
                for (int i = 0; i < nb; i += 4)
                    ABRE for (int j = 0; j < 4; j++) k[j] = fm(r_de(carga(EN(a, i + j))), carga(EN(x, i + j)), k[j]);
            } else if (modo == 1) {
                for (int i = 0; i < nb; i += 2)
                    ABRE for (int j = 0; j < 2; j++) k[j] = k[j] + r_de(carga(EN(a, i + j))) * carga(EN(x, i + j));
            } else {
                for (int i = 0; i < nb; i += 4)
                    ABRE for (int j = 0; j < 4; j++) k[j] = k[j] + r_de(carga(EN(a, i + j))) * carga(EN(x, i + j));
            }
            y = y + (modo == 1 ? k[0] + k[1] : (k[0] + k[2]) + (k[1] + k[3]));
        }
        a = EN(a, nb), x = EN(x, nb);
        if (r == 1) return fm(r_de(carga(a)), carga(x), y);
        if (r == 0) return y;
        vr s_ = fm(r_de(carga(a)), carga(x), r_de(carga(EN(a, 1))) * carga(EN(x, 1)));
        if (r == 3) s_ = fm(r_de(carga(EN(a, 2))), carga(EN(x, 2)), s_);
        return y + s_;
    }

    // Todas las capas aprenden en los carriles de m: de las actividades `e` y los deltas de T_D. Suma lo que cuesta.
    DENTRO_ void plasticidad(mf m, const float* e, bool despierta, mf mas, vd& spk, vd& syn) const {
        const float* d = F(T_D, 0);
        for (int l = 1; l <= q.L; l++) {
            int n = (int)c.tam[l - 1];
            float* xa = F(T_XA, 0);
            const float* x = EN(e, q.e0[l - 1]);
            for (int i = 0; i < n; i++) guarda(EN(xa, i), carga(EN(x, i)));
            guarda(EN(xa, n), vf(1.0f));
            const float* tr = xa;
            if (c.con_modos) {
                vd h0 = carga(D(SYN_H, l)), s_ = traza(m, l, despierta), y = carga(D(SYN_H, l)) - h0;
                spk = spk + s_;
                cuenta(Q_spk_lateral, m, s_);
                if (despierta) {
                    syn = syn + y;
                    cuenta(Q_syn_lateral, m, y);
                }
                tr = F(T_XP, 0);
            }
            bool sig = c.con_siguiente && despierta;
            float* guardada = sig ? F(P_TRAZA, q.x0[l]) : nullptr;
            vd k = aplicar(m, l, EN(d, q.e0[l]), tr, mas, sig && l < q.L ? F(T_D2, q.e0[l]) : nullptr, guardada);
            if (sig)
                for (int i = 0; i <= n; i++) guarda_si(m, EN(guardada, i), carga(EN(tr, i)));
            if (c.con_profundidad) {
                vd v = volver(m, l);
                cuenta(Q_syn_vuelta, m, v);
                k = k + v;
            }
            syn = syn + k;
            cuenta(Q_syn_red, m, k);
        }
    }

    // ------------------------------------------------------------------ anticipar lo que viene
    // Llegó la percepción ACT después de P_ACT, en los carriles de m: deja en T_D2 lo que pide cada oculta para la de antes.
    DENTRO_ void llega_lo_que_viene(mf m, vr& act, vd& syn) const {
        const vf g((float)(c.amp * 4.0)), amp((float)c.amp), peso((float)c.peso_siguiente), res((float)c.resolucion), cero(0.0f);
        act = vr(0.0f);
        vi cambian(0);
        for (int l = 1; l < q.L; l++) {
            int n = (int)c.tam[l - 1], k = (int)c.tam[l];
            const float *x = F(P_ACT, q.e0[l - 1]), *z = F(P_ACT, q.e0[l]), *y = F(ACT, q.e0[l - 1]);
            float *a = F(S_A, q.sa0[l]), *p = F(S_P, q.sp0[l]), *qs = F(S_Q, q.sp0[l]), *cs = F(S_C, (l == 1 ? 0 : q.e0[l - 1])), *sola = F(T_SOLA, 0),
                  *err = F(T_ERR, 0), *d = F(T_D2, q.e0[l]);
            for (int i = 0; i < n; i++) {
                vf s_ = carga(EN(y, i)) - fila32(EN(a, i * n), x, n, modo_de(i, n));
                guarda(EN(sola, i), s_);
                guarda(EN(err, i), s_ - fila32(EN(p, i * k), z, k, modo_de(i, n)) - carga(EN(cs, i)));
            }
            for (int j = 0; j < k; j++) {
                vf v = fila32(EN(qs, j * n), err, n, modo_de(j, k)), zj = carga(EN(z, j));
                vf r = acota(vf(0.5f) + g * (vf(1.0f) - zj) * (peso * v), vf(0.0f), vf(1.0f));
                guarda(EN(d, j), (r - vf(0.5f)) * zj / amp);
            }
            vf ex = f_de(vd(0.1) / (vd(1.0) + d_de(sdot(x, x, n)))), ez = f_de(vd(0.1) / (vd(1.0) + d_de(sdot(z, z, k))));
            for (int i = 0; i < n; i++) {
                vf gs = ex * carga(EN(sola, i)), ge = ez * carga(EN(err, i));
                for (int j = 0; j < n; j++) {
                    vf u = gs * carga(EN(x, j));
                    mf si_ = m & (valor_abs(u) >= res);
                    float* w = EN(a, i * n + j);
                    guarda(w, carga(w) + si(si_, u, cero));
                    cambian = cambian + si(si_, 1, 0);
                }
                for (int j = 0; j < k; j++) {
                    vf u = ge * carga(EN(z, j));
                    mf si_ = m & (valor_abs(u) >= res);
                    u = si(si_, u, cero);
                    guarda(EN(p, i * k + j), carga(EN(p, i * k + j)) + u);
                    guarda(EN(qs, j * n + i), carga(EN(qs, j * n + i)) + u);
                    cambian = cambian + si(si_, 2, 0);
                }
                guarda_si(m, EN(cs, i), carga(EN(cs, i)) + ge);
                guarda(EN(err, i), valor_abs(carga(EN(err, i))));
            }
            const float* e_ = err;
            act = act + r_de(suma<vf>(n, [=] FN_LAMBDA(int i) { return carga(EN(e_, i)); }));
        }
        syn = d_de(cambian);
    }

#include "hipocampo.h"

    // ------------------------------------------------------------------ el cerebro
    DENTRO_ vr hambre(vr e) const { return acota(vr((R)2) * (vr((R)c.E_eq) - e) / vr((R)c.E_eq), vr((R)0), vr((R)1)); }

    // Llegó el símbolo que la percepción anterior debía anticipar.
    DENTRO_ void resultado(vi simbolo, mf valido, vr necesidad, vr e, vd& spk, vd& syn) const {
        const vr uno((R)1), cero((R)0);
        spk = vd(0.0), syn = vd(0.0);
        vi pend = carga(I(PENDIENTES, 0));
        mf hubo = (carga(I(HAY_PREVIO, 0)) != vi(0)) & (pend <= vi(0));
        vi pasos = carga(I(PASOS, 0)) + vi(1);
        guarda(I(PASOS, 0), pasos);
        cuenta(Q_necesidad, d_de(acota(necesidad, cero, uno)));
        vr bal = carga(Z(BALANCE, 0));
        mr habia = ar(carga(I(HAY_E, 0)) != vi(0));
        vr de = e - carga(Z(E_PREVIA, 0));
        bal = si(habia, bal + vr((R)c.a_balance) * (de - bal), bal);
        if (c.con_silencio) {
            vr pm = carga(Z(POT_MOV, 0));
            guarda_si(habia, Z(POT_MOV, 0), pm + vr((R)c.a_balance) * (de * de - pm));
        }
        if (c.con_sustento) guarda_si(habia, Z(COBRADO, 0), menor(vr((R)c.E_eq), mayor(carga(Z(COBRADO, 0)) + de, cero)));
        guarda(Z(BALANCE, 0), bal);
        guarda(Z(E_PREVIA, 0), e);
        guarda(I(HAY_E, 0), vi(1));

        vr prevista = mayor(hambre(e), hambre(e + vr((R)c.tau) * bal));
        mf sigue = pend <= vi(0);
        if (c.con_sueno) {
            // la energía llena, ahora y la que trae el balance propio, y sin racha en juego
            mf racha = valido & (carga(I(HAY_PREVIO, 0)) != vi(0)) & (mayor_pred() == simbolo);
            mf ini = sigue & (carga(I(ALARMA, 0)) != vi(0)) & a32(no(prevista > cero)) & no(racha);
            vi falta = vi((int32_t)c.max_repasos) - carga(I(REP_ALARMA, 0));
            pend = si(ini, si(falta < vi((int32_t)c.bloque), falta, vi((int32_t)c.bloque)), pend);
            guarda(I(PENDIENTES, 0), pend);
            cuenta(Q_suenos, uno_si(ini));
            mf duerme = no(sigue) | ini;
            if (alguno(duerme)) dormir_paso(duerme, spk, syn);
            sigue = no(duerme);
        }
        mf val = sigue & valido & (carga(I(HAY_PREVIO, 0)) != vi(0));
        mr v_ = ar(val);
        vr pred(cero);
        for (int i = 0; i < 4; i++) pred = si(ar(simbolo == vi(i)), carga(Z(PRED, i)), pred);
        vr err = uno - pred, er = carga(Z(ERR, 0)), le = carga(Z(ERR_LENTO, 0));
        er = si(v_, er + vr((R)c.a_error) * (err - er), er);
        le = si(v_, le + vr((R)c.a_lento) * (err - le), le);
        guarda(Z(ERR, 0), er);
        guarda(Z(ERR_LENTO, 0), le);
        vr dif = er - le;
        mf ap = carga(I(APRENDIENDO, 0)) != vi(0);
        mf quieto = a32((er < vr((R)c.theta)) & (valor_abs(dif) < vr((R)c.delta)));
        mf salta = a32((er > vr((R)(c.theta + c.delta))) | (dif > vr((R)c.delta)));
        ap = si_m(val, si_m(ap, no(quieto), salta), ap);
        guarda(I(APRENDIENDO, 0), si(ap, 1, 0));
        cuenta(Q_modo_aprender, uno_si(val & ap));
        cuenta(Q_validos, uno_si(val));
        vr p = mayor(prevista, si(ar(ap), uno, menor(vr((R)c.kappa) * er, uno)));
        p = si(ar(pasos <= vi((int32_t)c.periodo_critico)), uno, p);
        cuenta(Q_compuerta, val, d_de(p));
        mf ev = val & a32(p > cero);
        mf sortea = ev & a32(p < uno);
        if (alguno(sortea)) CARRILES(v, sortea) if (Vida::uniforme(azar(AZ_EVENTO, v)) >= (double)en(p, v)) pon_m(ev, v, false);
        if (alguno(ev)) evento(ev, simbolo, err, pasos, spk, syn);
        if (c.con_profundidad) guarda(I(P_VALIA, 0), si(valido & hubo, 1, 0));
    }
    DENTRO_ vi mayor_pred() const {
        vr m = carga(Z(PRED, 0));
        vi j(0);
        for (int i = 1; i < 4; i++) {
            vr v = carga(Z(PRED, i));
            mr g = v > m;
            m = si(g, v, m);
            j = si(a32(g), vi(i), j);
        }
        return j;
    }
#ifdef LOTE_PLACA
    DENTRO_ static bool si_m(bool m, bool a, bool b_) { return m ? a : b_; }
#else
    DENTRO_ static mf si_m(mf m, mf a, mf b_) { return (m & a) | (no(m) & b_); }
#endif

    // El evento de plasticidad: la corteza aprende con la percepción anterior y el símbolo que llegó.
    DENTRO_ void evento(mf m, vi simbolo, vr err, vi pasos, vd& spk_, vd& syn_) const {
        const float* e = F(ACT, 0);
        vd spk = spikes(e), syn(0.0);
        cuenta(Q_spk_aprender, m, spk);
        cuenta(Q_eventos, uno_si(m));
        if (c.con_sueno) {
            vi activas((int32_t)c.k_dg);
            for (int i = 0; i < q.ns; i++) activas = activas + si(carga(EN(e, i)) != vf(0.0f), 1, 0);
            cuenta(Q_spk_giro, m, redondea(vd(c.k_spk * (double)c.k_dg)));
            CARRILES(v, m) {
                if (observar(v, en(simbolo, v))) D(CUENTA, Q_syn_guardar)[v] += (double)en(activas, v);
                error_real(v, en(simbolo, v), en(err, v));
            }
        }
        mf hay_mas = no(m) & m;
        if (c.con_siguiente) {
            hay_mas = m & (carga(I(P_PASO, 0)) == pasos - vi(1)) & (carga(I(P_VALIA, 0)) != vi(0));
            if (alguno(hay_mas)) {
                vr act;
                vd n;
                llega_lo_que_viene(hay_mas, act, n);
                vd s_ = si(a64(hay_mas), redondea(vd(c.k_spk) * d_de(act)), vd(0.0));
                spk = spk + s_;
                syn = syn + n;
                cuenta(Q_spk_aprender, s_);
                cuenta(Q_spk_siguiente, s_);
                cuenta(Q_syn_red, hay_mas, n);
                cuenta(Q_syn_siguiente, hay_mas, n);
                cuenta(Q_eventos_siguiente, uno_si(hay_mas));
            }
            guarda_si(m, I(P_PASO, 0), pasos);
            for (int i = 0; i < q.e0[q.L] + 4; i++) guarda_si(m, F(P_ACT, i), carga(EN(e, i)));
        }
        deltas(e, simbolo, F(T_D, 0));
        vd lat(0.0);
        plasticidad(m, e, true, hay_mas, lat, syn);
        cuenta(Q_spk_aprender, m, lat);
        spk = spk + lat;
        spk_ = spk_ + si(a64(m), spk, vd(0.0));
        syn_ = syn_ + si(a64(m), syn, vd(0.0));
        if (c.con_sueno) {
            vi desde = carga(I(DESDE, 0)) + si(m, 1, 0);
            mf toca = m & (desde >= vi((int32_t)c.n_sonda));
            guarda(I(DESDE, 0), si(toca, vi(0), desde));
            if (alguno(toca)) sondear(toca, spk_);
        }
    }

    // Percibe T_X. Devuelve el valor del estado.
    // Un paso del crítico de lo desconocido, en los carriles de m; en los demás, que duermen, olvida dónde estaba.
    DENTRO_ void conocer(mf m, vd& syn) const {
        const vr cero((R)0), uno((R)1), piso((R)1e-9), res((R)c.resolucion), gl((R)(c.gamma * c.lam));
        const mr m_ = ar(m);
        const int ns = q.ns;
        const float* e = F(ACT, 0);
        R *z = Z(T_XZ, 0), *u = Z(X_U, 0), *hu = Z(X_E, 0);
        vr s_ = mayor(suma<vr>(ns, [=] FN_LAMBDA(int i) { return r_de(carga(EN(e, i))); }), piso);
        for (int i = 0; i < ns; i++) guarda(EN(z, i), r_de(carga(EN(e, i))) / s_);
        mf sigue = m & (carga(I(X_HAY, 0)) != vi(0));
        mr sg = ar(sigue);
        vr delta = si(sg, vr((R)c.gamma) * ddot(z, u, ns) - carga(Z(X_V, 0)), si(m_, carga(Z(X_D, 0)), cero));
        guarda(Z(X_D, 0), delta);
        vr k = vr((R)c.eta_critico) * delta / si(sg, carga(Z(X_P, 0)), uno);
        vi cambian(0);
        for (int i = 0; i < ns; i++) {
            vr d = k * carga(EN(hu, i));
            mr si_ = sg & (valor_abs(d) >= res);
            guarda_si(sg, EN(u, i), acota(carga(EN(u, i)) + si(si_, d, cero), cero, uno));
            cambian = cambian + si(a32(si_), 1, 0);
        }
        vd n = d_de(cambian);
        syn = syn + n;
        cuenta(Q_syn_desconocido, n);
        for (int i = 0; i < ns; i++) guarda_si(m_, EN(hu, i), gl * carga(EN(hu, i)) + carga(EN(z, i)));
        guarda_si(m_, Z(X_P, 0), mayor(ddot(z, z, ns), piso));
        vr v = ddot(z, u, ns);
        guarda_si(m_, Z(X_V, 0), v);
        guarda(I(X_HAY, 0), si(m, 1, 0));
        cuenta(Q_delta_u_abs, m, d_de(valor_abs(delta)));
        cuenta(Q_valor_desconocido, m, d_de(v));
    }
    // Las preferencias de explorar aprenden del cambio de lo desconocido.
    DENTRO_ void aprender_a_explorar(mr m, vr ganancia, vr norma, vd& syn) const {
        const vr cero((R)0), res((R)c.resolucion), tau((R)c.tau_explorar);
        vr du = acota(vr((R)c.explorar) * carga(Z(X_D, 0)), vr((R)-5), vr((R)5));
        vr k = vr((R)c.eta_actor) * ganancia * du / norma;
        R* w = Z(X_W, 0);
        const R* e = Z(EA, 0);
        vi cambian(0);
        for (int i = 0; i < (int)c.n_acc * q.nf; i++) {
            vr wi = carga(EN(w, i)), d = -wi / tau + k * carga(EN(e, i));
            mr si_ = m & (valor_abs(d) >= res);
            guarda(EN(w, i), wi + si(si_, d, cero));
            cambian = cambian + si(a32(si_), 1, 0);
        }
        vd n = d_de(cambian);
        syn = syn + n;
        cuenta(Q_syn_explorar, n);
    }
    // Cuánto explorar ahora y hacia dónde: suma el sesgo a los logits.
    DENTRO_ void explorar(mf m, R* logit) const {
        const vr cero((R)0), uno((R)1);
        const int na = (int)c.n_acc;
        vr bal = carga(Z(BALANCE, 0)), n = acota(vr((R)-c.tau) * bal / vr((R)c.E_eq), cero, uno);
        if (c.con_silencio) {
            vr pm = carga(Z(POT_MOV, 0));
            mr hay = pm > cero;
            vr s_ = si(hay, bal * bal / si(hay, pm, uno), cero);
            cuenta(Q_silencio, m, d_de(s_));
            n = n * s_;
        }
        if (c.con_sustento) n = si(carga(Z(COBRADO, 0)) > cero, cero, n);
        R* b_ = Z(T_SES, 0);
        dgemv(Z(X_W, 0), Z(PHI, 0), na, q.nf, b_);
        for (int i = 0; i < na; i++) guarda(EN(b_, i), carga(EN(b_, i)) * n);
        const R* f = b_;
        vr media = suma<vr>(na, [=] FN_LAMBDA(int i) { return carga(EN(f, i)); }) / vr((R)na), alto(-(R)INFINITY);
        for (int i = 0; i < na; i++) {
            vr b1 = carga(EN(b_, i)) - media;
            guarda(EN(logit, i), carga(EN(logit, i)) + b1);
            alto = mayor(alto, valor_abs(b1));
        }
        cuenta(Q_necesidad_explorar, m, d_de(n));
        cuenta(Q_sesgo_explorar, m, d_de(alto));
    }

    DENTRO_ vr percibir(vd& spk, vd& syn) const {
        mf m = carga(I(PENDIENTES, 0)) <= vi(0);
        mr m_ = ar(m);
        guarda(I(HAY_PREVIO, 0), si(m, 1, 0));
        const R* x = Z(T_X, 0);
        // la que duerme no percibe: su actividad de antes no se vuelve a usar, porque hay_previo queda en 0
        for (int i = 0; i < q.ns; i++) guarda(F(ACT, i), acota(f_de(carga(EN(x, i))), vf(0.0f), vf(1.0f)));
        if (c.con_explorar) conocer(m, syn);
        propagar(F(ACT, 0));
        vd s_ = si(a64(m), spikes(F(ACT, 0)), vd(0.0));
        spk = spk + s_;
        cuenta(Q_spk_percibir, s_);
        const float* o = F(ACT, q.e0[q.L]);
        vr total = vr(0.0f) + (((vr(-0.0f) + r_de(carga(o))) + r_de(carga(EN(o, 1)))) + r_de(carga(EN(o, 2)))) + r_de(carga(EN(o, 3)));
        for (int i = 0; i < 4; i++)
            guarda_si(m_, Z(PRED, i), (r_de(carga(EN(o, i))) + vr((R)c.eps_pred)) / (total + vr((R)(4.0 * c.eps_pred))));
        int n = (int)c.n_entrada;
        vr norma = raiz(ddot(x, x, n)) + vr((R)1e-9);
        for (int i = 0; i < n; i++) guarda_si(m_, Z(PHI, i), vr((R)3) * (carga(EN(x, i)) / norma));
        for (int i = n; i < q.nf; i++) guarda_si(m_, Z(PHI, i), vr((R)c.escala) * r_de(carga(F(ACT, q.e0[1] + i - n))));
        vr v = si(m_, ddot(Z(WC, 0), Z(PHI, 0), q.nf), carga(Z(VALOR, 0)));
        guarda(Z(VALOR, 0), v);
        return v;
    }
    DENTRO_ vi ajustar(mr m, R* w, const R* e, int n, vr k) const {
        const vr res((R)c.resolucion), cero((R)0);
        vi cambian(0);
        for (int i = 0; i < n; i++) {
            vr d = k * carga(EN(e, i));
            mr si_ = m & (valor_abs(d) >= res);
            guarda(EN(w, i), carga(EN(w, i)) + si(si_, d, cero));
            cambian = cambian + si(a32(si_), 1, 0);
        }
        return cambian;
    }
    DENTRO_ void aprender(mf m, vr delta, vr ganancia, vd& syn) const {
        delta = acota(delta, vr((R)-5), vr((R)5));
        mr despierta = ar(m & (carga(I(PENDIENTES, 0)) <= vi(0))), m_ = despierta & (delta != vr((R)0));
        vr norma = vr((R)1) + ddot(Z(PHI, 0), Z(PHI, 0), q.nf);
        if (c.con_explorar) aprender_a_explorar(despierta, ganancia, norma, syn);
        vr k = ganancia * delta / norma;
        vd n = d_de(ajustar(m_, Z(WC, 0), Z(EC, 0), q.nf, vr((R)c.eta_critico) * k)) +
               d_de(ajustar(m_, Z(WA, 0), Z(EA, 0), (int)c.n_acc * q.nf, vr((R)c.eta_actor) * k));
        syn = syn + n;
        cuenta(Q_syn_lectura, n);
    }
    DENTRO_ vi actuar(vr temperatura) const {
        int na = (int)c.n_acc, nf = q.nf;
        mf m = carga(I(PENDIENTES, 0)) <= vi(0);
        mr m_ = ar(m);
        R *logit = Z(T_LOGIT, 0), *pi = Z(T_PI, 0);
        dgemv(Z(WA, 0), Z(PHI, 0), na, nf, logit);
        for (int i = 0; i < na; i++) guarda(EN(logit, i), carga(EN(logit, i)) + vr((R)0));
        if (c.con_explorar) explorar(m, logit);
        vr t_ = mayor(temperatura, vr((R)1e-3)), alto(-(R)INFINITY);
        for (int i = 0; i < na; i++) {
            vr z = carga(EN(logit, i)) / t_;
            guarda(EN(pi, i), z);
            alto = mayor(alto, z);
        }
        for (int i = 0; i < na; i++) guarda(EN(pi, i), exp_(carga(EN(pi, i)) - alto));
        const R* pi_ = pi;
        vr total = suma<vr>(na, [=] FN_LAMBDA(int i) { return carga(EN(pi_, i)); });
        vr u((R)0);
        CARRILES(v, m) pon(u, v, (R)(Vida::uniforme(azar(AZ_ACTOR, v)) * (1.0 - 1e-12)));
        vr acum((R)0);
        vi a(na - 1);
        mf falta = m;
        for (int i = 0; i < na; i++) {
            vr p = carga(EN(pi, i)) / total;
            guarda(EN(pi, i), p);
            acum = i == 0 ? p : acum + p;
            mf es = falta & a32(acum >= u);
            a = si(es, vi(i), a);
            falta = falta & no(es);
        }
        vr gl((R)(c.gamma * c.lam));
        for (int j = 0; j < nf; j++) guarda_si(m_, Z(EC, j), carga(Z(EC, j)) * gl + carga(Z(PHI, j)));
        for (int i = 0; i < na; i++) {
            vr k = si(ar(a == vi(i)), vr((R)1), vr((R)0)) - carga(EN(pi, i));
            for (int j = 0; j < nf; j++) guarda_si(m_, Z(EA, i * nf + j), carga(Z(EA, i * nf + j)) * gl + k * carga(Z(PHI, j)));
        }
        vi antes = carga(I(A_PREV, 0));
        guarda(I(A_PREV, 0), si(m, a, antes));
        return si(m, a, c.reposo >= 0 ? vi((int32_t)c.reposo) : antes);
    }

#include "mundos.h"

    // ------------------------------------------------------------------ un paso: mira, aprende, elige y vive
    DENTRO_ void paso() const {
        const vr cero((R)0), uno((R)1);
        vr e = r_de(carga(D(ENERGIA, 0)));
        vr dn = potencia(potencia(valor_abs(vr((R)c.E_eq) - e), vr((R)c.imp_n)), vr((R)(1.0 / c.imp_m)));
        vr dp = si(ar(carga(I(HAY_IMPULSO, 0)) != vi(0)), carga(Z(IMPULSO, 0)), dn);
        guarda(Z(IMPULSO, 0), dn);
        guarda(I(HAY_IMPULSO, 0), vi(1));
        vr r = vr((R)c.g_recompensa) * menor(dp - dn, dp), ham = hambre(e);
        vr ev = carga(Z(EMO_V, 0)), ea = carga(Z(EMO_A, 0));
        ev = ev + (tanh_(r) - ev) / vr((R)c.tau_valencia);
        ea = ea + (menor(valor_abs(r), vr((R)5)) - ea) / vr((R)c.tau_activacion);
        guarda(Z(EMO_V, 0), ev);
        guarda(Z(EMO_A, 0), ea);
        vd spk, syn;
        mf hay;
        vi s_ = simbolo(hay);
        resultado(si(hay, s_, vi(0)), hay, ham, e, spk, syn);
        int n = (int)c.n_entrada;
        for (int i = 0; i < n - 1; i++) guarda(Z(T_X, i), cero);
        codificar(carga(I(ACCION, 0)));
        guarda(Z(T_X, n - 2), ham);
        guarda(Z(T_X, n - 1), uno);
        vr v = percibir(spk, syn);
        vr gan = uno + vr((R)c.k_plast_activacion) * ea;
        aprender(carga(I(HAY_V, 0)) != vi(0), r + vr((R)c.gamma) * v - carga(Z(V_PREV, 0)), gan, syn);
        guarda(Z(V_PREV, 0), v);
        guarda(I(HAY_V, 0), vi(1));
        vr caida = mayor(-ev, cero);
        vr temp = acota(vr((R)c.temperatura) * exp_(vr((R)c.k_temp_valencia) * caida * vr((R)5) - vr((R)c.k_temp_activacion) * ea), vr((R)0.05), vr((R)3));
        vi a = actuar(temp);
        guarda(I(ACCION, 0), a);
        guarda(D(SPK_T, 0), carga(D(SPK_T, 0)) + spk);
        guarda(D(SYN_T, 0), carga(D(SYN_T, 0)) + syn);
        vivir_un_paso(a, spk, syn);
        mf cae = (carga(I(T_SIN, 0)) == vi(0)) & a32(carga(D(ENERGIA, 0)) <= vd(0.0));
        guarda_si(cae, I(T_SIN, 0), carga(I(PASOS, 0)));
    }
};
