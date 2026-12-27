// Productos con el orden de sumas de nucleo/tasas/src/blas.rs (el de OpenBLAS en Haswell). Los primeros van por paquetes, sobre arreglos
// entretejidos: cada carril hace la misma cuenta que el núcleo con su vida. Los últimos son de una sola vida, sobre arreglos contiguos.
#pragma once
#include "mate.h"

#define EN(p, i) ((p) + (size_t)(i) * A)

// ---- por paquetes
FN vf resto32(vf y, const float* a, const float* x, int r) {
    if (r == 0) return y;
    if (r == 1) return y + carga(a) * carga(x);
    vf s = carga(a) * carga(x) + carga(EN(a, 1)) * carga(EN(x, 1));
    if (r == 2) return y + s;
    return y + (s + carga(EN(a, 2)) * carga(EN(x, 2)));
}
// Una fila de sgemv_t; `modo` es el camino que le toca en OpenBLAS: 0 si va en un grupo de 4 filas, 1 si en el de 2, 2 si va sola.
FN int modo_de(int j, int m) { return j < (m & ~3) ? 0 : ((m & 2) && j < (m & ~3) + 2) ? 1 : 2; }
FN vf fila32(const float* a, const float* x, int n, int modo) {
    int nb = n & ~3, i = 0;
    vf t(0.0f);
    if (nb) {
        vf c[8];
        ABRE for (int k = 0; k < 8; k++) c[k] = vf(0.0f);
        if (modo == 0) {
            if (nb & 4) {
                ABRE for (int k = 0; k < 4; k++) c[k] = fm(carga(EN(a, k)), carga(EN(x, k)), vf(0.0f));
                i = 4;
            }
            for (; i < nb; i += 8)
                ABRE for (int k = 0; k < 8; k++) c[k] = fm(carga(EN(a, i + k)), carga(EN(x, i + k)), c[k]);
        } else if (modo == 1) {
            for (; i < nb; i += 4)
                ABRE for (int k = 0; k < 4; k++) c[k] = c[k] + carga(EN(a, i + k)) * carga(EN(x, i + k));
        } else {
            if (nb & 4) {
                ABRE for (int k = 0; k < 4; k++) c[k] = c[k] + carga(EN(a, k)) * carga(EN(x, k));
                i = 4;
            }
            for (; i < nb; i += 8)
                ABRE for (int k = 0; k < 8; k++) c[k] = c[k] + carga(EN(a, i + k)) * carga(EN(x, i + k));
        }
        if (modo != 1)
            ABRE for (int k = 0; k < 4; k++) c[k] = c[k] + c[k + 4];
        t = (c[0] + c[1]) + (c[2] + c[3]);
    }
    return resto32(t, EN(a, nb), EN(x, nb), n - nb);
}
FN void sgemv(const float* a, const float* x, int m, int n, float* y) {
    for (int j = 0; j < m; j++) guarda(EN(y, j), fila32(EN(a, j * n), x, n, modo_de(j, m)));
}

FN vr fila64(const R* a, const R* x, int n, int modo) {
    int nb = n & ~3, r = n - nb;
    vr y(0.0f);
    if (nb) {
        vr c[4];
        ABRE for (int k = 0; k < 4; k++) c[k] = vr(0.0f);
        if (modo == 0) {
            for (int i = 0; i < nb; i += 4)
                ABRE for (int k = 0; k < 4; k++) c[k] = fm(carga(EN(a, i + k)), carga(EN(x, i + k)), c[k]);
        } else if (modo == 1) {
            for (int i = 0; i < nb; i += 2)
                ABRE for (int k = 0; k < 2; k++) c[k] = c[k] + carga(EN(a, i + k)) * carga(EN(x, i + k));
        } else {
            for (int i = 0; i < nb; i += 4)
                ABRE for (int k = 0; k < 4; k++) c[k] = c[k] + carga(EN(a, i + k)) * carga(EN(x, i + k));
        }
        y = y + (modo == 1 ? c[0] + c[1] : (c[0] + c[2]) + (c[1] + c[3]));
    }
    a = EN(a, nb), x = EN(x, nb);
    if (r == 1) return fm(carga(a), carga(x), y);
    if (r == 0) return y;
    vr s = fm(carga(a), carga(x), carga(EN(a, 1)) * carga(EN(x, 1)));
    if (r == 3) s = fm(carga(EN(a, 2)), carga(EN(x, 2)), s);
    return y + s;
}
FN void dgemv(const R* a, const R* x, int m, int n, R* y) {
    for (int j = 0; j < m; j++) guarda(EN(y, j), fila64(EN(a, j * n), x, n, modo_de(j, m)));
}
// y = x @ A, con A de k filas de n.
FN void dgevm(const R* x, const R* a, int k, int n, R* y) {
    int nb = n & ~3;
    for (int c = 0; c < nb; c++) {
        vr v(0.0f);
        int i = 0;
        for (; i + 4 <= k; i += 4) {
            vr s = fm(carga(EN(a, (i + 2) * n + c)), carga(EN(x, i + 2)), carga(EN(a, i * n + c)) * carga(EN(x, i)));
            vr t = fm(carga(EN(a, (i + 3) * n + c)), carga(EN(x, i + 3)), carga(EN(a, (i + 1) * n + c)) * carga(EN(x, i + 1)));
            v = v + (s + t);
        }
        if (k & 2) {
            v = v + (carga(EN(a, i * n + c)) * carga(EN(x, i)) + carga(EN(a, (i + 1) * n + c)) * carga(EN(x, i + 1)));
            i += 2;
        }
        if (k & 1) v = v + carga(EN(a, i * n + c)) * carga(EN(x, i));
        guarda(EN(y, c), v);
    }
    for (int c = nb; c < n; c++) {
        vr t(0.0f);
        for (int i = 0; i < k; i++) t = t + carga(EN(a, i * n + c)) * carga(EN(x, i));
        guarda(EN(y, c), vr(0.0f) + t);
    }
}
FN vr ddot(const R* x, const R* y, int n) {
    int nb = n & ~15;
    vr s(0.0f);
    if (nb) {
        vr c[16];
        ABRE for (int k = 0; k < 16; k++) c[k] = vr(0.0f);
        for (int i = 0; i < nb; i += 16)
            ABRE for (int k = 0; k < 16; k++) c[k] = fm(carga(EN(x, i + k)), carga(EN(y, i + k)), c[k]);
        vr p = ((c[0] + c[2]) + (c[4] + c[6])) + ((c[8] + c[10]) + (c[12] + c[14]));
        vr q = ((c[1] + c[3]) + (c[5] + c[7])) + ((c[9] + c[11]) + (c[13] + c[15]));
        s = p + q;
    }
    for (int i = nb; i < n; i++) s = s + carga(EN(y, i)) * carga(EN(x, i));
    return s;
}
FN vf sdot(const float* x, const float* y, int n) {
    int nb = n & ~31;
    vf s(0.0f);
    if (nb) {
        vf c[32], r[4];
        ABRE for (int k = 0; k < 32; k++) c[k] = vf(0.0f);
        for (int i = 0; i < nb; i += 32)
            ABRE for (int k = 0; k < 32; k++) c[k] = fm(carga(EN(x, i + k)), carga(EN(y, i + k)), c[k]);
        ABRE for (int k = 0; k < 4; k++)
            r[k] = ((c[12 + k] + c[8 + k]) + (c[4 + k] + c[k])) + ((c[28 + k] + c[24 + k]) + (c[20 + k] + c[16 + k]));
        s = (r[0] + r[1]) + (r[2] + r[3]);
    }
    vd t(0.0);
    for (int i = nb; i < n; i++) t = t + d_de(carga(EN(y, i)) * carga(EN(x, i)));
    return f_de(t + d_de(s));
}
// (I + L) y = b en el lugar, con L la parte inferior de a, hasta 64 filas.
FN void resolver_unitaria(const R* a, R* b, int k) {
    for (int i = 1; i < k; i++) guarda(EN(b, i), carga(EN(b, i)) - ddot(EN(a, i * k), b, i));
}

// `np.add.reduce`: por pares, con 8 acumuladores. T es un paquete o un número suelto; f(i), el sumando i.
template <int HONDO, class T, class F> struct Tramo {
    FN_METODO T suma(int a, int n, F f) {
        if (n > 128) {
            int m = n / 2;
            m -= m % 8;
            return Tramo<HONDO - 1, T, F>::suma(a, m, f) + Tramo<HONDO - 1, T, F>::suma(a + m, n - m, f);
        }
        if (n < 8) {
            T r(-0.0f);
            for (int i = a; i < a + n; i++) r = r + f(i);
            return r;
        }
        T r[8];
        ABRE for (int k = 0; k < 8; k++) r[k] = f(a + k);
        int i = 8, m = n - n % 8;
        for (; i < m; i += 8)
            ABRE for (int k = 0; k < 8; k++) r[k] = r[k] + f(a + i + k);
        T s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) s = s + f(a + i);
        return s;
    }
};
template <class T, class F> struct Tramo<0, T, F> {
    FN_METODO T suma(int, int, F) { return T(0.0f); }
};
template <class T, class F> FN T suma(int n, F f) { return T(0.0f) + Tramo<4, T, F>::suma(0, n, f); }

// ---- de una sola vida, sobre arreglos contiguos
FN float fma1(float a, float b, float c) { return FMA32(a, b, c); }
FN float raiz1(float a) { return RAIZ32(a); }
FN double raiz1(double a) { return RAIZ64(a); }
FN double fma1(double a, double b, double c) { return FMA64(a, b, c); }

// y = A @ x en f32 (el giro dentado). A va en bloques de 16 unidades, y adentro de cada bloque por columnas: se lee de corrido y los 8 acumuladores
// de cada unidad quedan en registros. Una entrada en 0 no cambia ninguna suma, así que su columna no se lee.
CONSTANTE int BLOQUE_GIRO = 16;
FN void giro(Tira<const float> a, Tira<const float> x, int m, int n, Tira<float> y) {
    int nb = n & ~3, r = n - nb, corre = nb & 4 ? 4 : 0;
    const float x0 = r > 0 ? x[nb] : 0.0f, x1 = r > 1 ? x[nb + 1] : 0.0f, x2 = r > 2 ? x[nb + 2] : 0.0f;
#ifdef LOTE_PLACA
    for (int j = 0; j < m; j++) {
        Tira<const float> f = a + ((ptrdiff_t)(j / BLOQUE_GIRO) * BLOQUE_GIRO * n + j % BLOQUE_GIRO);
        float c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < nb; i++) {
            float v = x[i];
            if (v != 0.0f) {
                int k = (i < corre ? i : i - corre) & 7;
                c[k] = fma1(f[i * BLOQUE_GIRO], v, c[k]);
            }
        }
        float z0 = r > 0 ? f[nb * BLOQUE_GIRO] * x0 : 0.0f, z1 = r > 1 ? f[(nb + 1) * BLOQUE_GIRO] * x1 : 0.0f, z2 = r > 2 ? f[(nb + 2) * BLOQUE_GIRO] * x2 : 0.0f;
        float t = ((c[0] + c[4]) + (c[1] + c[5])) + ((c[2] + c[6]) + (c[3] + c[7]));
        y[j] = r == 0 ? t : r == 1 ? t + z0 : r == 2 ? t + (z0 + z1) : t + ((z0 + z1) + z2);
    }
#else
    // las columnas activas, juntas las de un mismo acumulador
    int activa[256], hasta[8], hay = 0;
    ABRE for (int k = 0; k < 8; k++) {
        if (k < corre && x[k] != 0.0f) activa[hay++] = k;
        for (int i = corre + k; i < nb; i += 8)
            if (x[i] != 0.0f) activa[hay++] = i;
        hasta[k] = hay;
    }
    const bool todas = hay == nb;
    for (int j = 0; j < m; j += BLOQUE_GIRO, a += (size_t)BLOQUE_GIRO * n)
        for (int de = 0; de < BLOQUE_GIRO; de += P) {
            const float* f = a + de;
            vf c[8];
            ABRE for (int k = 0; k < 8; k++) c[k] = vf(0.0f);
            if (todas) {
                for (int k = 0; k < corre; k++) c[k] = fm(carga(f + k * BLOQUE_GIRO), vf(x[k]), c[k]);
                for (int i = corre; i < nb; i += 8)
                    ABRE for (int k = 0; k < 8; k++) c[k] = fm(carga(f + (i + k) * BLOQUE_GIRO), vf(x[i + k]), c[k]);
            } else {
                for (int k = 0, h = 0; k < 8; k++) {
                    vf s(0.0f);
                    for (; h < hasta[k]; h++) s = fm(carga(f + activa[h] * BLOQUE_GIRO), vf(x[activa[h]]), s);
                    c[k] = s;
                }
            }
            vf t = ((c[0] + c[4]) + (c[1] + c[5])) + ((c[2] + c[6]) + (c[3] + c[7]));
            const float* g = f + nb * BLOQUE_GIRO;
            if (r == 1) t = t + carga(g) * vf(x0);
            else if (r == 2) t = t + (carga(g) * vf(x0) + carga(g + BLOQUE_GIRO) * vf(x1));
            else if (r == 3) t = t + ((carga(g) * vf(x0) + carga(g + BLOQUE_GIRO) * vf(x1)) + carga(g + 2 * BLOQUE_GIRO) * vf(x2));
            guarda(y + j + de, t);
        }
#endif
}
#ifndef LOTE_PLACA
template <class T, class V> FN void guarda_n(T* p, V v, int n) {
    if (n >= P) {
        guarda(p, v);
    } else {
        T t[P];
        guarda(t, v);
        for (int i = 0; i < n; i++) p[i] = t[i];
    }
}
#endif
// Una fila de un producto: c[j] = suma_t a[t] b[t][j], cada elemento una cadena de FMA en el orden de t. `salto` separa los a[t].
template <class T> FN void cadena(Tira<const T> a, int salto, Tira<const T> b, int k, int n, int de, int hasta, Tira<T> c) {
    int j = de;
#ifndef LOTE_PLACA
    typedef decltype(carga((const T*)nullptr)) V;
    for (; j + 2 * P <= hasta; j += 2 * P) {
        V x((T)0), y((T)0);
        for (int t = 0; t < k; t++) {
            V v(a[(size_t)t * salto]);
            x = fm(v, carga(b + (size_t)t * n + j), x);
            y = fm(v, carga(b + (size_t)t * n + j + P), y);
        }
        guarda(c + j, x);
        guarda(c + j + P, y);
    }
    // el resto también va por registros: lee de más, siempre adentro del bloque, y guarda solo lo suyo
    for (; j < hasta; j += P) {
        V x((T)0);
        for (int t = 0; t < k; t++) x = fm(V(a[(size_t)t * salto]), carga(b + (size_t)t * n + j), x);
        guarda_n(c + j, x, hasta - j);
    }
#endif
    for (; j < hasta; j++) {
        T x = 0;
        for (int t = 0; t < k; t++) x = fma1(a[(ptrdiff_t)t * salto], b[(ptrdiff_t)t * n + j], x);
        c[j] = x;
    }
}
// Lo mismo con dos cadenas, la de los t pares y la de los impares hasta el último múltiplo de 8.
FN void cadena_doble(Tira<const float> a, Tira<const float> b, int k, int n, int de, int hasta, Tira<float> c) {
    int k8 = k & ~7, j = de;
#ifndef LOTE_PLACA
    for (; j < hasta; j += P) {
        vf x(0.0f), y(0.0f);
        for (int t = 0; t < k8; t += 2) {
            x = fm(vf(a[t]), carga(b + (size_t)t * n + j), x);
            y = fm(vf(a[t + 1]), carga(b + (size_t)(t + 1) * n + j), y);
        }
        for (int t = k8; t < k; t++) x = fm(vf(a[t]), carga(b + (size_t)t * n + j), x);
        guarda_n(c + j, x + y, hasta - j);
    }
#endif
    for (; j < hasta; j++) {
        float x = 0.0f, y = 0.0f;
        for (int t = 0; t < k8; t += 2) {
            x = fma1(a[t], b[(ptrdiff_t)t * n + j], x);
            y = fma1(a[t + 1], b[(ptrdiff_t)(t + 1) * n + j], y);
        }
        for (int t = k8; t < k; t++) x = fma1(a[t], b[(ptrdiff_t)t * n + j], x);
        c[j] = x + y;
    }
}
// c = A @ B, con A (m x k) y B (k x n), k y n menores que 320.
FN void sgemm(Tira<const float> a, Tira<const float> b, int m, int k, int n, Tira<float> c) {
    int q = n / 8, doce = m - m % 12, cuatro = doce + (m - doce) / 4 * 4;
    for (int i = 0; i < m; i++, a = a + k, c = c + n) {
        if (i < doce) {
            bool baja = i % 12 < 6, ultimo = q >= 2 && baja == (q % 2 == 0);
            int de = q >= 2 && baja ? 8 : 0, a_ = ultimo ? 8 * (q - 1) : n;
            cadena<float>(a, 1, b, k, n, de, a_ > de ? a_ : de, c);
            if (de) cadena_doble(a, b, k, n, 0, 8, c);
            if (ultimo) {
                cadena_doble(a, b, k, n, 8 * (q - 1), 8 * q, c);
                cadena<float>(a, 1, b, k, n, 8 * q, n, c);
            }
        } else if (i < cuatro) {
            cadena_doble(a, b, k, n, 0, 8 * q, c);
            cadena<float>(a, 1, b, k, n, 8 * q, n, c);
        } else {
            cadena<float>(a, 1, b, k, n, 0, n, c);
        }
    }
}
