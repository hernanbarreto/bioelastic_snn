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
        for (int k = 0; k < 8; k++) c[k] = vf(0.0f);
        if (modo == 0) {
            if (nb & 4) {
                for (int k = 0; k < 4; k++) c[k] = fm(carga(EN(a, k)), carga(EN(x, k)), vf(0.0f));
                i = 4;
            }
            for (; i < nb; i += 8)
                for (int k = 0; k < 8; k++) c[k] = fm(carga(EN(a, i + k)), carga(EN(x, i + k)), c[k]);
        } else if (modo == 1) {
            for (; i < nb; i += 4)
                for (int k = 0; k < 4; k++) c[k] = c[k] + carga(EN(a, i + k)) * carga(EN(x, i + k));
        } else {
            if (nb & 4) {
                for (int k = 0; k < 4; k++) c[k] = c[k] + carga(EN(a, k)) * carga(EN(x, k));
                i = 4;
            }
            for (; i < nb; i += 8)
                for (int k = 0; k < 8; k++) c[k] = c[k] + carga(EN(a, i + k)) * carga(EN(x, i + k));
        }
        if (modo != 1)
            for (int k = 0; k < 4; k++) c[k] = c[k] + c[k + 4];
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
        for (int k = 0; k < 4; k++) c[k] = vr(0.0f);
        if (modo == 0) {
            for (int i = 0; i < nb; i += 4)
                for (int k = 0; k < 4; k++) c[k] = fm(carga(EN(a, i + k)), carga(EN(x, i + k)), c[k]);
        } else if (modo == 1) {
            for (int i = 0; i < nb; i += 2)
                for (int k = 0; k < 2; k++) c[k] = c[k] + carga(EN(a, i + k)) * carga(EN(x, i + k));
        } else {
            for (int i = 0; i < nb; i += 4)
                for (int k = 0; k < 4; k++) c[k] = c[k] + carga(EN(a, i + k)) * carga(EN(x, i + k));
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
        for (int k = 0; k < 16; k++) c[k] = vr(0.0f);
        for (int i = 0; i < nb; i += 16)
            for (int k = 0; k < 16; k++) c[k] = fm(carga(EN(x, i + k)), carga(EN(y, i + k)), c[k]);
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
        for (int k = 0; k < 32; k++) c[k] = vf(0.0f);
        for (int i = 0; i < nb; i += 32)
            for (int k = 0; k < 32; k++) c[k] = fm(carga(EN(x, i + k)), carga(EN(y, i + k)), c[k]);
        for (int k = 0; k < 4; k++)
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
        for (int k = 0; k < 8; k++) r[k] = f(a + k);
        int i = 8, m = n - n % 8;
        for (; i < m; i += 8)
            for (int k = 0; k < 8; k++) r[k] = r[k] + f(a + i + k);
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

// y = A @ x en f32 con m múltiplo de 4 (el giro dentado).
FN void giro(const float* a, const float* x, int m, int n, float* y) {
    int nb = n & ~3, r = n - nb;
    for (int j = 0; j < m; j++, a += n) {
        float t;
#if !defined(LOTE_PLACA) && defined(__AVX2__) && defined(__FMA__)
        __m256 c = _mm256_setzero_ps();
        int i = 0;
        if (nb & 4) c = _mm256_zextps128_ps256(_mm_fmadd_ps(_mm_loadu_ps(a), _mm_loadu_ps(x), _mm_setzero_ps())), i = 4;
        for (; i < nb; i += 8) c = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(x + i), c);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps(c, 1));
        s = _mm_hadd_ps(s, s);
        t = _mm_cvtss_f32(_mm_hadd_ps(s, s));
#else
        float c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int i = 0;
        if (nb & 4) {
            for (int k = 0; k < 4; k++) c[k] = fma1(a[k], x[k], 0.0f);
            i = 4;
        }
        for (; i < nb; i += 8)
            for (int k = 0; k < 8; k++) c[k] = fma1(a[i + k], x[i + k], c[k]);
        t = ((c[0] + c[4]) + (c[1] + c[5])) + ((c[2] + c[6]) + (c[3] + c[7]));
#endif
        const float *p = a + nb, *q = x + nb;
        y[j] = r == 0 ? t : r == 1 ? t + p[0] * q[0] : r == 2 ? t + (p[0] * q[0] + p[1] * q[1]) : t + ((p[0] * q[0] + p[1] * q[1]) + p[2] * q[2]);
    }
}
FN void cadena(const float* a, const float* b, int k, int n, int de, int a_, float* c) {
    for (int j = de; j < a_; j++) c[j] = 0.0f;
    for (int t = 0; t < k; t++)
        for (int j = de; j < a_; j++) c[j] = fma1(a[t], b[t * n + j], c[j]);
}
FN void cadena_doble(const float* a, const float* b, int k, int n, int de, int a_, float* c) {
    int k8 = k & ~7;
    for (int j = de; j < a_; j += 8) {
        float p[8] = {0, 0, 0, 0, 0, 0, 0, 0}, q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int t = 0; t < k8; t += 2) {
            for (int i = 0; i < 8; i++) p[i] = fma1(a[t], b[t * n + j + i], p[i]);
            for (int i = 0; i < 8; i++) q[i] = fma1(a[t + 1], b[(t + 1) * n + j + i], q[i]);
        }
        for (int t = k8; t < k; t++)
            for (int i = 0; i < 8; i++) p[i] = fma1(a[t], b[t * n + j + i], p[i]);
        for (int i = 0; i < 8; i++) c[j + i] = p[i] + q[i];
    }
}
// c = A @ B, con A (m x k) y B (k x n), k y n menores que 320.
FN void sgemm(const float* a, const float* b, int m, int k, int n, float* c) {
    int q = n / 8, doce = m - m % 12, cuatro = doce + (m - doce) / 4 * 4;
    for (int i = 0; i < m; i++, a += k, c += n) {
        if (i < doce) {
            bool baja = i % 12 < 6, ultimo = q >= 2 && baja == (q % 2 == 0);
            int de = q >= 2 && baja ? 8 : 0, a_ = ultimo ? 8 * (q - 1) : n;
            cadena(a, b, k, n, de, a_ > de ? a_ : de, c);
            if (de) cadena_doble(a, b, k, n, 0, 8, c);
            if (ultimo) {
                cadena_doble(a, b, k, n, 8 * (q - 1), 8 * q, c);
                cadena(a, b, k, n, 8 * q, n, c);
            }
        } else if (i < cuatro) {
            cadena_doble(a, b, k, n, 0, 8 * q, c);
            cadena(a, b, k, n, 8 * q, n, c);
        } else {
            cadena(a, b, k, n, 0, n, c);
        }
    }
}
