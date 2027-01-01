// Las cuentas del motor grande en CPU, un hilo: para comparar con el núcleo y para usarlo sin placa.
//   g++ -std=c++17 -O3 -march=native -ffast-math -fPIC -shared -o libgrande_cpu.so cpu.cpp
#include "grande.h"
#include <cstdlib>
#include <set>

struct Cpu {
    std::set<real*> mio;
    real* reservar(size_t n) {
        real* p = (real*)aligned_alloc(64, (n * sizeof(real) + 63) / 64 * 64 + 64);
        memset(p, 0, n * sizeof(real));
        return mio.insert(p), p;
    }
    void soltar(real* p) { mio.erase(p), free(p); }
    void soltar_todo() { for (real* p : mio) free(p); mio.clear(); }
    void subir(real* a, const float* de, size_t n) { for (size_t i = 0; i < n; i++) a[i] = de[i]; }
    void bajar(float* a, const real* de, size_t n) { for (size_t i = 0; i < n; i++) a[i] = (float)de[i]; }
    void copiar(real* a, const real* de, size_t n) { memmove(a, de, n * sizeof(real)); }
    template <class F> void para(i64 n, F f) {
#pragma GCC ivdep
        for (i64 i = 0; i < n; i++) f(i);
    }
    template <class F> void sumar(i64 n, F f, real* d) {
        double s = 0.0;
        for (i64 i = 0; i < n; i++) s += f(i);
        *d = (real)s;
    }
    template <class F> void para2(i64 m, i64 n, F f) {
        for (i64 i = 0; i < m; i++)
#pragma GCC ivdep
            for (i64 j = 0; j < n; j++) f(i, j);
    }
    template <class F> void sumar2(i64 m, i64 n, F f, real* d) {
        double s = 0.0;
        for (i64 i = 0; i < m; i++) {
            real t = 0.0f;
#pragma GCC ivdep
            for (i64 j = 0; j < n; j++) t += f(i, j);
            s += t;
        }
        *d = (real)s;
    }
    void por(int m, int n, const real* a, const real* x, real* y) {
        for (int i = 0; i < m; i++) {
            const real* f = a + (size_t)i * n;
            real s = 0.0f;
            for (int j = 0; j < n; j++) s += f[j] * x[j];
            y[i] = s;
        }
    }
    // y = x A, con A de m filas de n
    void por_t(int m, int n, const real* a, const real* x, real* y) {
        memset(y, 0, (size_t)n * sizeof(real));
        for (int i = 0; i < m; i++) {
            const real *f = a + (size_t)i * n, v = x[i];
            for (int j = 0; j < n; j++) y[j] += v * f[j];
        }
    }
    void filas(int m, int n, const real* a, real* y) {
        for (int i = 0; i < m; i++) {
            const real* f = a + (size_t)i * n;
            real s = 0.0f;
            for (int j = 0; j < n; j++) s += f[j] * f[j];
            y[i] = s;
        }
    }
    // c (m x n) = op(a) op(b), con k en el medio; ta: a está traspuesta (k x m); tb: b está traspuesta (n x k)
    void producto(int m, int k, int n, const real* a, const real* b, real* c, bool ta, bool tb) {
        memset(c, 0, (size_t)m * n * sizeof(real));
        for (int i = 0; i < m; i++) {
            real* fc = c + (size_t)i * n;
            if (tb) {
                for (int j = 0; j < n; j++) {
                    const real *fa = a + (size_t)i * k, *fb = b + (size_t)j * k;
                    real s = 0.0f;
                    for (int t = 0; t < k; t++) s += fa[t] * fb[t];
                    fc[j] = s;
                }
            } else {
                for (int t = 0; t < k; t++) {
                    const real v = ta ? a[(size_t)t * m + i] : a[(size_t)i * k + t], *fb = b + (size_t)t * n;
                    for (int j = 0; j < n; j++) fc[j] += v * fb[j];
                }
            }
        }
    }
    void resolver(int k, const real* a, real* y) {
        for (int i = 1; i < k; i++) {
            const real* f = a + (size_t)i * k;
            real s = 0.0f;
            for (int j = 0; j < i; j++) s += f[j] * y[j];
            y[i] -= s;
        }
    }
};
GR_ENTRADAS(Cpu)
