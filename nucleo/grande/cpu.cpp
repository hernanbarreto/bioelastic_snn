// Las cuentas del motor grande en CPU, un hilo: para comparar con el núcleo y para usarlo sin placa.
//   g++ -std=c++17 -O3 -march=native -ffast-math -fPIC -shared -o libgrande_cpu.so cpu.cpp
#include "grande.h"
#include <cstdlib>
#include <set>

struct Cpu {
    std::set<float*> mio;
    float* reservar(size_t n) {
        float* p = (float*)aligned_alloc(64, (n * 4 + 63) / 64 * 64 + 64);
        memset(p, 0, n * 4);
        return mio.insert(p), p;
    }
    void soltar(float* p) { mio.erase(p), free(p); }
    void soltar_todo() { for (float* p : mio) free(p); mio.clear(); }
    void subir(float* a, const float* de, size_t n) { memcpy(a, de, n * 4); }
    void bajar(float* a, const float* de, size_t n) { memcpy(a, de, n * 4); }
    void copiar(float* a, const float* de, size_t n) { memmove(a, de, n * 4); }
    template <class F> void para(i64 n, F f) {
#pragma GCC ivdep
        for (i64 i = 0; i < n; i++) f(i);
    }
    template <class F> void sumar(i64 n, F f, float* d) {
        double s = 0.0;
        for (i64 i = 0; i < n; i++) s += f(i);
        *d = (float)s;
    }
    void por(int m, int n, const float* a, const float* x, float* y) {
        for (int i = 0; i < m; i++) {
            const float* f = a + (size_t)i * n;
            float s = 0.0f;
            for (int j = 0; j < n; j++) s += f[j] * x[j];
            y[i] = s;
        }
    }
    // y = x A, con A de m filas de n
    void por_t(int m, int n, const float* a, const float* x, float* y) {
        memset(y, 0, (size_t)n * 4);
        for (int i = 0; i < m; i++) {
            const float *f = a + (size_t)i * n, v = x[i];
            for (int j = 0; j < n; j++) y[j] += v * f[j];
        }
    }
    void filas(int m, int n, const float* a, float* y) {
        for (int i = 0; i < m; i++) {
            const float* f = a + (size_t)i * n;
            float s = 0.0f;
            for (int j = 0; j < n; j++) s += f[j] * f[j];
            y[i] = s;
        }
    }
    // c (m x n) = op(a) op(b), con k en el medio; ta: a está traspuesta (k x m); tb: b está traspuesta (n x k)
    void producto(int m, int k, int n, const float* a, const float* b, float* c, bool ta, bool tb) {
        memset(c, 0, (size_t)m * n * 4);
        for (int i = 0; i < m; i++) {
            float* fc = c + (size_t)i * n;
            if (tb) {
                for (int j = 0; j < n; j++) {
                    const float *fa = a + (size_t)i * k, *fb = b + (size_t)j * k;
                    float s = 0.0f;
                    for (int t = 0; t < k; t++) s += fa[t] * fb[t];
                    fc[j] = s;
                }
            } else {
                for (int t = 0; t < k; t++) {
                    const float v = ta ? a[(size_t)t * m + i] : a[(size_t)i * k + t], *fb = b + (size_t)t * n;
                    for (int j = 0; j < n; j++) fc[j] += v * fb[j];
                }
            }
        }
    }
    void resolver(int k, const float* a, float* y) {
        for (int i = 1; i < k; i++) {
            const float* f = a + (size_t)i * k;
            float s = 0.0f;
            for (int j = 0; j < i; j++) s += f[j] * y[j];
            y[i] -= s;
        }
    }
};
GR_ENTRADAS(Cpu)
