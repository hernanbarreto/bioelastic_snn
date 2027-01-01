// Las cuentas del motor grande en una placa de NVIDIA: UNA red repartida entre todos los hilos. Las mismas entradas que cpu.cpp.
//   nvcc -std=c++17 -O3 --extended-lambda -shared -fPIC -o libgrande_placa.so placa.cu -lcublas
// SIN PROBAR en una placa: acá solo se comprobó que compila (comprobar_placa.sh). El algoritmo es el de cpu.cpp, que sí está comparado con el núcleo.
#define GR_FN __device__
#ifndef GRANDE_SIN_CUDA
#include <cublas_v2.h>
#include <cuda_runtime.h>
#else
#include "sin_cuda.h"        // solo para comprobar que compila, sin el paquete de CUDA
#endif
#include "grande.h"
#include <set>
#ifdef GR_64
#error "la placa va en 32 bits"
#endif
#include <stdexcept>

#define GR_PIDE(x)                                                                                          \
    do {                                                                                                    \
        int e_ = (int)(x);                                                                                  \
        if (e_) { fprintf(stderr, "motor grande, %s:%d: error %d\n", __FILE__, __LINE__, e_); abort(); }      \
    } while (0)

enum { GR_BLOQUE = 256, GR_MAX_BLOQUES = 4096 };
template <class F> __global__ void gr_para(i64 n, F f) {
    for (i64 i = (i64)blockIdx.x * GR_BLOQUE + threadIdx.x; i < n; i += (i64)gridDim.x * GR_BLOQUE) f(i);
}
template <class F> __global__ void gr_para2(i64 m, i64 n, F f) {
    for (i64 t = (i64)blockIdx.x * GR_BLOQUE + threadIdx.x; t < m * n; t += (i64)gridDim.x * GR_BLOQUE) f(t / n, t % n);
}
// Cada hilo suma lo suyo, el bloque junta en árbol y agrega al total.
template <class F> __global__ void gr_sumar(i64 m, i64 n, F f, float* d) {
    __shared__ float s[GR_BLOQUE];
    float mio = 0.0f;
    for (i64 t = (i64)blockIdx.x * GR_BLOQUE + threadIdx.x; t < m * n; t += (i64)gridDim.x * GR_BLOQUE) mio += f(t / n, t % n);
    s[threadIdx.x] = mio;
    for (int k = GR_BLOQUE / 2; k > 0; k /= 2) {
        __syncthreads();
        if ((int)threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
    }
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(d, s[0]);
}

struct Placa {
    std::set<float*> mio;
    cublasHandle_t h = nullptr;
    Placa() { GR_PIDE(cublasCreate(&h)); }
    static unsigned bloques(i64 n) { i64 b = (n + GR_BLOQUE - 1) / GR_BLOQUE; return (unsigned)(b < GR_MAX_BLOQUES ? b : GR_MAX_BLOQUES); }
    real* reservar(size_t n) {
        float* p;
        GR_PIDE(cudaMalloc(&p, n * 4 + 4));
        GR_PIDE(cudaMemset(p, 0, n * 4 + 4));
        mio.insert(p);
        return p;
    }
    void soltar(float* p) { mio.erase(p); GR_PIDE(cudaFree(p)); }
    void soltar_todo() {
        for (float* p : mio) cudaFree(p);
        mio.clear();
        if (h) cublasDestroy(h), h = nullptr;
    }
    void subir(float* a, const float* de, size_t n) { GR_PIDE(cudaMemcpy(a, de, n * 4, cudaMemcpyHostToDevice)); }
    void bajar(float* a, const float* de, size_t n) { GR_PIDE(cudaMemcpy(a, de, n * 4, cudaMemcpyDeviceToHost)); }       // espera a que terminen las cuentas
    void copiar(float* a, const float* de, size_t n) { GR_PIDE(cudaMemcpyAsync(a, de, n * 4, cudaMemcpyDeviceToDevice, 0)); }
    template <class F> void para(i64 n, F f) { gr_para<<<bloques(n), GR_BLOQUE>>>(n, f); }
    template <class F> void para2(i64 m, i64 n, F f) { gr_para2<<<bloques(m * n), GR_BLOQUE>>>(m, n, f); }
    template <class F> void sumar2(i64 m, i64 n, F f, float* d) {
        GR_PIDE(cudaMemsetAsync(d, 0, 4, 0));
        gr_sumar<<<bloques(m * n), GR_BLOQUE>>>(m, n, f, d);
    }
    template <class F> void sumar(i64 n, F f, float* d) {
        sumar2(1, n, [=] __device__(i64, i64 j) { return f(j); }, d);
    }
    // cuBLAS va por columnas: una matriz nuestra de m filas de n es, para él, la traspuesta
    void por(int m, int n, const float* a, const float* x, float* y) { const float u = 1.0f, o = 0.0f; GR_PIDE(cublasSgemv(h, CUBLAS_OP_T, n, m, &u, a, n, x, 1, &o, y, 1)); }
    void por_t(int m, int n, const float* a, const float* x, float* y) { const float u = 1.0f, o = 0.0f; GR_PIDE(cublasSgemv(h, CUBLAS_OP_N, n, m, &u, a, n, x, 1, &o, y, 1)); }
    void filas(int m, int n, const float* a, float* y) {
        para(m, [=] __device__(i64 i) { float s = 0.0f; for (int j = 0; j < n; j++) s += a[i * n + j] * a[i * n + j]; y[i] = s; });
    }
    void producto(int m, int k, int n, const float* a, const float* b, float* c, bool ta, bool tb) {
        const float u = 1.0f, o = 0.0f;
        GR_PIDE(cublasSgemm(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &u, b, tb ? k : n, a, ta ? m : k, &o, c, n));
    }
    void resolver(int k, const float* a, float* y) { GR_PIDE(cublasStrsv(h, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, CUBLAS_DIAG_UNIT, k, a, k, y, 1)); }
};
GR_ENTRADAS(Placa)
