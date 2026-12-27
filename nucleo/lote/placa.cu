// El lote en una placa de NVIDIA: cada hilo es una vida, y las mismas entradas que cpu.cpp.
//   nvcc -std=c++17 -O3 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false -shared -fPIC -o liblote_placa.so placa.cu
// --fmad=false es necesario: las FMA van escritas, y las demás operaciones se redondean una por una, como en CPU. Así la vida es la misma, bit a bit.
#include <cstdio>
#ifndef LOTE_SIN_CUDA
#include <cuda_runtime.h>
#else
#include "sin_cuda.h"        // solo para comprobar que compila, sin el paquete de CUDA
#endif
#include "vida.h"

__global__ void avanzar(const Plano* q, uint8_t* bloques, i64 pasos) {
    int hilo = blockIdx.x * blockDim.x + threadIdx.x;
    Vida v(*q, bloques + (size_t)(hilo / A) * q->bytes * A, hilo % A);
    for (i64 i = 0; i < pasos; i++) v.paso();
}

#ifndef LOTE_SIN_CUDA
#define PIDE(x)                                                                         \
    do {                                                                                \
        cudaError_t e = (x);                                                            \
        if (e != cudaSuccess) {                                                         \
            fprintf(stderr, "lote en la placa: %s\n", cudaGetErrorString(e));           \
            return (int)e;                                                              \
        }                                                                               \
    } while (0)

extern "C" {
int lote_ancho() { return A; }
int lote_en_f32() { return sizeof(R) == 4; }
i64 lote_plano(const Conf* c, Plano* q) {
    hacer_plano(*c, *q);
    return (i64)sizeof(Plano);
}
int lote_campo(const Plano* q, const char* nombre, i64* en, i64* largo, int* tipo, int* tejido) { return buscar_campo(q, nombre, en, largo, tipo, tejido); }

// Los bloques viven en la placa entre llamadas: `lote_avanzar` sube los datos la primera vez que ve ese lugar de memoria, y después solo baja y
// sube lo que el anfitrión toca entre tramos, la parte de adelante de cada bloque (plano.h, `ida_y_vuelta`). `lote_bajar` trae todo al final.
static struct { const uint8_t* de = nullptr; uint8_t* en = nullptr; Plano* plano = nullptr; } S;

int lote_soltar() {
    if (S.en) PIDE(cudaFree(S.en));
    if (S.plano) PIDE(cudaFree(S.plano));
    S.de = nullptr, S.en = nullptr, S.plano = nullptr;
    return 0;
}
int lote_avanzar(const Plano* q, uint8_t* bloques, i64 grupos, i64 pasos, int) {
    size_t uno = (size_t)q->bytes * A, cabeza = (size_t)q->ida_y_vuelta * A;
    if (S.de != bloques) {
        if (int e = lote_soltar()) return e;
        PIDE(cudaMalloc(&S.en, uno * grupos));
        PIDE(cudaMalloc(&S.plano, sizeof(Plano)));
        PIDE(cudaMemcpy(S.plano, q, sizeof(Plano), cudaMemcpyHostToDevice));
        PIDE(cudaMemcpy(S.en, bloques, uno * grupos, cudaMemcpyHostToDevice));
        S.de = bloques;
    } else {
        PIDE(cudaMemcpy2D(S.en, uno, bloques, uno, cabeza, grupos, cudaMemcpyHostToDevice));
    }
    avanzar<<<(unsigned)grupos, A>>>(S.plano, S.en, pasos);
    PIDE(cudaDeviceSynchronize());
    PIDE(cudaMemcpy2D(bloques, uno, S.en, uno, cabeza, grupos, cudaMemcpyDeviceToHost));
    return 0;
}
int lote_bajar(const Plano* q, uint8_t* bloques, i64 grupos) {
    if (S.de != bloques) return 0;
    PIDE(cudaMemcpy(bloques, S.en, (size_t)q->bytes * A * grupos, cudaMemcpyDeviceToHost));
    return lote_soltar();
}
}
#endif
