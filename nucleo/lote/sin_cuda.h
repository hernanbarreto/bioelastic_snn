// Lo mínimo del lenguaje de CUDA para que clang compile placa.cu sin el paquete de NVIDIA: atributos y los números de hilo. No corre: es para
// comprobar que el código entra en una placa (nucleo/lote/comprobar_placa.sh).
#pragma once
#include <stddef.h>
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __forceinline__ inline __attribute__((always_inline))
struct LoteHilo { __declspec(property(get = leer)) int x; __device__ int leer() const { return __nvvm_read_ptx_sreg_tid_x(); } };
struct LoteBloque { __declspec(property(get = leer)) int x; __device__ int leer() const { return __nvvm_read_ptx_sreg_ctaid_x(); } };
struct LoteTam { __declspec(property(get = leer)) int x; __device__ int leer() const { return __nvvm_read_ptx_sreg_ntid_x(); } };
extern const __device__ LoteHilo threadIdx;
extern const __device__ LoteBloque blockIdx;
extern const __device__ LoteTam blockDim;
