// Lo mínimo de CUDA y de cuBLAS para que clang compile placa.cu sin el paquete: declaraciones, nada que se pueda correr.
#pragma once
#include <stddef.h>
#include <stdlib.h>
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __host__ __attribute__((host))
struct dim3 { unsigned x, y, z; __host__ __device__ dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
#define GR_REG(nombre, r) struct nombre { __declspec(property(get = leer)) unsigned x; __device__ unsigned leer() const { return __nvvm_read_ptx_sreg_##r(); } }
GR_REG(GrHilo, tid_x); GR_REG(GrBloque, ctaid_x); GR_REG(GrTam, nctaid_x);
extern const __device__ GrHilo threadIdx;
extern const __device__ GrBloque blockIdx;
extern const __device__ GrTam gridDim;
extern "C" int __cudaPushCallConfiguration(dim3, dim3, size_t = 0, void* = 0);
extern "C" int cudaConfigureCall(dim3, dim3, size_t = 0, void* = 0);
__device__ inline float atomicAdd(float* p, float v) { return __nvvm_atom_add_gen_f(p, v); }
extern "C" { __device__ float gr_exp(float); }
__device__ inline float expf(float x) { return gr_exp(x); }
__device__ inline float sqrtf(float x) { return __nvvm_sqrt_rn_f(x); }
__device__ inline float fabsf(float x) { return __builtin_fabsf(x); }
enum { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
template <class T> int cudaMalloc(T**, size_t);
int cudaFree(void*); int cudaMemset(void*, int, size_t); int cudaMemsetAsync(void*, int, size_t, void*);
int cudaMemcpy(void*, const void*, size_t, int); int cudaMemcpyAsync(void*, const void*, size_t, int, void*);
typedef struct GrCublas* cublasHandle_t;
enum cublasOperation_t { CUBLAS_OP_N, CUBLAS_OP_T };
enum cublasFillMode_t { CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER };
enum cublasDiagType_t { CUBLAS_DIAG_NON_UNIT, CUBLAS_DIAG_UNIT };
int cublasCreate(cublasHandle_t*); int cublasDestroy(cublasHandle_t);
int cublasSgemv(cublasHandle_t, cublasOperation_t, int, int, const float*, const float*, int, const float*, int, const float*, float*, int);
int cublasSgemm(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const float*, const float*, int, const float*, int, const float*, float*, int);
int cublasStrsv(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const float*, int, float*, int);
