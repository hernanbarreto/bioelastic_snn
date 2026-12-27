// El lote: muchas vidas avanzan juntas (README 4.6). Una sola fuente para CPU y para CUDA.
//
// Un "carril" es una vida. En CPU, cada variable vf, vr, vd, vi lleva un paquete de P carriles en registros, y una condición es una máscara:
// no hay saltos por vida en la corteza ni en la lectura. En CUDA, P = 1 y cada hilo es una vida; las mismas líneas compilan con números
// sueltos. Los arreglos entretejidos guardan los A carriles de un grupo uno al lado del otro: el elemento i del carril c está en i * A + c.
//
// vf, mf: 32 bits. vd, md: 64 bits. vr, mr: la precisión de la lectura, los modos y las señales (R), que se elige al compilar.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(LOTE_HILOS_EN_CPU)
// El camino de la placa, un hilo por vida, corrido en CPU: para probar esa lógica sin placa (hilos.cpp).
#define LOTE_PLACA 1
#define FN static inline __attribute__((always_inline))
#define FN_METODO static inline
#define DENTRO_ inline
#define FN_LAMBDA
#define CONSTANTE static constexpr
#elif defined(__CUDA__) || defined(__CUDACC__)
#define LOTE_PLACA 1
#define FN __device__ __forceinline__
#define FN_METODO static __device__
#define DENTRO_ __device__ __forceinline__
#define FN_LAMBDA __device__
#define CONSTANTE static constexpr
#else
#define FN static inline __attribute__((always_inline))
#define FN_METODO static inline __attribute__((always_inline))
#define DENTRO_ inline __attribute__((always_inline))
#define FN_LAMBDA
#define DENTRO inline __attribute__((always_inline))
#define CONSTANTE static constexpr
#endif

// Los lazos cortos de tamaño fijo, abiertos: así los acumuladores quedan en registros.
#if defined(__clang__)
#define ABRE _Pragma("unroll")
#elif defined(__NVCC__)
#define ABRE
#else
#define ABRE _Pragma("GCC unroll 32")
#endif

// La FMA, la raíz y copiar bits: funciones de CUDA con nvcc, del compilador con los demás.
#ifdef __NVCC__
#define FMA32 ::fmaf
#define FMA64 ::fma
#define RAIZ32 ::sqrtf
#define RAIZ64 ::sqrt
#define COPIA ::memcpy
#else
#define FMA32 __builtin_fmaf
#define FMA64 __builtin_fma
#define RAIZ32 __builtin_sqrtf
#define RAIZ64 __builtin_sqrt
#define COPIA __builtin_memcpy
#endif

#ifdef LOTE_F32
typedef float R;
#else
typedef double R;
#endif
typedef uint64_t u64;
typedef int64_t i64;

#ifdef LOTE_PLACA
// ------------------------------------------------------------------------------------------------ un hilo, una vida
CONSTANTE int P = 1;
#ifndef LOTE_GRUPO
#define LOTE_GRUPO 64
#endif
CONSTANTE int A = LOTE_GRUPO;       // vidas por grupo: sus datos van juntos en memoria
typedef float vf;
typedef double vd;
typedef int32_t vi;
typedef i64 vl;
typedef bool mf;
typedef bool md;
FN float carga(const float* p) { return *p; }
FN double carga(const double* p) { return *p; }
FN int32_t carga(const int32_t* p) { return *p; }
FN void guarda(float* p, float v) { *p = v; }
FN void guarda(double* p, double v) { *p = v; }
FN void guarda(int32_t* p, int32_t v) { *p = v; }
template <class T> FN T si(bool m, T a, T b) { return m ? a : b; }
FN bool no(bool m) { return !m; }
FN bool alguno(bool m) { return m; }
FN bool a32(bool m) { return m; }
FN bool a64(bool m) { return m; }
FN float fm(float a, float b, float c) { return FMA32(a, b, c); }
FN double fm(double a, double b, double c) { return FMA64(a, b, c); }
FN float raiz(float a) { return RAIZ32(a); }
FN double raiz(double a) { return RAIZ64(a); }
FN vf f_de(double a) { return (float)a; }
FN vf f_de(float a) { return a; }
FN vf f_de(int32_t a) { return (float)a; }
FN vd d_de(float a) { return (double)a; }
FN vd d_de(double a) { return a; }
FN vd d_de(int32_t a) { return (double)a; }
FN vi i_de(float a) { return (int32_t)a; }
FN vi i_de(double a) { return (int32_t)a; }
FN i64 bits(double a) { i64 r; COPIA(&r, &a, 8); return r; }
FN int32_t bits(float a) { int32_t r; COPIA(&r, &a, 4); return r; }
FN double de_bits(i64 a) { double r; COPIA(&r, &a, 8); return r; }
FN float de_bits(int32_t a) { float r; COPIA(&r, &a, 4); return r; }
FN vd d_de(i64 a) { return (double)a; }
template <class T> FN T en(T v, int) { return v; }
template <class T> FN void pon(T& v, int, T x) { v = x; }
FN bool en_m(bool m, int) { return m; }
FN bool todos() { return true; }
FN void pon_m(bool& m, int, bool x) { m = x; }
FN vd uno_si(bool m) { return m ? 1.0 : 0.0; }
#else
// ------------------------------------------------------------------------------------------------ un paquete de vidas en registros
#ifdef __AVX512F__
#define LOTE_BYTES 64
#else
#define LOTE_BYTES 32
#endif
CONSTANTE int P = LOTE_BYTES / 4;
CONSTANTE int A = P;
#ifdef __AVX2__
#include <immintrin.h>
#endif
typedef float rf __attribute__((vector_size(LOTE_BYTES)));
typedef int32_t ri __attribute__((vector_size(LOTE_BYTES)));
typedef double rd __attribute__((vector_size(LOTE_BYTES)));
typedef i64 rl __attribute__((vector_size(LOTE_BYTES)));
typedef float rfh __attribute__((vector_size(LOTE_BYTES / 2)));
typedef int32_t rih __attribute__((vector_size(LOTE_BYTES / 2)));

struct mf { ri v; };
struct md { rl a, b; };
struct vf {
    rf v;
    vf() = default;
    DENTRO vf(rf x) : v(x) {}
    DENTRO vf(float x) : v(x - rf{}) {}
};
struct vi {
    ri v;
    vi() = default;
    DENTRO vi(ri x) : v(x) {}
    DENTRO vi(int32_t x) : v(x - ri{}) {}
};
struct vd {
    rd a, b;
    vd() = default;
    DENTRO vd(rd x, rd y) : a(x), b(y) {}
    DENTRO vd(double x) : a(x - rd{}), b(x - rd{}) {}
};
struct vl {
    rl a, b;
    vl() = default;
    DENTRO vl(rl x, rl y) : a(x), b(y) {}
    DENTRO vl(i64 x) : a(x - rl{}), b(x - rl{}) {}
};
#define OPERA(o)                                                       \
    FN vf operator o(vf x, vf y) { return vf(x.v o y.v); }             \
    FN vd operator o(vd x, vd y) { return vd(x.a o y.a, x.b o y.b); }
OPERA(+) OPERA(-) OPERA(*) OPERA(/)
#undef OPERA
#define OPERA(o)                                                       \
    FN vi operator o(vi x, vi y) { return vi(x.v o y.v); }             \
    FN vl operator o(vl x, vl y) { return vl(x.a o y.a, x.b o y.b); }
OPERA(+) OPERA(-) OPERA(*) OPERA(&) OPERA(|)
#undef OPERA
FN vl operator<<(vl x, int n) { return vl(x.a << n, x.b << n); }
FN vl operator>>(vl x, int n) { return vl(x.a >> n, x.b >> n); }
FN vi operator<<(vi x, int n) { return vi(x.v << n); }
FN vf operator-(vf x) { return vf(-x.v); }
FN vd operator-(vd x) { return vd(-x.a, -x.b); }
#define COMPARA(o)                                                     \
    FN mf operator o(vf x, vf y) { return mf{(ri)(x.v o y.v)}; }       \
    FN mf operator o(vi x, vi y) { return mf{(ri)(x.v o y.v)}; }       \
    FN md operator o(vd x, vd y) { return md{(rl)(x.a o y.a), (rl)(x.b o y.b)}; } \
    FN md operator o(vl x, vl y) { return md{(rl)(x.a o y.a), (rl)(x.b o y.b)}; }
COMPARA(<) COMPARA(<=) COMPARA(>) COMPARA(>=) COMPARA(==) COMPARA(!=)
#undef COMPARA
FN mf operator&(mf x, mf y) { return mf{x.v & y.v}; }
FN mf operator|(mf x, mf y) { return mf{x.v | y.v}; }
FN md operator&(md x, md y) { return md{x.a & y.a, x.b & y.b}; }
FN md operator|(md x, md y) { return md{x.a | y.a, x.b | y.b}; }
FN mf no(mf x) { return mf{~x.v}; }
FN md no(md x) { return md{~x.a, ~x.b}; }
template <class T> FN vf& operator+=(vf& x, T y) { x = x + vf(y); return x; }
template <class T> FN vd& operator+=(vd& x, T y) { x = x + vd(y); return x; }
template <class T> FN vi& operator+=(vi& x, T y) { x = x + vi(y); return x; }

FN vf si(mf m, vf a, vf b) { return vf(m.v ? a.v : b.v); }
FN vi si(mf m, vi a, vi b) { return vi(m.v ? a.v : b.v); }
FN vd si(md m, vd a, vd b) { return vd(m.a ? a.a : b.a, m.b ? a.b : b.b); }
FN vl si(md m, vl a, vl b) { return vl(m.a ? a.a : b.a, m.b ? a.b : b.b); }
FN vf si(mf m, vf a, float b) { return si(m, a, vf(b)); }
FN vf si(mf m, float a, float b) { return si(m, vf(a), vf(b)); }
FN vi si(mf m, int32_t a, int32_t b) { return si(m, vi(a), vi(b)); }
FN vi si(mf m, vi a, int32_t b) { return si(m, a, vi(b)); }
FN vi si(mf m, int32_t a, vi b) { return si(m, vi(a), b); }
FN vd si(md m, vd a, double b) { return si(m, a, vd(b)); }
FN vd si(md m, double a, vd b) { return si(m, vd(a), b); }
FN vd si(md m, double a, double b) { return si(m, vd(a), vd(b)); }

template <class T> FN T leer_reg(const void* p) { T r; COPIA(&r, p, sizeof(T)); return r; }
template <class T> FN void poner_reg(void* p, T v) { COPIA(p, &v, sizeof(T)); }
FN vf carga(const float* p) { return vf(leer_reg<rf>(p)); }
FN vi carga(const int32_t* p) { return vi(leer_reg<ri>(p)); }
FN vd carga(const double* p) { return vd(leer_reg<rd>(p), leer_reg<rd>(p + P / 2)); }
FN void guarda(float* p, vf v) { poner_reg(p, v.v); }
FN void guarda(int32_t* p, vi v) { poner_reg(p, v.v); }
FN void guarda(double* p, vd v) { poner_reg(p, v.a); poner_reg(p + P / 2, v.b); }

#ifdef __AVX512F__
FN vf fm(vf a, vf b, vf c) { return vf((rf)_mm512_fmadd_ps((__m512)a.v, (__m512)b.v, (__m512)c.v)); }
FN rd fm_(rd a, rd b, rd c) { return (rd)_mm512_fmadd_pd((__m512d)a, (__m512d)b, (__m512d)c); }
FN vf raiz(vf a) { return vf((rf)_mm512_sqrt_ps((__m512)a.v)); }
FN vd raiz(vd a) { return vd((rd)_mm512_sqrt_pd((__m512d)a.a), (rd)_mm512_sqrt_pd((__m512d)a.b)); }
FN bool alguno(mf m) { return _mm512_movepi32_mask((__m512i)m.v) != 0; }
FN bool alguno(md m) { return (_mm512_movepi64_mask((__m512i)m.a) | _mm512_movepi64_mask((__m512i)m.b)) != 0; }
#elif defined(__FMA__) && defined(__AVX2__)
FN vf fm(vf a, vf b, vf c) { return vf((rf)_mm256_fmadd_ps((__m256)a.v, (__m256)b.v, (__m256)c.v)); }
FN rd fm_(rd a, rd b, rd c) { return (rd)_mm256_fmadd_pd((__m256d)a, (__m256d)b, (__m256d)c); }
FN vf raiz(vf a) { return vf((rf)_mm256_sqrt_ps((__m256)a.v)); }
FN vd raiz(vd a) { return vd((rd)_mm256_sqrt_pd((__m256d)a.a), (rd)_mm256_sqrt_pd((__m256d)a.b)); }
FN bool alguno(mf m) { return _mm256_movemask_ps((__m256)m.v) != 0; }
FN bool alguno(md m) { return (_mm256_movemask_pd((__m256d)m.a) | _mm256_movemask_pd((__m256d)m.b)) != 0; }
#else
FN vf fm(vf a, vf b, vf c) { vf r; for (int i = 0; i < P; i++) r.v[i] = FMA32(a.v[i], b.v[i], c.v[i]); return r; }
FN rd fm_(rd a, rd b, rd c) { rd r; for (int i = 0; i < P / 2; i++) r[i] = FMA64(a[i], b[i], c[i]); return r; }
FN vf raiz(vf a) { vf r; for (int i = 0; i < P; i++) r.v[i] = RAIZ32(a.v[i]); return r; }
FN vd raiz(vd a) { vd r; for (int i = 0; i < P / 2; i++) { r.a[i] = RAIZ64(a.a[i]); r.b[i] = RAIZ64(a.b[i]); } return r; }
FN bool alguno(mf m) { int32_t s = 0; for (int i = 0; i < P; i++) s |= m.v[i]; return s != 0; }
FN bool alguno(md m) { i64 s = 0; for (int i = 0; i < P / 2; i++) s |= m.a[i] | m.b[i]; return s != 0; }
#endif
FN vd fm(vd a, vd b, vd c) { return vd(fm_(a.a, b.a, c.a), fm_(a.b, b.b, c.b)); }

template <class M, class H> FN H baja(M x) { H r; COPIA(&r, &x, sizeof(H)); return r; }
template <class M, class H> FN H alta(M x) { H r; COPIA(&r, (const char*)&x + sizeof(H), sizeof(H)); return r; }
template <class M, class H> FN M junta(H a, H b) { M r; COPIA(&r, &a, sizeof(H)); COPIA((char*)&r + sizeof(H), &b, sizeof(H)); return r; }
FN mf a32(mf m) { return m; }
FN md a64(md m) { return m; }
FN mf a32(md m) { return mf{junta<ri, rih>(__builtin_convertvector(m.a, rih), __builtin_convertvector(m.b, rih))}; }
FN md a64(mf m) { return md{__builtin_convertvector((baja<ri, rih>(m.v)), rl), __builtin_convertvector((alta<ri, rih>(m.v)), rl)}; }
FN vf f_de(vf a) { return a; }
FN vf f_de(vd a) { return vf(junta<rf, rfh>(__builtin_convertvector(a.a, rfh), __builtin_convertvector(a.b, rfh))); }
FN vf f_de(vi a) { return vf(__builtin_convertvector(a.v, rf)); }
FN vd d_de(vd a) { return a; }
FN vd d_de(vf a) { return vd(__builtin_convertvector((baja<rf, rfh>(a.v)), rd), __builtin_convertvector((alta<rf, rfh>(a.v)), rd)); }
FN vd d_de(vi a) { return vd(__builtin_convertvector((baja<ri, rih>(a.v)), rd), __builtin_convertvector((alta<ri, rih>(a.v)), rd)); }
FN vd d_de(vl a) { return vd(__builtin_convertvector(a.a, rd), __builtin_convertvector(a.b, rd)); }
FN vi i_de(vf a) { return vi(__builtin_convertvector(a.v, ri)); }
FN vi i_de(vd a) { return vi(junta<ri, rih>(__builtin_convertvector(a.a, rih), __builtin_convertvector(a.b, rih))); }
FN vi bits(vf a) { return vi((ri)a.v); }
FN vl bits(vd a) { return vl((rl)a.a, (rl)a.b); }
FN vf de_bits(vi a) { return vf((rf)a.v); }
FN vd de_bits(vl a) { return vd((rd)a.a, (rd)a.b); }
FN float en(const vf& v, int c) { return v.v[c]; }
FN int32_t en(const vi& v, int c) { return v.v[c]; }
FN double en(const vd& v, int c) { return c < P / 2 ? v.a[c] : v.b[c - P / 2]; }
FN void pon(vf& v, int c, float x) { v.v[c] = x; }
FN void pon(vi& v, int c, int32_t x) { v.v[c] = x; }
FN void pon(vd& v, int c, double x) { if (c < P / 2) v.a[c] = x; else v.b[c - P / 2] = x; }
FN mf todos() { return mf{~ri{}}; }
FN bool en_m(const mf& m, int c) { return m.v[c] != 0; }
FN void pon_m(mf& m, int c, bool x) { m.v[c] = x ? -1 : 0; }
FN vd uno_si(md m) { return si(m, vd(1.0), vd(0.0)); }
FN vd uno_si(mf m) { return uno_si(a64(m)); }
#endif

// Un arreglo de una sola vida. En CPU es contiguo, que es lo que aprovecha la caché; en la placa va entretejido como los demás, para que los hilos
// de un grupo lean lugares vecinos.
#ifdef LOTE_PLACA
template <class T> struct Tira {
    T* p;
    DENTRO_ Tira(T* q) : p(q) {}
    template <class U> DENTRO_ Tira(Tira<U> q) : p(q.p) {}
    DENTRO_ T& operator[](ptrdiff_t i) const { return p[i * A]; }
    DENTRO_ Tira operator+(ptrdiff_t i) const { return Tira(p + i * A); }
};
CONSTANTE bool TODO_TEJIDO = true;
#else
template <class T> using Tira = T*;
CONSTANTE bool TODO_TEJIDO = false;
#endif

// Lo que cada vida hace por su cuenta, pocas veces: el hipocampo, el azar. En CPU recorre los carriles de la máscara; en CUDA es un if.
#define CARRILES(c, m) for (int c = 0; c < P; c++) if (en_m(m, c))

#ifdef LOTE_F32
typedef vf vr;
typedef mf mr;
FN mr ar(mf m) { return m; }
FN vr r_de(vf a) { return a; }
#ifndef LOTE_PLACA
FN mr ar(md m) { return a32(m); }
#endif
FN vr r_de(vd a) { return f_de(a); }
FN vr r_de(vi a) { return f_de(a); }
#else
typedef vd vr;
typedef md mr;
FN mr ar(mf m) { return a64(m); }
#ifndef LOTE_PLACA
FN mr ar(md m) { return m; }
#endif
FN vr r_de(vf a) { return d_de(a); }
FN vr r_de(vd a) { return a; }
FN vr r_de(vi a) { return d_de(a); }
#endif

template <class T> FN T menor(T a, T b) { return si(a < b, a, b); }
template <class T> FN T mayor(T a, T b) { return si(a > b, a, b); }
template <class T> FN T acota(T x, T a, T b) { return si(x < a, a, si(x > b, b, x)); }
FN vf valor_abs(vf a) { return si(a < vf(0.0f), -a, a); }
FN vd valor_abs(vd a) { return si(a < vd(0.0), -a, a); }
// Escribir solo en los carriles de la máscara.
FN void guarda_si(mf m, float* p, vf v) { guarda(p, si(m, v, carga(p))); }
FN void guarda_si(mf m, int32_t* p, vi v) { guarda(p, si(m, v, carga(p))); }
FN void guarda_si(md m, double* p, vd v) { guarda(p, si(m, v, carga(p))); }
#ifndef LOTE_PLACA
FN void guarda_si(mf m, double* p, vd v) { guarda_si(a64(m), p, v); }
#endif
