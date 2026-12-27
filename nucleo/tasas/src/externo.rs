//! Lo pesado de los bancos externos (`experiments/exp_externo.py`, RedTasas): la ida, los deltas y la plasticidad de una capa con la velocidad
//! por modo, por lotes y sin arreglos temporales. Python sigue llevando el flujo, el sueño, el goteo y las ramas. Los productos de matrices
//! los hace el mismo OpenBLAS de NumPy y de SciPy, por puntero y con los mismos argumentos: así el resultado es el mismo, bit a bit.

use std::cell::RefCell;
use std::os::raw::{c_char, c_int};

use crate::ffi::Lazos;
use crate::suma::{suma32, suma64};

pub(crate) const FILAS: c_int = 101;
pub(crate) const NO: c_int = 111;
pub(crate) const TRAS: c_int = 112;

pub(crate) type Gemm<T> = unsafe extern "C" fn(c_int, c_int, c_int, i64, i64, i64, T, *const T, i64, *const T, i64, T, *mut T, i64);
type Dot = unsafe extern "C" fn(i64, *const f32, i64, *const f32, i64) -> f32;
type Trtrs = unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, *const i32, *const i32, *const f64, *const i32, *mut f64, *const i32, *mut i32);

/// cblas_sgemm, cblas_dgemm y cblas_sdot del OpenBLAS de NumPy (enteros de 64 bits) y dtrtrs del de SciPy.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Blas {
    pub(crate) sgemm: Gemm<f32>,
    dgemm: Gemm<f64>,
    sdot: Dot,
    dtrtrs: Trtrs,
}

/// Una matriz como la ve NumPy: por filas, o por columnas (`t`).
#[derive(Clone, Copy)]
struct Mat<'a, T> {
    a: &'a [T],
    /// Filas y columnas.
    m: usize,
    n: usize,
    t: bool,
}

impl<'a, T> Mat<'a, T> {
    fn filas(a: &'a [T], m: usize, n: usize) -> Self {
        Self { a, m, n, t: false }
    }
    fn tras(self) -> Self {
        Self { a: self.a, m: self.n, n: self.m, t: !self.t }
    }
    fn paso(&self) -> i64 {
        (if self.t { self.m } else { self.n }) as i64
    }
}

/// c = a @ b, con los argumentos que arma `matmul` de NumPy para más de una fila y de una columna.
fn producto<T: Copy>(f: Gemm<T>, uno: T, cero: T, a: Mat<T>, b: Mat<T>, c: &mut [T]) {
    assert!(a.n == b.m && a.a.len() == a.m * a.n && b.a.len() == b.m * b.n && c.len() == a.m * b.n && a.m > 1 && b.n > 1);
    let q = |t: bool| if t { TRAS } else { NO };
    // SEGURIDAD: los tamaños se comprobaron; `f` es el gemm de cblas de ese tipo (lo garantiza quien arma `Blas`).
    unsafe {
        f(FILAS, q(a.t), q(b.t), a.m as i64, b.n as i64, a.n as i64, uno, a.a.as_ptr(), a.paso(), b.a.as_ptr(), b.paso(), cero, c.as_mut_ptr(), b.n as i64)
    }
}

#[derive(Default)]
struct Taller {
    x8: Vec<f64>,
    r: Vec<f64>,
    y: Vec<f64>,
    freno: Vec<f64>,
    h8: Vec<f64>,
    s: Vec<f64>,
    xp: Vec<f32>,
    g: Vec<f32>,
    v: Vec<f32>,
}

thread_local! {
    static TALLER: RefCell<Taller> = RefCell::default();
}

fn medida<T: Clone + Default>(v: &mut Vec<T>, n: usize) -> &mut [T] {
    if v.len() < n {
        v.resize(n, T::default());
    }
    &mut v[..n]
}

unsafe fn v<'a, T>(p: *const T, n: usize) -> &'a [T] {
    // SEGURIDAD: lo garantiza quien llama.
    unsafe { std::slice::from_raw_parts(p, n) }
}
unsafe fn vm<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    // SEGURIDAD: lo garantiza quien llama.
    unsafe { std::slice::from_raw_parts_mut(p, n) }
}

/// `RedTasas.forward`: e[l] = sig(gain (e[l-1] @ W[l].T + b[l]) - 2). `x_col`: la percepción viene por columnas.
///
/// # Safety
/// `n` son `capas + 1` tamaños; `e`, `capas + 1` punteros de lote x n[l], el primero la percepción; `w` y `b`, `capas` punteros.
#[no_mangle]
pub unsafe extern "C" fn externo_ida(
    blas: *const Blas,
    lazos: Lazos,
    capas: usize,
    n: *const usize,
    lote: usize,
    x_col: c_int,
    gain: f64,
    w: *const *const f32,
    b: *const *const f32,
    e: *const *mut f32,
) {
    // SEGURIDAD: lo garantiza quien llama.
    let (bl, fx, n, w, b, e) = unsafe { (&*blas, lazos.funciones(), v(n, capas + 1), v(w, capas), v(b, capas), v(e, capas + 1)) };
    let g = gain as f32;
    for l in 0..capas {
        // SEGURIDAD: igual; la entrada y la salida de una capa son arreglos distintos.
        let (x, w, b, s) = unsafe { (v(e[l] as *const f32, lote * n[l]), v(w[l], n[l + 1] * n[l]), v(b[l], n[l + 1]), vm(e[l + 1], lote * n[l + 1])) };
        let x = if l == 0 && x_col != 0 { Mat { a: x, m: lote, n: n[l], t: true } } else { Mat::filas(x, lote, n[l]) };
        producto(bl.sgemm, 1.0, 0.0, x, Mat::filas(w, n[l + 1], n[l]).tras(), s);
        for f in s.chunks_exact_mut(n[l + 1]) {
            for (s, b) in f.iter_mut().zip(b) {
                *s = -(g * (*s + b) - 2.0);
            }
        }
        fx.exp_f(s);
        s.iter_mut().for_each(|s| *s = 1.0 / (1.0 + *s));
    }
}

/// `RedTasas.deltas` de h3c para las ocultas, de arriba hacia abajo; el de la salida ya viene en `d[capas - 1]`.
///
/// # Safety
/// `n` son los tamaños de las capas 1 a `capas`; `e` y `d`, `capas` punteros de lote x n; `y`, `capas - 1` de n[l] x n[l + 1].
#[no_mangle]
pub unsafe extern "C" fn externo_deltas(
    blas: *const Blas,
    capas: usize,
    n: *const usize,
    lote: usize,
    amp: f64,
    pb: f64,
    gain: f64,
    e: *const *const f32,
    y: *const *const f32,
    d: *const *mut f32,
) {
    // SEGURIDAD: lo garantiza quien llama.
    let (bl, n, e, y, d) = unsafe { (&*blas, v(n, capas), v(e, capas), v(y, capas - 1), v(d, capas)) };
    let (amp, pb, g) = (amp as f32, pb as f32, gain as f32);
    for l in (0..capas - 1).rev() {
        // SEGURIDAD: igual.
        let (arriba, y, e, d) = unsafe {
            (v(d[l + 1] as *const f32, lote * n[l + 1]), v(y[l], n[l] * n[l + 1]), v(e[l], lote * n[l]), vm(d[l], lote * n[l]))
        };
        producto(bl.sgemm, 1.0, 0.0, Mat::filas(arriba, lote, n[l + 1]), Mat::filas(y, n[l], n[l + 1]).tras(), d);
        for (d, e) in d.iter_mut().zip(e) {
            let p = pb + amp * (g * (1.0 - e)) * *d;
            let p = if p < 0.0 {
                0.0
            } else if p > 1.0 {
                1.0
            } else {
                p
            };
            *d = (p - pb) * e / amp;
        }
    }
}

/// Lo que necesita la plasticidad de una capa. `n` cuenta el 1 del sesgo.
#[repr(C)]
pub struct Capa {
    lote: usize,
    n: usize,
    n_l: usize,
    k: usize,
    x_col: c_int,
    con_estadistica: c_int,
    observar: c_int,
    medir: c_int,
    /// Cuenta los spikes laterales; no cambia nada más.
    contar: c_int,
    eps: f64,
    /// El peso del lote en las medias de los modos y en la potencia del circuito.
    w: f64,
    w_p: f64,
    eta: f64,
    x: *const f32,
    d: *const f32,
    u: *const f64,
    a: *const f64,
    h: *const f32,
    lam: *mut f64,
    pesos: *mut f32,
    sesgos: *mut f32,
    /// Entra y sale: potencia de los modos y potencia del circuito.
    pot: f64,
    p: f64,
    /// Sale: |dW| / |W|, y los spikes laterales de este lote.
    cambio: f64,
    spk: f64,
}

/// La traza por modos de `VelocidadPorModo.traza` y el cambio de pesos de `RedTasas._plasticidad` en una capa.
///
/// # Safety
/// Los punteros de `c` tienen los tamaños que dicen sus campos: x lote x n, d lote x n_l, u y h k x n, a k x k, lam k, pesos n_l x (n - 1).
#[no_mangle]
pub unsafe extern "C" fn externo_capa(blas: *const Blas, c: *mut Capa) {
    // SEGURIDAD: lo garantiza quien llama.
    let (bl, c) = unsafe { (&*blas, &mut *c) };
    let (m, n, nl, k) = (c.lote, c.n, c.n_l, c.k);
    // SEGURIDAD: igual.
    let (x, d, u, a, h, lam, pesos, sesgos) =
        unsafe { (v(c.x, m * n), v(c.d, m * nl), v(c.u, k * n), v(c.a, k * k), v(c.h, k * n), vm(c.lam, k), vm(c.pesos, nl * (n - 1)), vm(c.sesgos, nl)) };
    TALLER.with_borrow_mut(|t| {
        let x8 = medida(&mut t.x8, m * n);
        x8.iter_mut().zip(x).for_each(|(a, b)| *a = *b as f64);
        let de = |i: usize, j: usize| if c.x_col != 0 { j * m + i } else { i * n + j };
        let xm = Mat { a: &x8[..], m, n, t: c.x_col != 0 };
        // salidas desinfladas: U @ X.T, y el sistema triangular con el mismo dtrtrs que solve_triangular
        let r = medida(&mut t.r, k * m);
        producto(bl.dgemm, 1.0, 0.0, Mat::filas(u, k, n), xm.tras(), r);
        let y = medida(&mut t.y, m * k);
        for (i, f) in y.chunks_exact_mut(k).enumerate() {
            f.iter_mut().enumerate().for_each(|(j, v)| *v = r[j * m + i]);
        }
        let (kk, mm, mut info) = (k as i32, m as i32, 0);
        // SEGURIDAD: `a` por filas es, para Fortran, la triangular superior traspuesta: el mismo llamado que hace SciPy.
        unsafe { (bl.dtrtrs)(c"U".as_ptr(), c"T".as_ptr(), c"U".as_ptr(), &kk, &mm, a.as_ptr(), &kk, y.as_mut_ptr(), &kk, &mut info) };
        // |x|^2 de cada muestra: por columnas NumPy suma en orden; por filas, por pares
        let s = medida(&mut t.s, 2 * m);
        let (nx, act) = s.split_at_mut(m);
        if c.x_col != 0 {
            nx.fill(0.0);
            for f in x8.chunks_exact(m) {
                nx.iter_mut().zip(f).for_each(|(s, v)| *s += v * v);
            }
        } else {
            for (s, f) in nx.iter_mut().zip(x8.chunks_exact(n)) {
                *s = suma64(n, &|j| f[j] * f[j]);
            }
        }
        let pot = suma64(m, &|i| nx[i]) / m as f64;
        nx.iter_mut().for_each(|s| *s = s.sqrt() + 1e-12);
        let act_de = |s: &[f64], act: &[f64]| 25.0 * suma64(m, &|i| act[i] / s[i]);
        c.spk = 0.0;
        if c.contar != 0 && c.observar == 0 {
            let h8 = medida(&mut t.h8, k * n);
            h8.iter_mut().zip(h).for_each(|(a, b)| *a = *b as f64);
            let q = medida(&mut t.r, k * m);
            producto(bl.dgemm, 1.0, 0.0, xm, Mat::filas(h8, k, n).tras(), q);
            act.iter_mut().zip(q.chunks_exact(k)).for_each(|(s, f)| *s = suma64(k, &|j| f[j].abs()));
            c.spk = act_de(nx, act);
        } else if c.contar != 0 {
            let q = medida(&mut t.v, k * m);
            producto(bl.sgemm, 1.0, 0.0, Mat { a: x, m, n, t: c.x_col != 0 }, Mat::filas(h, k, n).tras(), q);
            act.iter_mut().zip(q.chunks_exact(k)).for_each(|(s, f)| *s = suma32(k, &|j| f[j].abs()) as f64);
            c.spk = act_de(nx, act);
        }
        // las medias nuevas, antes de frenar y sin usarlas todavía
        let g = &mut t.g;
        let nuevas = medida(&mut t.r, 2 * k);
        let (nueva, gan) = nuevas.split_at_mut(k);
        for (i, f) in y.chunks_exact(k).enumerate() {
            nueva.iter_mut().zip(f).for_each(|(s, y)| *s = if i == 0 { y * y } else { *s + y * y });
        }
        let con = c.con_estadistica != 0;
        let xp = if con {
            let q = c.pot / n as f64;
            for (g, l) in gan.iter_mut().zip(&*lam) {
                *g = 1.0 - ((1.0 + c.eps) * q / (l + c.eps * q)).min(1.0);
            }
            for f in y.chunks_exact_mut(k) {
                f.iter_mut().zip(&*gan).for_each(|(y, g)| *y *= g);
            }
            let freno = medida(&mut t.freno, m * n);
            producto(bl.dgemm, 1.0, 0.0, Mat::filas(y, m, k), Mat::filas(u, k, n), freno);
            let xp = medida(&mut t.xp, m * n);
            for (i, (f, q)) in xp.chunks_exact_mut(n).zip(freno.chunks_exact(n)).enumerate() {
                for (j, (p, q)) in f.iter_mut().zip(q).enumerate() {
                    *p = (x8[de(i, j)] - q) as f32;
                }
            }
            Mat::filas(&*xp, m, n)
        } else {
            Mat { a: x, m, n, t: c.x_col != 0 }
        };
        if c.observar != 0 {
            nueva.iter_mut().for_each(|s| *s /= m as f64);
            if con {
                lam.iter_mut().zip(&*nueva).for_each(|(l, s)| *l += c.w * (s - *l));
                c.pot += c.w * (pot - c.pot);
                c.p += c.w_p * (pot - c.p);
            } else {
                lam.copy_from_slice(nueva);
                (c.pot, c.p) = (pot, pot);
            }
        }
        // el cambio de pesos: eta (D.T @ X_hat), con la última columna para los sesgos
        let g = medida(g, nl * n);
        producto(bl.sgemm, 1.0, 0.0, Mat::filas(d, m, nl).tras(), xp, g);
        let eta = c.eta as f32;
        if c.medir != 0 {
            let du = medida(&mut t.v, nl * (n - 1));
            for (q, f) in du.chunks_exact_mut(n - 1).zip(g.chunks_exact(n)) {
                q.iter_mut().zip(f).for_each(|(q, f)| *q = eta * f);
            }
            let largo = (nl * (n - 1)) as i64;
            // SEGURIDAD: los dos tienen `largo` elementos.
            let norma = |x: &[f32]| unsafe { (bl.sdot)(largo, x.as_ptr(), 1, x.as_ptr(), 1) }.sqrt();
            c.cambio = (norma(du) / (norma(pesos) + 1e-12)) as f64;
            pesos.iter_mut().zip(&*du).for_each(|(w, d)| *w += d);
        } else {
            for (w, f) in pesos.chunks_exact_mut(n - 1).zip(g.chunks_exact(n)) {
                w.iter_mut().zip(f).for_each(|(w, f)| *w += eta * f);
            }
        }
        sesgos.iter_mut().zip(g.chunks_exact(n)).for_each(|(b, f)| *b += eta * f[n - 1]);
    });
}
