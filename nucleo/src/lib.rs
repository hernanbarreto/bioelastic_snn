//! Núcleo de la red de piramidales de dos compartimentos, en Rust.
//!
//! Puerto bit a bit de `bioelastic/dendritas/_core.c` (rama agent/dendritas; el commit de origen
//! está en `nucleo/ref/origen.json`). Expone la misma API C: `run(Net*, x, label, classes, learn)`
//! y `seed(Net*, s)`, con el mismo struct `Net` en memoria, así que el envoltorio de Python
//! (`net.py`) sólo cambia la biblioteca que carga.
//!
//! Igualdad bit a bit: contra el núcleo C compilado en IEEE estricto (`-O3 -march=native
//! -ffp-contract=off`, sin `-ffast-math`). Con `-ffast-math` gcc reordena sumas y productos a su
//! criterio y ningún otro compilador (ni el mismo gcc con otras banderas) lo puede reproducir.
//!
//! Lo inseguro está sólo en la frontera (`run`, `seed`): convertir los punteros que manda Python
//! en slices. Todo el cálculo (`Core::run`) es Rust seguro sobre esos slices.
//!
//! Semántica: ver el comentario de cabecera de `_core.c`; aquí se repite el mismo orden de
//! operaciones de punto flotante, operación por operación.

pub mod gpu;

use std::os::raw::c_int;

pub const MAXN: usize = 8192;
pub const MAXL: usize = 16;

/// El mismo struct que `Net` en `_core.c` y `_Net` en `net.py` (mismo orden y tipos).
#[repr(C)]
pub struct Net {
    pub l: c_int,
    pub t: c_int,
    pub n: *const c_int,
    pub m: *const c_int,
    pub wt: *mut *mut f32,
    pub yt: *mut *mut f32,
    pub st: *mut *mut f32,
    pub bias: *mut *mut f32,
    pub wpv: *mut *mut f32,
    pub abias: *mut *mut f32,
    pub v: *mut *mut f32,
    pub u: *mut *mut f32,
    pub thr: *mut *mut f32,
    pub xpre: *mut *mut f32,
    pub erate: *mut *mut f32,
    pub refr: *mut *mut c_int,
    pub cnt_e: *mut *mut f32,
    pub cnt_b: *mut *mut f32,
    pub rec_e: *mut *mut f32,
    pub rec_b: *mut *mut f32,
    pub rec_u: *mut *mut f32,
    pub rec_x: *mut *mut f32,
    pub tau_m: f32,
    pub tau_pre: f32,
    pub tau_a: f32,
    pub tau_e: f32,
    pub tau_thr: f32,
    pub thr_inc: f32,
    pub refr_ms: f32,
    pub alpha: f32,
    pub c: f32,
    pub pb: f32,
    pub lam: f32,
    pub g: f32,
    pub r_hi: f32,
    pub r_lo: f32,
    pub rate_in: f32,
    pub eta: *const f32,
    pub eta_s: f32,
    pub eta_pv: f32,
    pub eta_ip: f32,
    pub eta_y: f32,
    pub decay: f32,
    pub rho: *const f32,
    pub pv_gain: f32,
    pub e_max: f32,
    pub g_soma: f32,
    pub eta_a: f32,
    pub noise: f32,
    pub fb_learn: c_int,
    pub graded: c_int,
    pub gnorm: c_int,
    pub eta_v: f32,
    pub avar: *mut *mut f32,
    pub stp: c_int,
    pub learn_from: c_int,
    pub rng: [u64; 2],
    /// Conectividad local (opcional, por capa l = 1..L; null = densa). Máscara U[l-1] x U[l]
    /// (1 = sinapsis existente): la plasticidad no toca las sinapsis ausentes, que quedan en 0.
    pub mask: *mut *mut u8,
    /// La misma conectividad en listas (CSR): para cada unidad presináptica, sus unidades
    /// postsinápticas (cout_ptr con U[l-1]+1 entradas); para cada postsináptica, sus
    /// presinápticas (cin_ptr con U[l]+1). Con listas, el núcleo recorre sólo las sinapsis
    /// existentes; el resultado es bit a bit el de la máscara (sumar 0.0 no cambia nada).
    pub cout_ptr: *mut *mut c_int,
    pub cout_idx: *mut *mut c_int,
    pub cin_ptr: *mut *mut c_int,
    pub cin_idx: *mut *mut c_int,
    /// Plasticidad heterosináptica de suma cero (1) en W: en cada evento postsináptico, el cambio
    /// de cada sinapsis usa la traza presináptica menos su media sobre las sinapsis de esa
    /// neurona, así la suma de los pesos de entrada no deriva (0: regla original).
    pub hetero: c_int,
}

/// Conectividad local de una capa.
#[derive(Default)]
pub struct Conn<'a> {
    pub mask: Option<&'a [u8]>,
    pub cout_ptr: &'a [c_int],
    pub cout_idx: &'a [c_int],
    pub cin_ptr: &'a [c_int],
    pub cin_idx: &'a [c_int],
}

/// Parámetros escalares, copiados del struct.
#[derive(Clone, Copy)]
pub struct Params {
    pub t: usize,
    pub tau_m: f32,
    pub tau_pre: f32,
    pub tau_a: f32,
    pub tau_e: f32,
    pub tau_thr: f32,
    pub thr_inc: f32,
    pub refr_ms: f32,
    pub alpha: f32,
    pub c: f32,
    pub pb: f32,
    pub lam: f32,
    pub g: f32,
    pub r_hi: f32,
    pub r_lo: f32,
    pub rate_in: f32,
    pub eta_s: f32,
    pub eta_pv: f32,
    pub eta_ip: f32,
    pub eta_y: f32,
    pub decay: f32,
    pub pv_gain: f32,
    pub e_max: f32,
    pub g_soma: f32,
    pub eta_a: f32,
    pub noise: f32,
    pub fb_learn: bool,
    pub graded: i32,
    pub gnorm: bool,
    pub eta_v: f32,
    pub stp: bool,
    pub learn_from: usize,
    pub hetero: bool,
}

/// Estado de una capa: slices sobre los arrays de numpy (o vacíos donde el núcleo no los usa).
#[derive(Default)]
pub struct Layer<'a> {
    pub n: usize,
    pub m: usize,
    pub eta: f32,
    pub rho: f32,
    pub wt: &'a mut [f32],
    pub yt: &'a mut [f32],
    pub st: &'a mut [f32],
    pub bias: &'a mut [f32],
    pub wpv: &'a mut [f32],
    pub abias: &'a mut [f32],
    pub v: &'a mut [f32],
    pub u: &'a mut [f32],
    pub thr: &'a mut [f32],
    pub xpre: &'a mut [f32],
    pub erate: &'a mut [f32],
    pub refr: &'a mut [c_int],
    pub cnt_e: &'a mut [f32],
    pub cnt_b: &'a mut [f32],
    pub avar: &'a mut [f32],
    pub rec_e: Option<&'a mut [f32]>,
    pub rec_b: Option<&'a mut [f32]>,
    pub rec_u: Option<&'a mut [f32]>,
    pub rec_x: Option<&'a mut [f32]>,
    pub conn: Conn<'a>,
}

impl Layer<'_> {
    fn units(&self) -> usize {
        self.n / self.m
    }
}

#[inline(always)]
fn xs(s: &mut [u64; 2]) -> u64 {
    let (mut a, b) = (s[0], s[1]);
    s[0] = b;
    a ^= a << 23;
    a ^= a >> 17;
    a ^= b ^ (b >> 26);
    s[1] = a;
    a.wrapping_add(b)
}
#[inline(always)]
fn unif(s: &mut [u64; 2]) -> f32 {
    ((xs(s) >> 40) as f64 * (1.0 / 16777216.0)) as f32
}
#[inline(always)]
fn gauss(s: &mut [u64; 2]) -> f32 {
    // mismo orden de llamadas que gcc en _core.c (izquierda a derecha); verificado por los tests
    let a = unif(s);
    let b = unif(s);
    let c = unif(s);
    let d = unif(s);
    (a + b + c + d - 2.0) * 1.7320508
}
#[inline(always)]
fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Fuente de azar de una presentación. Cada sorteo dice para qué es (entrada j, ráfaga o ruido
/// de la neurona i de la capa l, en el paso t): con xorshift el contexto se ignora y manda el
/// orden de las llamadas; con el contador el número depende sólo del contexto (paralelizable).
pub trait Azar {
    fn entrada(&mut self, t: usize, j: usize) -> f32;
    fn rafaga(&mut self, t: usize, l: usize, i: usize) -> f32;
    fn ruido(&mut self, t: usize, l: usize, i: usize) -> f32;
}

/// El generador original del núcleo de dendritas (xorshift128+ secuencial).
pub struct Xorshift<'a>(pub &'a mut [u64; 2]);
impl Azar for Xorshift<'_> {
    #[inline(always)]
    fn entrada(&mut self, _t: usize, _j: usize) -> f32 {
        unif(self.0)
    }
    #[inline(always)]
    fn rafaga(&mut self, _t: usize, _l: usize, _i: usize) -> f32 {
        unif(self.0)
    }
    #[inline(always)]
    fn ruido(&mut self, _t: usize, _l: usize, _i: usize) -> f32 {
        gauss(self.0)
    }
}

pub use philox::Contador;

/// Azar por contador: Philox4x32-10 (Salmon et al. 2011, Random123; el de cuRAND y JAX).
pub mod philox {
    const M0: u32 = 0xD251_1F53;
    const M1: u32 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;
    pub const ENTRADA: u32 = 1;
    pub const RAFAGA: u32 = 2;
    pub const RUIDO: u32 = 3;

    #[inline(always)]
    fn mulhilo(a: u32, b: u32) -> (u32, u32) {
        let p = a as u64 * b as u64;
        ((p >> 32) as u32, p as u32)
    }
    /// Philox4x32 con 10 rondas.
    #[inline(always)]
    pub fn philox4x32_10(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
        for r in 0..10 {
            if r > 0 {
                k[0] = k[0].wrapping_add(W0);
                k[1] = k[1].wrapping_add(W1);
            }
            let (h0, l0) = mulhilo(M0, c[0]);
            let (h1, l1) = mulhilo(M1, c[2]);
            c = [h1 ^ c[1] ^ k[0], l1, h0 ^ c[3] ^ k[1], l0];
        }
        c
    }
    #[inline(always)]
    pub fn u01(w: u32) -> f32 {
        (w >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    /// clave = semilla (64 bits); contador = (índice, paso, flujo | capa << 8, presentación).
    /// Entrada de Poisson: la entrada j usa la palabra j % 4 del bloque j / 4 (las cuatro
    /// palabras de Philox son independientes); el último bloque se guarda para no recalcularlo.
    pub struct Contador {
        pub clave: u64,
        pub presentacion: u64,
        cache_tb: (usize, usize),
        cache_w: [u32; 4],
    }
    impl Contador {
        pub fn new(clave: u64, presentacion: u64) -> Self {
            Contador { clave, presentacion, cache_tb: (usize::MAX, usize::MAX), cache_w: [0; 4] }
        }
        #[inline(always)]
        pub fn bloque(&self, t: usize, flujo: u32, i: usize) -> [u32; 4] {
            let c = [i as u32, t as u32, flujo, self.presentacion as u32];
            let k = [self.clave as u32, (self.clave >> 32) as u32 ^ (self.presentacion >> 32) as u32];
            philox4x32_10(c, k)
        }
    }
    impl super::Azar for Contador {
        #[inline(always)]
        fn entrada(&mut self, t: usize, j: usize) -> f32 {
            let b = j / 4;
            if self.cache_tb != (t, b) {
                self.cache_w = self.bloque(t, ENTRADA, b);
                self.cache_tb = (t, b);
            }
            u01(self.cache_w[j % 4])
        }
        #[inline(always)]
        fn rafaga(&mut self, t: usize, l: usize, i: usize) -> f32 {
            u01(self.bloque(t, RAFAGA | (l as u32) << 8, i)[0])
        }
        #[inline(always)]
        fn ruido(&mut self, t: usize, l: usize, i: usize) -> f32 {
            let w = self.bloque(t, RUIDO | (l as u32) << 8, i);
            (u01(w[0]) + u01(w[1]) + u01(w[2]) + u01(w[3]) - 2.0) * 1.7320508
        }
    }
}

/// Plasticidad de una columna: m[j * uu + v] += d * x[j] para j = 0..x.len(), con m guardada
/// por filas de ancho uu (fila = presináptica, columna = unidad postsináptica). Es el lazo más
/// caliente del núcleo (una columna por evento postsináptico) y el mismo para W y para S.
///
/// En depuración (o con la característica `columna_segura`) corre la versión con control de
/// límites; en release, la que no lo tiene. Las dos dan lo mismo bit a bit (tests/columna.rs):
/// hacen la misma operación, en el mismo orden, sobre los mismos elementos.
#[inline(always)]
fn columna(m: &mut [f32], uu: usize, v: usize, x: &[f32], d: f32) {
    #[cfg(any(debug_assertions, feature = "columna_segura"))]
    columna_segura(m, uu, v, x, d);
    #[cfg(not(any(debug_assertions, feature = "columna_segura")))]
    columna_rapida(m, uu, v, x, d);
}

/// Versión con control de límites (la de referencia).
#[inline(always)]
pub fn columna_segura(m: &mut [f32], uu: usize, v: usize, x: &[f32], d: f32) {
    assert!(uu > 0 && v < uu && x.len() * uu <= m.len());
    for (fila, &xj) in m.chunks_exact_mut(uu).zip(x) {
        fila[v] += d * xj;
    }
}

/// Versión sin control de límites por elemento. Es el único `unsafe` del cálculo.
#[inline(always)]
pub fn columna_rapida(m: &mut [f32], uu: usize, v: usize, x: &[f32], d: f32) {
    // Límites, una vez, antes del lazo (fallan con pánico, nunca con acceso inválido):
    assert!(uu > 0, "columna: ancho de fila 0");
    assert!(v < uu, "columna: columna {v} fuera de [0, {uu})");
    let filas = x.len();
    assert!(filas.checked_mul(uu).is_some_and(|n| n <= m.len()), "columna: {filas} filas de {uu} no caben en {}", m.len());
    let p = m.as_mut_ptr();
    for (j, &xj) in x.iter().enumerate() {
        // SAFETY: j < filas y v < uu, así que j * uu + v <= (filas - 1) * uu + (uu - 1)
        // = filas * uu - 1 < m.len() (por la tercera aserción; filas * uu no desborda). El
        // puntero es de `m`, prestado en exclusiva (&mut) durante toda la función, así que
        // nadie más lee ni escribe ese elemento mientras tanto.
        unsafe { *p.add(j * uu + v) += d * xj };
    }
}

/// Memoria de trabajo de una presentación (en C eran arrays estáticos de MAXL x MAXN). Se
/// reutiliza entre llamadas del mismo hilo (como los estáticos del C, que tampoco se limpian:
/// `isb` sólo se lee en los eventos del paso, que lo escriben antes).
#[derive(Default)]
struct Scratch {
    ev: Vec<Vec<usize>>,
    isb: Vec<Vec<f32>>,
    xb: Vec<Vec<f32>>,
    iu: Vec<f32>,
    au: Vec<f32>,
}

/// Una presentación de T pasos. Devuelve 0, o el mismo código de error que el C.
pub fn run_layers<A: Azar>(ly: &mut [Layer], p: &Params, rng: &mut A, x: &[f32], label: i32, classes: i32, learn: bool) -> i32 {
    let ll = ly.len() - 1;
    let dm = (-1.0f32 / p.tau_m).exp();
    let dp = (-1.0f32 / p.tau_pre).exp();
    let da = (-1.0f32 / p.tau_a).exp();
    let de = (-1.0f32 / p.tau_e).exp();
    let dth = (-1.0f32 / p.tau_thr).exp();
    let lpb = (p.pb / (1.0 - p.pb)).ln();
    let kx = if p.graded > 0 { p.graded as f32 } else { 1.0 };
    if ll >= MAXL {
        return -1;
    }
    for (l, y) in ly.iter_mut().enumerate() {
        if y.n > MAXN {
            return -2;
        }
        if l > 0 {
            y.v.fill(0.0);
            y.thr.fill(0.0);
            y.erate.fill(0.0);
            y.refr.fill(0);
            y.cnt_e.fill(0.0);
            y.cnt_b.fill(0.0);
            y.u.fill(p.c);
        }
        y.xpre.fill(0.0);
    }
    if classes <= 0 {
        return -4; // en C: división por cero
    }
    let per = (ly[ll].n / classes as usize) as i32;
    let maxu = ly.iter().map(|y| y.units()).max().unwrap_or(0);
    let mut s = SCRATCH.with(|c| c.take());
    s.ev.resize_with(ll + 1, Vec::new);
    s.isb.resize_with(ll + 1, Vec::new);
    s.xb.resize_with(ll + 1, Vec::new);
    for (l, y) in ly.iter().enumerate() {
        s.ev[l].reserve(y.n);
        if s.isb[l].len() < y.n {
            s.isb[l].resize(y.n, 0.0);
            s.xb[l].resize(y.n, 0.0);
        }
    }
    if s.iu.len() < maxu {
        s.iu.resize(maxu, 0.0);
        s.au.resize(maxu, 0.0);
    }
    let r = steps(ly, p, rng, x, label, ll, per, &mut s, (dm, dp, da, de, dth, lpb, kx), learn);
    SCRATCH.with(|c| c.replace(s));
    r
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}

#[allow(clippy::too_many_arguments)]
fn steps<A: Azar>(ly: &mut [Layer], p: &Params, rng: &mut A, x: &[f32], label: i32, ll: usize, per: i32, s: &mut Scratch,
         k: (f32, f32, f32, f32, f32, f32, f32), learn: bool) -> i32 {
    let (dm, dp, da, de, dth, lpb, kx) = k;
    let tgt_of = |i: usize| if per > 0 && (i as i32) / per == label { p.r_hi } else { p.r_lo };

    for t in 0..p.t {
        // 1. entrada de Poisson
        s.ev[0].clear();
        for (j, &xj) in x.iter().enumerate() {
            if xj > 0.0 && rng.entrada(t, j) < p.rate_in * xj {
                s.ev[0].push(j);
                s.isb[0][j] = 0.0;
            }
        }
        // 2. de abajo hacia arriba
        for l in 1..=ll {
            let (lo, hi) = ly.split_at_mut(l);
            let (prev, y) = (&lo[l - 1], &mut hi[0]);
            let (n, ml, uu, mp) = (y.n, y.m, y.units(), prev.m);
            let inv = 1.0f32 / mp as f32;
            let iu = &mut s.iu[..uu];
            iu.fill(0.0);
            let lista = !y.conn.cout_ptr.is_empty();
            for &j in &s.ev[l - 1] {
                let pj = j / mp;
                let w = &y.wt[pj * uu..(pj + 1) * uu];
                let k = if p.stp { 1.0 } else { 1.0 + kx * s.isb[l - 1][j] };
                if lista {
                    let (a0, a1) = (y.conn.cout_ptr[pj] as usize, y.conn.cout_ptr[pj + 1] as usize);
                    for &v in &y.conn.cout_idx[a0..a1] {
                        iu[v as usize] += k * w[v as usize];
                    }
                } else {
                    for (a, &b) in iu.iter_mut().zip(w) {
                        *a += k * b;
                    }
                }
            }
            let mut pv = 0.0f32;
            for &e in y.erate.iter() {
                pv += e;
            }
            pv *= p.pv_gain / n as f32;
            let (ev, isb) = (&mut s.ev[l], &mut s.isb[l][..n]);
            ev.clear();
            let (thr, refr, bias, wpv) = (&mut y.thr[..n], &mut y.refr[..n], &y.bias[..n], &y.wpv[..n]);
            let (vm, um, er, abias, avar) = (&mut y.v[..n], &y.u[..n], &y.erate[..n], &y.abias[..n], &mut y.avar[..n]);
            let (ce, cb) = (&mut y.cnt_e[..n], &mut y.cnt_b[..n]);
            let teach = l == ll && label >= 0 && p.g_soma != 0.0;
            for i in 0..n {
                thr[i] *= dth;
                if refr[i] > 0 {
                    refr[i] -= 1;
                    continue;
                }
                let mut cur = bias[i] + iu[i / ml] * inv - wpv[i] * pv;
                if teach {
                    cur += p.g_soma * (tgt_of(i) - er[i]) / p.r_hi;
                }
                if p.noise > 0.0 {
                    cur += p.noise * rng.ruido(t, l, i);
                }
                vm[i] = vm[i] * dm + cur;
                if vm[i] >= 1.0 + thr[i] {
                    vm[i] = 0.0;
                    refr[i] = p.refr_ms as c_int;
                    thr[i] += p.thr_inc;
                    let mut h = if p.e_max > 0.0 { 1.0 - er[i] / p.e_max } else { 1.0 };
                    if h < 0.0 {
                        h = 0.0;
                    }
                    let mut pr = 0.0f32;
                    if um[i] > 0.0 {
                        let mut z = um[i] - p.c - abias[i];
                        if p.gnorm && l < ll {
                            avar[i] += p.eta_v * (z * z - avar[i]);
                            z /= (avar[i] + 1e-3).sqrt();
                        }
                        pr = sigm(p.alpha * h * z + lpb);
                    }
                    let b = if p.graded > 0 {
                        let kp = p.graded as f32 * pr;
                        let f = kp.floor();
                        (f + if rng.rafaga(t, l, i) < kp - f { 1.0 } else { 0.0 }) / p.graded as f32
                    } else if pr > 0.0 && rng.rafaga(t, l, i) < pr {
                        1.0
                    } else {
                        0.0
                    };
                    ev.push(i);
                    isb[i] = b;
                    ce[i] += 1.0;
                    cb[i] += b;
                }
            }
        }
        // 3. de arriba hacia abajo: apicales
        {
            let y = &mut ly[ll];
            for i in 0..y.n {
                y.u[i] = if label >= 0 { p.c + p.g * (tgt_of(i) - y.erate[i]) / p.r_hi } else { p.c };
            }
        }
        for l in (1..ll).rev() {
            let up_m = ly[l + 1].m;
            let y = &mut ly[l];
            let (n, ml, uu) = (y.n, y.m, y.units());
            let inv = 1.0f32 / up_m as f32;
            let au = &mut s.au[..uu];
            au.fill(0.0);
            for &k in &s.ev[l + 1] {
                let w = k / up_m;
                for (a, &sv) in au.iter_mut().zip(&y.st[w * uu..(w + 1) * uu]) {
                    *a -= sv;
                }
                let kb = if p.stp { s.isb[l + 1][k] } else { 1.0 + kx * s.isb[l + 1][k] };
                if kb > 0.0 {
                    for (a, &yv) in au.iter_mut().zip(&y.yt[w * uu..(w + 1) * uu]) {
                        *a += kb * yv;
                    }
                }
            }
            for i in 0..n {
                y.u[i] = y.u[i] * da + (1.0 - da) * p.c + au[i / ml] * inv;
            }
        }
        // 4. trazas presinápticas (y su media por ensamble) y tasas propias
        for (l, y) in ly.iter_mut().enumerate() {
            let (ml, uu) = (y.m, y.units());
            for xp in y.xpre.iter_mut() {
                *xp *= dp;
            }
            for &i in &s.ev[l] {
                y.xpre[i] += 1.0;
            }
            let xb = &mut s.xb[l];
            if ml == 1 {
                xb[..y.n].copy_from_slice(y.xpre);
            } else {
                xb[..uu].fill(0.0);
                for (i, &xp) in y.xpre.iter().enumerate() {
                    xb[i / ml] += xp;
                }
                for v in xb[..uu].iter_mut() {
                    *v /= ml as f32;
                }
            }
            if l > 0 {
                for e in y.erate.iter_mut() {
                    *e *= de;
                }
                for &i in &s.ev[l] {
                    y.erate[i] += 1.0 - de;
                }
            }
        }
        // registro (tests)
        for (l, y) in ly.iter_mut().enumerate() {
            let n = y.n;
            if let (Some(re), Some(rb)) = (y.rec_e.as_deref_mut(), y.rec_b.as_deref_mut()) {
                let (re, rb) = (&mut re[t * n..(t + 1) * n], &mut rb[t * n..(t + 1) * n]);
                re.fill(0.0);
                rb.fill(0.0);
                for &i in &s.ev[l] {
                    re[i] = 1.0;
                    rb[i] = s.isb[l][i];
                }
            }
            if let Some(rx) = y.rec_x.as_deref_mut() {
                rx[t * n..(t + 1) * n].copy_from_slice(y.xpre);
            }
            if l > 0 {
                if let Some(ru) = y.rec_u.as_deref_mut() {
                    ru[t * n..(t + 1) * n].copy_from_slice(y.u);
                }
            }
        }
        if !learn {
            continue;
        }
        // 5. plasticidad: sólo señales locales de cada sinapsis
        for l in p.learn_from.max(1)..=ll {
            let up = ly[l - 1].units();
            let y = &mut ly[l];
            let (n, ml, uu) = (y.n, y.m, y.units());
            let xp = &s.xb[l - 1][..up];
            let wt = &mut y.wt[..up * uu];
            // media de la traza presináptica (heterosináptica, red densa): una vez por paso
            let xm_densa = if p.hetero && y.conn.cin_ptr.is_empty() && y.conn.mask.is_none() {
                let mut a = 0.0f32;
                for &v in xp.iter() {
                    a += v;
                }
                a / up as f32
            } else {
                0.0
            };
            for &i in &s.ev[l] {
                let v = i / ml;
                assert!(v < uu);
                let d = y.eta * (s.isb[l][i] - p.pb - p.lam) / ml as f32;
                if !y.conn.cin_ptr.is_empty() {
                    // sólo las sinapsis existentes (mismo orden de j que la máscara)
                    let (a0, a1) = (y.conn.cin_ptr[v] as usize, y.conn.cin_ptr[v + 1] as usize);
                    let xm = if p.hetero {
                        let mut a = 0.0f32;
                        for &j in &y.conn.cin_idx[a0..a1] {
                            a += xp[j as usize];
                        }
                        a / (a1 - a0).max(1) as f32
                    } else {
                        0.0
                    };
                    for &j in &y.conn.cin_idx[a0..a1] {
                        let j = j as usize;
                        wt[j * uu + v] += d * (xp[j] - xm);
                        if p.decay > 0.0 {
                            wt[j * uu + v] *= 1.0 - p.decay / ml as f32;
                        }
                    }
                } else if let Some(mk) = y.conn.mask {
                    // densa con las sinapsis ausentes congeladas en 0 (referencia de la local)
                    let xm = if p.hetero {
                        let (mut a, mut k) = (0.0f32, 0usize);
                        for j in 0..up {
                            if mk[j * uu + v] != 0 {
                                a += xp[j];
                                k += 1;
                            }
                        }
                        a / k.max(1) as f32
                    } else {
                        0.0
                    };
                    for j in 0..up {
                        if mk[j * uu + v] != 0 {
                            wt[j * uu + v] += d * (xp[j] - xm);
                        }
                    }
                    if p.decay > 0.0 {
                        for j in 0..up {
                            if mk[j * uu + v] != 0 {
                                wt[j * uu + v] *= 1.0 - p.decay / ml as f32;
                            }
                        }
                    }
                } else if p.hetero {
                    for j in 0..up {
                        wt[j * uu + v] += d * (xp[j] - xm_densa);
                    }
                    if p.decay > 0.0 {
                        for row in wt.chunks_exact_mut(uu) {
                            row[v] *= 1.0 - p.decay / ml as f32;
                        }
                    }
                } else {
                    columna(wt, uu, v, xp, d);
                    if p.decay > 0.0 {
                        for row in wt.chunks_exact_mut(uu) {
                            row[v] *= 1.0 - p.decay / ml as f32;
                        }
                    }
                }
            }
            let mut pv = 0.0f32;
            for &e in y.erate.iter() {
                pv += e;
            }
            pv /= n as f32;
            for i in 0..n {
                let err = y.erate[i] - y.rho;
                y.wpv[i] += p.eta_pv * err * pv;
                if y.wpv[i] < 0.0 {
                    y.wpv[i] = 0.0;
                }
                y.bias[i] -= p.eta_ip * err;
            }
        }
        // SST (fásica por unidad y tónica por neurona); feedback opcional Kolen-Pollack
        for l in 1..ll {
            if l < p.learn_from {
                continue;
            }
            let (uu_up, mu) = (ly[l + 1].units(), ly[l + 1].m);
            let y = &mut ly[l];
            let (ml, uu) = (y.m, y.units());
            let xu = &s.xb[l + 1][..uu_up];
            let st = &mut y.st[..uu_up * uu];
            for &i in &s.ev[l] {
                let v = i / ml;
                assert!(v < uu);
                let db = s.isb[l][i] - p.pb;
                let d = p.eta_s * db / ml as f32;
                columna(st, uu, v, xu, d);
                y.abias[i] += p.eta_a * db;
            }
            if p.fb_learn {
                let xp = &s.xb[l][..uu];
                for &k in &s.ev[l + 1] {
                    let w = k / mu;
                    let d = p.eta_y * (s.isb[l + 1][k] - p.pb - p.lam) / mu as f32;
                    let keep = 1.0 - p.decay / mu as f32;
                    for (yv, &xv) in y.yt[w * uu..(w + 1) * uu].iter_mut().zip(xp) {
                        *yv = *yv * keep + d * xv;
                    }
                }
            }
        }
    }
    0
}

// ----------------------------------------------------------------------------- frontera C

/// SAFETY: `pp` es null o apunta a `len` punteros; `pp[l]`, si no es null, a `n` floats válidos
/// y sin alias con ningún otro array que se convierta en esta llamada.
unsafe fn slice<'a, T>(pp: *mut *mut T, l: usize, n: usize) -> Option<&'a mut [T]> {
    if pp.is_null() {
        return None;
    }
    let p = *pp.add(l);
    if p.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts_mut(p, n))
    }
}

/// # Safety
/// `net` apunta a un `Net` armado como lo hace `net.py`: `n` y `m` con L+1 enteros; los arrays
/// por neurona de cada capa con n[l] floats; WT[l] con U[l-1] x U[l]; YT[l] y ST[l] (l = 1..L-1)
/// con U[l+1] x U[l]; los registros, si están, con T x n[l]; `x` con n[0] floats. Ningún array
/// comparte memoria con otro.
/// Azar por contador (Philox): `rng[0]` es la clave y `rng[1]` cuenta las presentaciones.
#[no_mangle]
pub unsafe extern "C" fn run(net: *mut Net, x: *const f32, label: c_int, classes: c_int, learn: c_int) -> c_int {
    run_con(net, x, label, classes, learn, true)
}

/// El azar original (xorshift secuencial): para verificar el puerto contra el C de dendritas.
///
/// # Safety
/// Como `run`.
#[no_mangle]
pub unsafe extern "C" fn run_xorshift(net: *mut Net, x: *const f32, label: c_int, classes: c_int, learn: c_int) -> c_int {
    run_con(net, x, label, classes, learn, false)
}

unsafe fn run_con(net: *mut Net, x: *const f32, label: c_int, classes: c_int, learn: c_int, contador: bool) -> c_int {
    let nt = &mut *net;
    if nt.l < 0 || nt.l as usize >= MAXL {
        return -1;
    }
    let ll = nt.l as usize;
    let nn = std::slice::from_raw_parts(nt.n, ll + 1);
    let mm = std::slice::from_raw_parts(nt.m, ll + 1);
    let eta = std::slice::from_raw_parts(nt.eta, ll + 1);
    let rho = std::slice::from_raw_parts(nt.rho, ll + 1);
    let t = nt.t.max(0) as usize;
    let mut ly: Vec<Layer> = Vec::with_capacity(ll + 1);
    for l in 0..=ll {
        let (n, m) = (nn[l] as usize, (mm[l] as usize).max(1));
        let u = n / m;
        let mut y = Layer { n, m, eta: eta[l], rho: rho[l], ..Default::default() };
        y.xpre = slice(nt.xpre, l, n).unwrap_or_default();
        if y.xpre.len() != n {
            return -3;
        }
        y.rec_e = slice(nt.rec_e, l, t * n);
        y.rec_b = if y.rec_e.is_some() { slice(nt.rec_b, l, t * n) } else { None };
        y.rec_x = slice(nt.rec_x, l, t * n);
        if l > 0 {
            if nt.wt.is_null() || nt.v.is_null() {
                return -3;
            }
            let up = nn[l - 1] as usize / (mm[l - 1] as usize).max(1);
            y.wt = slice(nt.wt, l, up * u).unwrap_or_default();
            if l < ll {
                let uu = nn[l + 1] as usize / (mm[l + 1] as usize).max(1);
                y.yt = slice(nt.yt, l, uu * u).unwrap_or_default();
                y.st = slice(nt.st, l, uu * u).unwrap_or_default();
            }
            y.bias = slice(nt.bias, l, n).unwrap_or_default();
            y.wpv = slice(nt.wpv, l, n).unwrap_or_default();
            y.abias = slice(nt.abias, l, n).unwrap_or_default();
            y.v = slice(nt.v, l, n).unwrap_or_default();
            y.u = slice(nt.u, l, n).unwrap_or_default();
            y.thr = slice(nt.thr, l, n).unwrap_or_default();
            y.erate = slice(nt.erate, l, n).unwrap_or_default();
            y.refr = slice(nt.refr, l, n).unwrap_or_default();
            y.cnt_e = slice(nt.cnt_e, l, n).unwrap_or_default();
            y.cnt_b = slice(nt.cnt_b, l, n).unwrap_or_default();
            y.avar = slice(nt.avar, l, n).unwrap_or_default();
            y.rec_u = slice(nt.rec_u, l, t * n);
            if !nt.mask.is_null() {
                y.conn.mask = slice(nt.mask, l, up * u).map(|m| &*m);
            }
            if !nt.cout_ptr.is_null() {
                if let (Some(op), Some(ip)) = (slice(nt.cout_ptr, l, up + 1), slice(nt.cin_ptr, l, u + 1)) {
                    let mono = |v: &[c_int]| v[0] == 0 && v.windows(2).all(|w| w[0] <= w[1]);
                    if !mono(op) || !mono(ip) {
                        return -3;
                    }
                    let (no, ni) = (op[up] as usize, ip[u] as usize);
                    let oi = slice(nt.cout_idx, l, no);
                    let ii = slice(nt.cin_idx, l, ni);
                    match (oi, ii) {
                        (Some(oi), Some(ii)) => {
                            if oi.iter().any(|&v| v < 0 || v as usize >= u) || ii.iter().any(|&j| j < 0 || j as usize >= up) {
                                return -3;
                            }
                            y.conn.cout_ptr = op; y.conn.cout_idx = oi; y.conn.cin_ptr = ip; y.conn.cin_idx = ii;
                        }
                        _ => return -3,
                    }
                }
            }
            let per_neuron = [&y.bias, &y.wpv, &y.abias, &y.v, &y.u, &y.thr, &y.erate, &y.cnt_e, &y.cnt_b, &y.avar];
            let fb_ok = l == ll || (y.yt.len() == y.st.len() && !y.st.is_empty());
            if y.wt.len() != up * u || y.refr.len() != n || per_neuron.iter().any(|a| a.len() != n) || !fb_ok {
                return -3; // en C: puntero nulo, acceso inválido
            }
        }
        ly.push(y);
    }
    let p = Params {
        t,
        tau_m: nt.tau_m,
        tau_pre: nt.tau_pre,
        tau_a: nt.tau_a,
        tau_e: nt.tau_e,
        tau_thr: nt.tau_thr,
        thr_inc: nt.thr_inc,
        refr_ms: nt.refr_ms,
        alpha: nt.alpha,
        c: nt.c,
        pb: nt.pb,
        lam: nt.lam,
        g: nt.g,
        r_hi: nt.r_hi,
        r_lo: nt.r_lo,
        rate_in: nt.rate_in,
        eta_s: nt.eta_s,
        eta_pv: nt.eta_pv,
        eta_ip: nt.eta_ip,
        eta_y: nt.eta_y,
        decay: nt.decay,
        pv_gain: nt.pv_gain,
        e_max: nt.e_max,
        g_soma: nt.g_soma,
        eta_a: nt.eta_a,
        noise: nt.noise,
        fb_learn: nt.fb_learn != 0,
        graded: nt.graded,
        gnorm: nt.gnorm != 0,
        eta_v: nt.eta_v,
        stp: nt.stp != 0,
        learn_from: nt.learn_from.max(0) as usize,
        hetero: nt.hetero != 0,
    };
    let xs = std::slice::from_raw_parts(x, nn[0] as usize);
    if contador {
        let mut az = Contador::new(nt.rng[0], nt.rng[1]);
        let r = run_layers(&mut ly, &p, &mut az, xs, label, classes, learn != 0);
        if r == 0 {
            nt.rng[1] = nt.rng[1].wrapping_add(1);
        }
        r
    } else {
        let mut rng = nt.rng;
        let r = run_layers(&mut ly, &p, &mut Xorshift(&mut rng), xs, label, classes, learn != 0);
        nt.rng = rng;
        r
    }
}

/// # Safety
/// `net` apunta a un `Net` válido.
/// Azar por contador: la clave es la semilla y el contador de presentaciones vuelve a 0.
#[no_mangle]
pub unsafe extern "C" fn seed(net: *mut Net, s: u64) {
    (*net).rng = [s, 0];
}

/// # Safety
/// `net` apunta a un `Net` válido.
#[no_mangle]
pub unsafe extern "C" fn seed_xorshift(net: *mut Net, s: u64) {
    let nt = &mut *net;
    nt.rng = [s.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1), (s.wrapping_add(7)).wrapping_mul(0xBF58_476D_1CE4_E5B9).wrapping_add(3)];
    for _ in 0..20 {
        xs(&mut nt.rng);
    }
}

/// Tamaño del struct y desplazamiento de cada campo, en el orden de `_fields_` de net.py. Los
/// tests lo comparan con ctypes para detectar a tiempo un cambio del struct en dendritas.
///
/// # Safety
/// `out` apunta a `cap` enteros de 64 bits.
#[no_mangle]
pub unsafe extern "C" fn nucleo_layout(out: *mut u64, cap: c_int) -> c_int {
    use std::mem::offset_of;
    let v: [usize; 65] = [
        std::mem::size_of::<Net>(),
        offset_of!(Net, l), offset_of!(Net, t), offset_of!(Net, n), offset_of!(Net, m),
        offset_of!(Net, wt), offset_of!(Net, yt), offset_of!(Net, st), offset_of!(Net, bias),
        offset_of!(Net, wpv), offset_of!(Net, abias), offset_of!(Net, v), offset_of!(Net, u),
        offset_of!(Net, thr), offset_of!(Net, xpre), offset_of!(Net, erate), offset_of!(Net, refr),
        offset_of!(Net, cnt_e), offset_of!(Net, cnt_b), offset_of!(Net, rec_e), offset_of!(Net, rec_b),
        offset_of!(Net, rec_u), offset_of!(Net, rec_x), offset_of!(Net, tau_m), offset_of!(Net, tau_pre),
        offset_of!(Net, tau_a), offset_of!(Net, tau_e), offset_of!(Net, tau_thr), offset_of!(Net, thr_inc),
        offset_of!(Net, refr_ms), offset_of!(Net, alpha), offset_of!(Net, c), offset_of!(Net, pb),
        offset_of!(Net, lam), offset_of!(Net, g), offset_of!(Net, r_hi), offset_of!(Net, r_lo),
        offset_of!(Net, rate_in), offset_of!(Net, eta), offset_of!(Net, eta_s), offset_of!(Net, eta_pv),
        offset_of!(Net, eta_ip), offset_of!(Net, eta_y), offset_of!(Net, decay), offset_of!(Net, rho),
        offset_of!(Net, pv_gain), offset_of!(Net, e_max), offset_of!(Net, g_soma), offset_of!(Net, eta_a),
        offset_of!(Net, noise), offset_of!(Net, fb_learn), offset_of!(Net, graded), offset_of!(Net, gnorm),
        offset_of!(Net, eta_v), offset_of!(Net, avar), offset_of!(Net, stp), offset_of!(Net, learn_from),
        offset_of!(Net, rng), offset_of!(Net, mask), offset_of!(Net, cout_ptr), offset_of!(Net, cout_idx),
        offset_of!(Net, cin_ptr), offset_of!(Net, cin_idx), offset_of!(Net, hetero), 0,
    ];
    let k = v.len() - 1;
    for (i, &x) in v[..k].iter().enumerate().take(cap.max(0) as usize) {
        *out.add(i) = x as u64;
    }
    k as c_int
}
