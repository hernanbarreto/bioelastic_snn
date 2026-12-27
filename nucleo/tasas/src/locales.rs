//! Capas de campo receptivo local (`experiments/pila_capas.py`), y capas completas por lotes. En una capa local cada posición de la grilla tiene
//! sus neuronas y sus propios pesos, y ve solo su parche de la capa de abajo. Aprende sobre los mismos arreglos de la `Pila` de Python.
//!
//! Los productos los hace el OpenBLAS de NumPy, por puntero, con los mismos argumentos salvo la distancia entre filas, que no entra en la
//! cuenta: así el resultado es el mismo bit a bit. Lo que se ahorra es lo de alrededor, juntar los parches, trasponer y los arreglos temporales.

use std::os::raw::c_void;

use serde::Deserialize;
use serde_json::json;

use crate::blas::{sgemv, sgevm};
use crate::capas::{mas, sigmoide, Regla};
use crate::externo::{Blas, Gemm, FILAS, NO, TRAS};
use crate::ffi::{a_c, en_paralelo, protegida, Lazos};
use crate::mate::Funciones;

/// Una capa: `pos` posiciones de `c` neuronas con `fan` entradas cada una; las completas tienen una posición.
#[derive(Deserialize, Clone, Copy)]
struct Capa {
    n_in: usize,
    pos: usize,
    c: usize,
    fan: usize,
    local: bool,
}

impl Capa {
    fn n(&self) -> usize {
        self.pos * self.c
    }
    fn sinapsis(&self) -> usize {
        self.n() * self.fan
    }
}

#[derive(Deserialize)]
struct Conf {
    /// Las ocultas y, al final, la salida.
    capas: Vec<Capa>,
    lote: usize,
    muestras: usize,
    regla: Regla,
    amp: f64,
    gain: f64,
    lee_todas: bool,
    con_directo: bool,
    con_relevo: bool,
    /// Por miembro.
    eta: Vec<f32>,
    relevo: Vec<f32>,
    directo: Vec<f32>,
    kp: Option<Vec<f32>>,
    costo: Option<Vec<f32>>,
}

struct Miembro<'a> {
    s: usize,
    w: Vec<&'a mut [f32]>,
    b: Vec<&'a mut [f32]>,
    y: Vec<&'a mut [f32]>,
    f: Vec<&'a mut [f32]>,
    /// Por capa local, la entrada que ve cada sinapsis de una posición.
    idx: Vec<&'a [i64]>,
    xs: &'a [f32],
    ys: &'a [i64],
    llega: &'a [u8],
    ok: &'a mut [u8],
}

struct Trabajo {
    corte: Vec<usize>,
    /// Lote por unidades: la actividad y el cambio de cada capa.
    e: Vec<Vec<f32>>,
    d: Vec<Vec<f32>>,
    /// Lo que lee la salida cuando lee todas.
    todas: Vec<f32>,
    /// Lo que ve cada posición, una después de otra: lote por entradas.
    g: Vec<Vec<f32>>,
    u: Vec<f32>,
    v: Vec<f32>,
    /// Una posición: su actividad o su cambio, y el producto de aprender.
    q: Vec<f32>,
    dw: Vec<f32>,
}

/// c = a @ b, con a (m, k) y b (k, n) por filas, o b (n, k) si `tb`; `ta`: a viene como (k, m). Con una sola muestra NumPy hace otro producto.
#[allow(clippy::too_many_arguments)]
fn gemm(f: Gemm<f32>, (m, k, n): (usize, usize, usize), a: &[f32], ta: bool, b: &[f32], tb: bool, paso_b: usize, c: &mut [f32]) {
    assert!(m > 1 && n > 1 && a.len() >= m * k && c.len() >= m * n && b.len() >= paso_b * (if tb { n } else { k } - 1) + if tb { k } else { n });
    let t = |t: bool| if t { TRAS } else { NO };
    let paso_a = if ta { m } else { k };
    // SEGURIDAD: los tamaños se comprobaron; `f` es cblas_sgemm (lo garantiza quien arma `Blas`).
    unsafe {
        f(FILAS, t(ta), t(tb), m as i64, n as i64, k as i64, 1.0, a.as_ptr(), paso_a as i64, b.as_ptr(), paso_b as i64, 0.0, c.as_mut_ptr(), n as i64)
    }
}

/// c (lote, n) = a (lote, k) @ w (n, k)^T.
fn ida(bl: &Blas, lote: usize, a: &[f32], w: &[f32], c: &mut [f32]) {
    let (k, n) = (a.len() / lote, c.len() / lote);
    if lote == 1 {
        sgemv(w, a, c);
    } else {
        gemm(bl.sgemm, (lote, k, n), a, false, w, true, k, c);
    }
}

/// c (lote, n) = d (lote, k) @ m (k, n), con `paso` entre las filas de m.
fn vuelta(bl: &Blas, lote: usize, d: &[f32], m: &[f32], paso: usize, c: &mut [f32]) {
    let (k, n) = (d.len() / lote, c.len() / lote);
    if lote == 1 {
        sgevm(d, m, paso, c);
    } else {
        gemm(bl.sgemm, (lote, k, n), d, false, m, false, paso, c);
    }
}

/// w (c, k) = d (lote, c)^T @ x (lote, k).
fn hebb(bl: &Blas, lote: usize, d: &[f32], x: &[f32], w: &mut [f32]) {
    let (c, k) = (d.len() / lote, x.len() / lote);
    if lote == 1 {
        for (w, d) in w.chunks_exact_mut(k).zip(d) {
            for (w, x) in w.iter_mut().zip(x) {
                *w = d * x;
            }
        }
    } else {
        gemm(bl.sgemm, (c, lote, k), d, true, x, false, k, w);
    }
}

/// Las filas de una posición, de (lote, unidades) a (lote, c).
fn partir(d: &[f32], c: &Capa, p: usize, q: &mut [f32]) {
    for (q, d) in q.chunks_exact_mut(c.c).zip(d.chunks_exact(c.n())) {
        q.copy_from_slice(&d[p * c.c..(p + 1) * c.c]);
    }
}

fn poner(hay: &mut bool, u: &mut [f32], v: &[f32]) {
    if *hay {
        mas(u, v);
    } else {
        u.copy_from_slice(v);
        *hay = true;
    }
}

impl Trabajo {
    fn nuevo(c: &Conf) -> Self {
        let (b, l) = (c.lote, c.capas.len() - 1);
        let mut corte = vec![0];
        for q in &c.capas[..l] {
            corte.push(corte.last().unwrap() + q.n());
        }
        let v = |n: usize| vec![0f32; n];
        let mayor = |f: &dyn Fn(&Capa) -> usize| c.capas.iter().map(f).max().unwrap();
        Self {
            e: c.capas.iter().map(|q| v(b * q.n())).collect(),
            d: c.capas.iter().map(|q| v(b * q.n())).collect(),
            todas: v(if c.lee_todas { b * corte[l] } else { 0 }),
            g: c.capas.iter().map(|q| v(if q.local { b * q.pos * q.fan } else { 0 })).collect(),
            u: v(b * mayor(&|q| q.n_in.max(q.n()))),
            v: v(b * mayor(&|q| q.n_in.max(q.n()).max(q.fan))),
            q: v(b * mayor(&|q| q.c)),
            dw: v(mayor(&|q| q.c * q.fan)),
            corte,
        }
    }
}

impl Miembro<'_> {
    fn pasada(&self, c: &Conf, bl: &Blas, t: &mut Trabajo, x: &[f32], fx: &Funciones) {
        let l = c.capas.len() - 1;
        for j in 0..=l {
            let k = &c.capas[j];
            let (abajo, esta) = t.e.split_at_mut(j);
            let ve: &[f32] = if j == 0 {
                x
            } else if j == l && c.lee_todas {
                for (i, q) in t.todas.chunks_exact_mut(t.corte[l]).enumerate() {
                    for (h, e) in abajo.iter().enumerate() {
                        let n = c.capas[h].n();
                        q[t.corte[h]..t.corte[h + 1]].copy_from_slice(&e[i * n..(i + 1) * n]);
                    }
                }
                &t.todas
            } else {
                &abajo[j - 1]
            };
            let e = &mut esta[0];
            if k.local {
                let uno = c.lote * k.fan;
                for p in 0..k.pos {
                    let (idx, g) = (&self.idx[j][p * k.fan..(p + 1) * k.fan], &mut t.g[j][p * uno..(p + 1) * uno]);
                    for (g, x) in g.chunks_exact_mut(k.fan).zip(ve.chunks_exact(k.n_in)) {
                        for (g, i) in g.iter_mut().zip(idx) {
                            *g = x[*i as usize];
                        }
                    }
                    let q = &mut t.q[..c.lote * k.c];
                    ida(bl, c.lote, g, &self.w[j][p * k.c * k.fan..(p + 1) * k.c * k.fan], q);
                    for (e, q) in e.chunks_exact_mut(k.n()).zip(q.chunks_exact(k.c)) {
                        e[p * k.c..(p + 1) * k.c].copy_from_slice(q);
                    }
                }
            } else {
                ida(bl, c.lote, ve, self.w[j], e);
            }
            for e in e.chunks_exact_mut(k.n()) {
                mas(e, self.b[j]);
            }
            sigmoide(c.gain as f32, e, fx);
        }
    }

    /// El cambio de la capa j llevado a la de abajo por m, con la forma de los pesos de j: en `sale`, (lote, n_in).
    #[allow(clippy::too_many_arguments)]
    fn volver(&self, c: &Conf, bl: &Blas, j: usize, d: &[f32], m: &[f32], q: &mut [f32], v: &mut [f32], sale: &mut [f32]) {
        let k = &c.capas[j];
        if !k.local {
            return vuelta(bl, c.lote, d, m, k.fan, sale);
        }
        sale.fill(0.0);
        let (q, v) = (&mut q[..c.lote * k.c], &mut v[..c.lote * k.fan]);
        for p in 0..k.pos {
            partir(d, k, p, q);
            vuelta(bl, c.lote, q, &m[p * k.c * k.fan..(p + 1) * k.c * k.fan], k.fan, v);
            let idx = &self.idx[j][p * k.fan..(p + 1) * k.fan];
            for (s, v) in sale.chunks_exact_mut(k.n_in).zip(v.chunks_exact(k.fan)) {
                for (i, v) in idx.iter().zip(v) {
                    s[*i as usize] += v;
                }
            }
        }
    }

    fn deltas(&self, c: &Conf, bl: &Blas, t: &mut Trabajo, clases: &[i64], llega: &[u8]) {
        let (l, lote) = (c.capas.len() - 1, c.lote);
        let sal = &c.capas[l];
        for (((d, o), clase), llega) in t.d[l].chunks_exact_mut(sal.c).zip(t.e[l].chunks_exact(sal.c)).zip(clases).zip(llega) {
            for (i, (d, o)) in d.iter_mut().zip(o).enumerate() {
                let v = (i == *clase as usize) as u8 as f32 - o;
                *d = if *llega == 0 || v.is_nan() { 0.0 } else { v.clamp(f32::MIN, f32::MAX) };
            }
        }
        if c.regla == Regla::Res {
            return;
        }
        let (gain, ag, amp) = (c.gain as f32, (c.amp * c.gain) as f32, c.amp as f32);
        for j in (0..l).rev() {
            let n = c.capas[j].n();
            let (d, arriba) = t.d.split_at_mut(j + 1);
            let dl = &arriba[l - j - 1];
            let (u, mut hay) = (&mut t.u[..lote * n], false);
            // un lugar de paso para lo que llega por cada camino; `volver` usa además `q` y `v`
            let camino = &mut t.dw;
            if camino.len() < lote * n {
                camino.resize(lote * n, 0.0);
            }
            let a = &mut camino[..lote * n];
            if c.regla == Regla::Bp {
                if c.lee_todas {
                    vuelta(bl, lote, dl, &self.w[l][t.corte[j]..], sal.fan, a);
                    poner(&mut hay, u, a);
                } else if j + 1 == l {
                    vuelta(bl, lote, dl, self.w[l], n, a);
                    poner(&mut hay, u, a);
                }
                if j + 1 < l {
                    self.volver(c, bl, j + 1, &arriba[0], self.w[j + 1], &mut t.q, &mut t.v, a);
                    poner(&mut hay, u, a);
                }
            } else {
                if j + 1 == l && !c.lee_todas {
                    vuelta(bl, lote, dl, self.f[j], n, a);
                    poner(&mut hay, u, a);
                } else if c.con_directo {
                    vuelta(bl, lote, dl, self.f[j], n, a);
                    a.iter_mut().for_each(|a| *a *= c.directo[self.s]);
                    poner(&mut hay, u, a);
                }
                if j + 1 < l && c.con_relevo {
                    self.volver(c, bl, j + 1, &arriba[0], self.y[j], &mut t.q, &mut t.v, a);
                    a.iter_mut().for_each(|a| *a *= c.relevo[self.s]);
                    poner(&mut hay, u, a);
                }
            }
            if !hay {
                u.fill(0.0);
            }
            if let (Some(costo), false) = (&c.costo, c.regla == Regla::Bp) {
                u.iter_mut().for_each(|u| *u -= costo[self.s]);
            }
            for ((d, u), e) in d[j].iter_mut().zip(&*u).zip(&t.e[j]) {
                *d = if c.regla == Regla::H3c {
                    let p = 0.5 + ag * (1.0 - e) * u;
                    // `clip` de NumPy: un NaN pasa
                    let p = if p < 0.0 {
                        0.0
                    } else if p > 1.0 {
                        1.0
                    } else {
                        p
                    };
                    (p - 0.5) * e / amp
                } else {
                    gain * e * (1.0 - e) * u
                };
            }
        }
    }

    fn cambiar(&mut self, c: &Conf, bl: &Blas, t: &mut Trabajo, x: &[f32]) {
        let (l, lote) = (c.capas.len() - 1, c.lote);
        let eta = c.eta[self.s] / lote as f32;
        let f = c.kp.as_ref().map(|k| 1.0 - k[self.s]);
        for j in if c.regla == Regla::Res { l } else { 0 }..=l {
            let k = &c.capas[j];
            let uno = k.c * k.fan;
            for p in 0..k.pos {
                let (q, dw) = (&mut t.q[..lote * k.c], &mut t.dw[..uno]);
                partir(&t.d[j], k, p, q);
                let ve: &[f32] = if k.local {
                    &t.g[j][p * lote * k.fan..(p + 1) * lote * k.fan]
                } else if j == 0 {
                    x
                } else if j == l && c.lee_todas {
                    &t.todas
                } else {
                    &t.e[j - 1]
                };
                hebb(bl, lote, q, ve, dw);
                let w = &mut self.w[j][p * uno..(p + 1) * uno];
                match f {
                    None => w.iter_mut().zip(&*dw).for_each(|(w, d)| *w += eta * d),
                    Some(f) => w.iter_mut().zip(&*dw).for_each(|(w, d)| *w = (*w + eta * d) * f),
                }
                // NumPy suma el lote fila por fila
                let (primera, demas) = q.split_at_mut(k.c);
                for d in demas.chunks_exact(k.c) {
                    mas(primera, d);
                }
                for (b, d) in self.b[j][p * k.c..(p + 1) * k.c].iter_mut().zip(&*primera) {
                    *b += eta * d;
                }
                let Some(f) = f else { continue };
                let aprende = |v: &mut [f32], d: &[f32]| v.iter_mut().zip(d).for_each(|(v, d)| *v = f * *v + eta * d);
                if j == l && c.lee_todas {
                    for h in 0..l {
                        for (v, d) in self.f[h].chunks_exact_mut(c.capas[h].n()).zip(dw.chunks_exact(k.fan)) {
                            aprende(v, &d[t.corte[h]..t.corte[h + 1]]);
                        }
                    }
                } else if j == l {
                    aprende(self.f[l - 1], dw);
                } else if j > 0 {
                    aprende(&mut self.y[j - 1][p * uno..(p + 1) * uno], dw);
                }
            }
        }
    }

    fn aprender(&mut self, c: &Conf, bl: &Blas, t: &mut Trabajo, i: usize, fx: &Funciones) {
        let (l, n_in, r) = (c.capas.len() - 1, c.capas[0].n_in, i * c.lote..(i + 1) * c.lote);
        let x = &self.xs[r.start * n_in..r.end * n_in];
        self.pasada(c, bl, t, x, fx);
        self.deltas(c, bl, t, &self.ys[r.clone()], &self.llega[r.clone()]);
        self.cambiar(c, bl, t, x);
        for ((ok, y), o) in self.ok[r.clone()].iter_mut().zip(&self.ys[r]).zip(t.e[l].chunks_exact(c.capas[l].c)) {
            // argmax de NumPy: el primero de los iguales, y un NaN gana
            let mut m = 0;
            for (i, v) in o.iter().enumerate() {
                if !o[m].is_nan() && (*v > o[m] || v.is_nan()) {
                    m = i;
                }
            }
            *ok = (m == *y as usize) as u8;
        }
    }
}

/// # Safety
/// Los punteros son los de `nucleo_capas.aprender`, con los tamaños de `c`.
unsafe fn miembro<'a>(c: &Conf, s: usize, p: &[*mut c_void]) -> Miembro<'a> {
    let l = c.capas.len() - 1;
    let mut p = p.iter().copied();
    // SEGURIDAD: lo garantiza quien llama, acá y en los demás.
    let mut f = |n: usize| unsafe { std::slice::from_raw_parts_mut(p.next().expect("faltan punteros") as *mut f32, n) };
    let (mut w, mut b) = (vec![], vec![]);
    for k in &c.capas {
        w.push(f(k.sinapsis()));
        b.push(f(k.n()));
    }
    let y = c.capas[1..l].iter().map(|k| f(k.sinapsis())).collect();
    let fs = c.capas[..l].iter().map(|k| f(c.capas[l].c * k.n())).collect();
    let xs = f(c.muestras * c.capas[0].n_in);
    // SEGURIDAD: igual.
    unsafe {
        let ys = std::slice::from_raw_parts(p.next().unwrap() as *const i64, c.muestras);
        let llega = std::slice::from_raw_parts(p.next().unwrap() as *const u8, c.muestras);
        let ok = std::slice::from_raw_parts_mut(p.next().unwrap() as *mut u8, c.muestras);
        let idx = c.capas.iter().map(|k| if k.local { std::slice::from_raw_parts(p.next().unwrap() as *const i64, k.pos * k.fan) } else { &[][..] }).collect();
        Miembro { s, w, b, y, f: fs, idx, xs, ys, llega, ok }
    }
}

/// Aprende las muestras dadas, de a `lote`, en cada miembro.
///
/// # Safety
/// `json` son `n` bytes de UTF-8; `punteros`, los de cada miembro uno después de otro, `por_miembro` cada uno, con los tamaños de la
/// configuración y sin compartir lo que se escribe; `blas`, las funciones del OpenBLAS del proceso.
#[no_mangle]
pub unsafe extern "C" fn tasas_locales(
    json: *const u8,
    n: usize,
    punteros: *const *mut c_void,
    por_miembro: usize,
    hilos: usize,
    lazos: Lazos,
    blas: *const Blas,
) -> *mut std::ffi::c_char {
    // SEGURIDAD: lo garantiza quien llama.
    let (datos, fx, bl) = unsafe { (std::slice::from_raw_parts(json, n), lazos.funciones(), *blas) };
    a_c(protegida(|| {
        let c: Conf = serde_json::from_slice(datos).map_err(|e| e.to_string())?;
        if c.capas.len() < 2 || c.lote == 0 || c.muestras % c.lote != 0 || c.capas.iter().any(|k| k.c < 2 || k.fan < 2) {
            return Err("una red sin ocultas, un lote incompleto o una posición de una sola neurona o entrada".into());
        }
        // SEGURIDAD: lo garantiza quien llama.
        let m: Vec<Miembro> =
            (0..c.eta.len()).map(|s| unsafe { miembro(&c, s, std::slice::from_raw_parts(punteros.add(s * por_miembro), por_miembro)) }).collect();
        en_paralelo(m, hilos, |mut m| {
            let mut t = Trabajo::nuevo(&c);
            for i in 0..c.muestras / c.lote {
                m.aprender(&c, &bl, &mut t, i, &fx);
            }
        });
        Ok(json!([]))
    }))
}
