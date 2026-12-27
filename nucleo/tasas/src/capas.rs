//! Los bancos de profundidad (`experiments/pila_capas.py`): la red de varias capas completas, muestra por muestra. Aprende sobre los mismos
//! arreglos de la `Pila` de Python, que se pasan por puntero; el examen, el crédito y las sondas los sigue haciendo la referencia.
//!
//! Miembros independientes, uno por hilo. El paso del circuito lateral, uno cada 64 muestras, se le pide a NumPy (`AlDia`): son productos
//! de matrices y un sistema lineal, y ahí el tiempo es todo del BLAS.

use std::os::raw::c_void;

use serde::Deserialize;
use serde_json::json;

use crate::azar::Azar;
use crate::blas::{dgemv, dgevm, sgemv, sgevm};
use crate::ffi::{a_c, en_paralelo, protegida, Lazos};
use crate::mate::Funciones;
use crate::suma::{suma32, suma64};

/// (miembro, capa, con regla de Sanger): actualiza el circuito si se pide, y U y M.
pub type AlDia = unsafe extern "C" fn(usize, usize, i32);

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Regla {
    H3c,
    Res,
    Bp,
    /// Local sin la meseta.
    Lineal,
}

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Control {
    Tamano,
    Direccion,
}

#[derive(Deserialize)]
struct Modos {
    eps: f64,
    a: f64,
    lote: usize,
    k: Vec<usize>,
    /// Por capa: muestras en espera, si hay estadística y si U y M valen.
    espera: Vec<usize>,
    con_estadistica: Vec<bool>,
    al_dia: Vec<bool>,
}

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Blanco {
    Propia,
    Estado,
    Barajado,
}

/// Cada capa anticipa el estado que viene de la de abajo.
#[derive(Deserialize)]
struct Siguiente {
    blanco: Blanco,
    eta_p: f64,
    peso: Vec<f32>,
    /// Si hay un estado de antes, y cuántos guardados tiene el control barajado.
    con_antes: bool,
    guardados: usize,
}

/// Los últimos estados que guarda el control barajado.
const GUARDA: usize = 200;

#[derive(Deserialize)]
struct Conf {
    n_in: usize,
    n: Vec<usize>,
    n_out: usize,
    muestras: usize,
    regla: Regla,
    amp: f64,
    gain: f64,
    lee_todas: bool,
    con_directo: bool,
    con_relevo: bool,
    con_abajo: bool,
    entrada_lineal: bool,
    espejo: bool,
    vueltas: usize,
    control: Option<Control>,
    modos: Option<Modos>,
    siguiente: Option<Siguiente>,
    /// Por miembro: eta, relevo, directo, abajo y kp.
    eta: Vec<f32>,
    relevo: Vec<f32>,
    directo: Vec<f32>,
    abajo: Vec<f32>,
    kp: Option<Vec<f32>>,
    #[serde(default)]
    costo: Option<Vec<f32>>,
}

impl Conf {
    /// El error de anticipar la capa de abajo entra en el apical.
    fn usa_abajo(&self) -> bool {
        self.con_abajo && self.regla != Regla::Bp && self.control.is_none()
    }
}

/// Los punteros de un miembro, en el orden en que los arma Python.
struct Punteros<'a>(std::slice::Iter<'a, *mut c_void>);

impl Punteros<'_> {
    /// # Safety
    /// El puntero que sigue es de `n` elementos de T, y nadie más los usa mientras dure la llamada.
    unsafe fn sigue<'b, T>(&mut self, n: usize) -> &'b mut [T] {
        let p = *self.0.next().expect("faltan punteros");
        // SEGURIDAD: lo garantiza quien llama.
        unsafe { std::slice::from_raw_parts_mut(p as *mut T, n) }
    }
}

/// El circuito lateral de una capa. U y M se leen por puntero en cada muestra: los escribe NumPy entre una y otra.
struct Lateral<'a> {
    k: usize,
    n: usize,
    u: *const f64,
    m: *const f64,
    lam: &'a mut [f64],
    pot: *mut f64,
    potencia: *mut f64,
    buf: *mut f32,
    espera: usize,
    con_estadistica: bool,
    al_dia: bool,
}

struct Miembro<'a> {
    s: usize,
    w: Vec<&'a mut [f32]>,
    b: Vec<&'a mut [f32]>,
    y: Vec<&'a mut [f32]>,
    f: Vec<&'a mut [f32]>,
    p: Vec<&'a mut [f32]>,
    c: Vec<&'a mut [f32]>,
    q: Vec<&'a mut [f32]>,
    r: Vec<&'a mut [f32]>,
    y0: Vec<&'a mut [f32]>,
    f0: Option<&'a mut [f32]>,
    lat: Vec<Lateral<'a>>,
    /// Por capa: la predicción propia de la de abajo, lo que anticipa esta, su sesgo y la vuelta de ese error.
    sig: Vec<[&'a mut [f32]; 4]>,
    /// La percepción y las ocultas de la muestra anterior, y los guardados, un estado después de otro.
    antes: &'a mut [f32],
    guardados: &'a mut [f32],
    con_antes: bool,
    n_guardados: usize,
    xs: &'a [f32],
    ys: &'a [i64],
    sigue: &'a [u8],
    llega: &'a [u8],
    /// Cuál de los guardados usa el control barajado en cada muestra.
    baraja: &'a [i64],
    ok: &'a mut [u8],
}

// SEGURIDAD: cada miembro tiene sus propios arreglos (lo garantiza quien llama a `tasas_capas`).
unsafe impl Send for Miembro<'_> {}

/// Entradas de cada capa: la oculta de abajo, y para la salida lo que lee.
fn entradas(c: &Conf) -> Vec<usize> {
    let mut v = vec![c.n_in];
    v.extend(&c.n[..c.n.len() - 1]);
    v.push(if c.lee_todas { c.n.iter().sum() } else { *c.n.last().unwrap() });
    v
}

/// # Safety
/// Los punteros son los de `nucleo_capas._punteros`, con los tamaños de `c`.
unsafe fn miembro<'a>(c: &Conf, s: usize, p: &[*mut c_void]) -> Miembro<'a> {
    let (l, ent) = (c.n.len(), entradas(c));
    let sale: Vec<usize> = c.n.iter().copied().chain([c.n_out]).collect();
    let mut p = Punteros(p.iter());
    // SEGURIDAD: lo garantiza quien llama.
    unsafe {
        let (mut w, mut b) = (vec![], vec![]);
        for j in 0..=l {
            w.push(p.sigue(sale[j] * ent[j]));
            b.push(p.sigue(sale[j]));
        }
        let y = (1..l).map(|j| p.sigue(c.n[j] * c.n[j - 1])).collect();
        let f = c.n.iter().map(|n| p.sigue(c.n_out * n)).collect();
        let (mut pa, mut ca, mut qa) = (vec![], vec![], vec![]);
        if c.con_abajo {
            for j in 0..l {
                pa.push(p.sigue(c.n[j] * ent[j]));
                ca.push(p.sigue(ent[j]));
                qa.push(p.sigue(c.n[j] * ent[j]));
            }
        }
        let r = if c.vueltas > 1 { c.n.iter().map(|n| p.sigue(n * n)).collect() } else { vec![] };
        let (mut y0, mut f0) = (vec![], None);
        if c.control.is_some() {
            y0 = (1..l).map(|j| p.sigue(c.n[j] * c.n[j - 1])).collect();
            f0 = Some(p.sigue(c.n_out * c.n[l - 1]));
        }
        let mut lat = vec![];
        if let Some(m) = &c.modos {
            for j in 0..=l {
                let (k, n) = (m.k[j], ent[j] + 1);
                lat.push(Lateral {
                    k,
                    n,
                    u: p.sigue::<f64>(k * n).as_ptr(),
                    m: p.sigue::<f64>(k * n).as_ptr(),
                    lam: p.sigue(k),
                    pot: p.sigue::<f64>(1).as_mut_ptr(),
                    potencia: p.sigue::<f64>(1).as_mut_ptr(),
                    buf: p.sigue::<f32>(m.lote * n).as_mut_ptr(),
                    espera: m.espera[j],
                    con_estadistica: m.con_estadistica[j],
                    al_dia: m.al_dia[j],
                });
            }
        }
        let (mut sig, mut antes, mut guardados): (Vec<[&mut [f32]; 4]>, &mut [f32], &mut [f32]) = (vec![], &mut [], &mut []);
        if let Some(q) = &c.siguiente {
            for j in 0..l {
                let (m, n) = (ent[j], c.n[j]);
                sig.push([p.sigue(m * m), p.sigue(m * n), p.sigue(m), p.sigue(m * n)]);
            }
            let t = c.n_in + c.n.iter().sum::<usize>();
            antes = p.sigue(t);
            if q.blanco == Blanco::Barajado {
                guardados = p.sigue(GUARDA * t);
            }
        }
        Miembro {
            s,
            sig,
            antes,
            guardados,
            con_antes: c.siguiente.as_ref().is_some_and(|q| q.con_antes),
            n_guardados: c.siguiente.as_ref().map_or(0, |q| q.guardados),
            w,
            b,
            y,
            f,
            p: pa,
            c: ca,
            q: qa,
            r,
            y0,
            f0,
            lat,
            xs: p.sigue(c.muestras * c.n_in),
            ys: p.sigue(c.muestras),
            sigue: p.sigue(c.muestras),
            llega: p.sigue(c.muestras),
            baraja: p.sigue(c.muestras),
            ok: p.sigue(c.muestras),
        }
    }
}

/// `clip(x, 0, 1)` de NumPy: un NaN pasa.
macro_rules! recortar {
    ($x:expr) => {{
        let x = $x;
        if x < 0.0 {
            0.0
        } else if x > 1.0 {
            1.0
        } else {
            x
        }
    }};
}

struct Trabajo {
    corte: Vec<usize>,
    /// Por vuelta: las ocultas una después de otra (y así la lectura de todas es un solo tramo) y la salida.
    e: Vec<Vec<f32>>,
    o: Vec<Vec<f32>>,
    d: Vec<Vec<f32>>,
    dl: Vec<Vec<f32>>,
    /// El error de anticipar la capa de abajo, una capa después de otra.
    ab: Vec<f32>,
    corte_ab: Vec<usize>,
    u: Vec<f32>,
    v: Vec<f32>,
    u8: Vec<f64>,
    /// El estado que llegó, lo que falta anticipar de él y un lugar de paso.
    viene: Vec<f32>,
    err: Vec<f32>,
    v2: Vec<f32>,
    xh: Vec<f32>,
    x8: Vec<f64>,
    y8: Vec<f64>,
    freno: Vec<f64>,
}

/// La salida de cada unidad: sig(gain z - 2), con el recorte de la referencia.
pub(crate) fn sigmoide(gain: f32, a: &mut [f32], fx: &Funciones) {
    for v in a.iter_mut() {
        let z = 2.0 - gain * *v;
        *v = if z < -60.0 {
            -60.0
        } else if z > 60.0 {
            60.0
        } else {
            z
        };
    }
    fx.exp_f(a);
    for v in a.iter_mut() {
        *v = 1.0 / (1.0 + *v);
    }
}

pub(crate) fn mas(a: &mut [f32], b: &[f32]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a += b;
    }
}

/// w += eta (d^T x).
fn hebb(w: &mut [f32], d: &[f32], x: &[f32], eta: f32) {
    for (fw, d) in w.chunks_exact_mut(x.len()).zip(d) {
        for (w, x) in fw.iter_mut().zip(x) {
            *w += eta * (d * x);
        }
    }
}

/// w = (w + eta d^T x) f: el peso de ida cuando la vuelta aprende.
fn hebb_decae(w: &mut [f32], d: &[f32], x: &[f32], eta: f32, f: f32) {
    for (fw, d) in w.chunks_exact_mut(x.len()).zip(d) {
        for (w, x) in fw.iter_mut().zip(x) {
            *w = (*w + eta * (d * x)) * f;
        }
    }
}

/// v = f v + eta d^T x: el de vuelta, con el mismo producto.
fn vuelta_aprende(v: &mut [f32], d: &[f32], x: &[f32], eta: f32, f: f32) {
    for (fv, d) in v.chunks_exact_mut(x.len()).zip(d) {
        for (v, x) in fv.iter_mut().zip(x) {
            *v = f * *v + eta * (d * x);
        }
    }
}

impl Trabajo {
    fn nuevo(c: &Conf) -> Self {
        let ent = entradas(c);
        let (mut corte, mut corte_ab) = (vec![0], vec![0]);
        for (n, m) in c.n.iter().zip(&ent) {
            corte.push(corte.last().unwrap() + n);
            corte_ab.push(corte_ab.last().unwrap() + m);
        }
        let (t, mx) = (*corte.last().unwrap(), ent.iter().chain(&c.n).max().unwrap() + 1);
        let v = |n: usize| (0..c.vueltas).map(|_| vec![0f32; n]).collect::<Vec<_>>();
        Self {
            e: v(t),
            o: v(c.n_out),
            d: v(t),
            dl: v(c.n_out),
            ab: vec![0.0; *corte_ab.last().unwrap()],
            corte,
            corte_ab,
            u: vec![0.0; mx],
            v: vec![0.0; mx],
            u8: vec![0.0; mx],
            viene: vec![0.0; if c.siguiente.is_some() { c.n_in + t } else { 0 }],
            err: vec![0.0; mx],
            v2: vec![0.0; mx],
            xh: vec![0.0; mx],
            x8: vec![0.0; mx],
            y8: vec![0.0; mx],
            freno: vec![0.0; mx],
        }
    }
}

/// Lo que ve la capa j: la percepción, la oculta de abajo o lo que lee la salida.
fn entrada<'a>(c: &Conf, corte: &[usize], x: &'a [f32], e: &'a [f32], j: usize) -> &'a [f32] {
    if j == 0 {
        x
    } else if j == c.n.len() && c.lee_todas {
        e
    } else {
        &e[corte[j - 1]..corte[j]]
    }
}

/// u += v, o u = v si es lo primero que llega.
fn poner(hay: &mut bool, u: &mut [f32], v: &[f32]) {
    if *hay {
        mas(u, v);
    } else {
        u.copy_from_slice(v);
        *hay = true;
    }
}

impl Miembro<'_> {
    fn pasada(&self, c: &Conf, t: &mut Trabajo, k: usize, x: &[f32], fx: &Funciones) {
        let l = c.n.len();
        let g = c.gain as f32;
        let (antes, resto) = t.e.split_at_mut(k);
        let e = &mut resto[0];
        for j in 0..l {
            let (abajo, esta) = e.split_at_mut(t.corte[j]);
            let a = &mut esta[..c.n[j]];
            sgemv(self.w[j], if j == 0 { x } else { &abajo[t.corte[j - 1]..] }, a);
            mas(a, self.b[j]);
            if k > 0 {
                let r = &mut t.v[..c.n[j]];
                sgemv(self.r[j], &antes[k - 1][t.corte[j]..t.corte[j + 1]], r);
                mas(a, r);
            }
            sigmoide(g, a, fx);
        }
        sgemv(self.w[l], entrada(c, &t.corte, x, e, l), &mut t.o[k]);
        mas(&mut t.o[k], self.b[l]);
        sigmoide(g, &mut t.o[k], fx);
    }

    /// El error de anticipar la capa de abajo, para la capa j.
    fn error_abajo(&self, c: &Conf, t: &mut Trabajo, k: usize, j: usize, x: &[f32], fx: &Funciones) {
        let g = entrada(c, &t.corte, x, &t.e[k], j);
        let a = &mut t.ab[t.corte_ab[j]..t.corte_ab[j + 1]];
        sgevm(&t.e[k][t.corte[j]..t.corte[j + 1]], self.p[j], a.len(), a);
        mas(a, self.c[j]);
        if !(j == 0 && c.entrada_lineal) {
            sigmoide(c.gain as f32, a, fx);
        }
        for (a, g) in a.iter_mut().zip(g) {
            *a = g - *a;
        }
    }

    /// Lo que le llega al apical de la capa j, en `t.u`.
    fn apical(&self, c: &Conf, t: &mut Trabajo, k: usize, j: usize) {
        let (l, n) = (c.n.len(), c.n[j]);
        let (u, v) = (&mut t.u[..n], &mut t.v[..n]);
        let dl = &t.dl[k][..];
        let arriba = if j < l - 1 { &t.d[k][t.corte[j + 1]..t.corte[j + 2]] } else { dl };
        let mut hay = false;
        if c.regla == Regla::Bp {
            if c.lee_todas {
                sgevm(dl, &self.w[l][t.corte[j]..], self.w[l].len() / c.n_out, v);
                poner(&mut hay, u, v);
            } else if j == l - 1 {
                sgevm(dl, self.w[l], n, v);
                poner(&mut hay, u, v);
            }
            if j < l - 1 {
                sgevm(arriba, self.w[j + 1], n, v);
                poner(&mut hay, u, v);
            }
            if k + 1 < c.vueltas {
                sgevm(&t.d[k + 1][t.corte[j]..t.corte[j + 1]], self.r[j], n, v);
                poner(&mut hay, u, v);
            }
        } else if let Some(q) = c.control {
            // u pone la dirección y v la norma
            let (a, b) = if q == Control::Tamano { (&mut *v, &mut *u) } else { (&mut *u, &mut *v) };
            if j == l - 1 {
                sgevm(arriba, self.f[j], n, a);
                sgevm(arriba, self.f0.as_ref().unwrap(), n, b);
            } else {
                sgevm(arriba, self.y[j], n, a);
                sgevm(arriba, self.y0[j], n, b);
            }
            let norma = |a: &[f32]| suma32(n, &|i| a[i] * a[i]).sqrt();
            let q = norma(v) / (norma(u) + 1e-12);
            u.iter_mut().for_each(|u| *u *= q);
            hay = true;
        } else {
            if j == l - 1 && !c.lee_todas {
                sgevm(dl, self.f[j], n, v);
                poner(&mut hay, u, v);
            } else if c.con_directo {
                sgevm(dl, self.f[j], n, v);
                v.iter_mut().for_each(|v| *v *= c.directo[self.s]);
                poner(&mut hay, u, v);
            }
            if j < l - 1 && c.con_relevo {
                sgevm(arriba, self.y[j], n, v);
                v.iter_mut().for_each(|v| *v *= c.relevo[self.s]);
                poner(&mut hay, u, v);
            }
        }
        if !hay {
            u.fill(0.0);
        }
        // cada spike cuesta: una inhibición tónica en el apical, que con la capa de abajo se resta después de sumarla
        if let (Some(costo), false, false) = (&c.costo, c.regla == Regla::Bp, c.usa_abajo()) {
            u.iter_mut().for_each(|u| *u -= costo[self.s]);
        }
    }

    fn deltas(&self, c: &Conf, t: &mut Trabajo, k: usize, x: &[f32], clase: usize, llega: bool, fx: &Funciones) {
        for (i, (d, o)) in t.dl[k].iter_mut().zip(&t.o[k]).enumerate() {
            let v = (i == clase) as u8 as f32 - o;
            *d = if !llega || v.is_nan() { 0.0 } else { v.clamp(f32::MIN, f32::MAX) };
        }
        if c.regla == Regla::Res {
            return;
        }
        let (gain, ag, amp) = (c.gain as f32, (c.amp * c.gain) as f32, c.amp as f32);
        for j in (0..c.n.len()).rev() {
            let n = c.n[j];
            self.apical(c, t, k, j);
            if c.usa_abajo() {
                // la división por np.sqrt(entradas) pasa a f64 lo que sigue de esta cuenta
                self.error_abajo(c, t, k, j, x, fx);
                let err = &t.ab[t.corte_ab[j]..t.corte_ab[j + 1]];
                sgemv(if c.espejo { self.p[j] } else { self.q[j] }, err, &mut t.v[..n]);
                let raiz = (err.len() as f64).sqrt();
                for ((q, u), v) in t.u8[..n].iter_mut().zip(&t.u).zip(&t.v) {
                    *q = *u as f64 + c.abajo[self.s] as f64 * (*v as f64 / raiz);
                }
                if let Some(costo) = &c.costo {
                    t.u8[..n].iter_mut().for_each(|q| *q -= costo[self.s] as f64);
                }
                let e = &t.e[k][t.corte[j]..t.corte[j + 1]];
                for ((d, u), e) in t.d[k][t.corte[j]..t.corte[j + 1]].iter_mut().zip(&t.u8).zip(e) {
                    *d = if c.regla == Regla::H3c {
                        let p: f64 = recortar!(0.5 + (ag * (1.0 - e)) as f64 * u);
                        ((p - 0.5) * *e as f64 / c.amp) as f32
                    } else {
                        ((gain * e * (1.0 - e)) as f64 * u) as f32
                    };
                }
                continue;
            }
            let e = &t.e[k][t.corte[j]..t.corte[j + 1]];
            for ((d, u), e) in t.d[k][t.corte[j]..t.corte[j + 1]].iter_mut().zip(&t.u).zip(e) {
                *d = if c.regla == Regla::H3c {
                    let p: f32 = recortar!(0.5 + ag * (1.0 - e) * u);
                    (p - 0.5) * e / amp
                } else {
                    gain * e * (1.0 - e) * u
                };
            }
        }
    }

    /// La traza de la entrada de la capa j con los modos fuertes frenados, en `xh` con el 1 al final; y el circuito observa.
    fn traza(&mut self, c: &Conf, t: &mut Trabajo, k: usize, j: usize, x: &[f32], pedir: AlDia) {
        // el lugar de trabajo sale un momento para leer la actividad y escribir la traza a la vez
        let (e, corte) = (std::mem::take(&mut t.e[k]), std::mem::take(&mut t.corte));
        self.frenar(c, t, j, entrada(c, &corte, x, &e, j), true, pedir);
        (t.e[k], t.corte) = (e, corte);
    }

    fn frenar(&mut self, c: &Conf, t: &mut Trabajo, j: usize, g: &[f32], observar: bool, pedir: AlDia) {
        let m = c.modos.as_ref().unwrap();
        let q = &mut self.lat[j];
        let n = q.n;
        if !q.al_dia {
            // SEGURIDAD: escribe U y M de este miembro y esta capa, que acá nadie está leyendo.
            unsafe { pedir(self.s, j, 0) };
            q.al_dia = true;
        }
        let (xh, x8, y) = (&mut t.xh[..n], &mut t.x8[..n], &mut t.y8[..q.k]);
        xh[..n - 1].copy_from_slice(g);
        xh[n - 1] = 1.0;
        // SEGURIDAD: los tamaños son los de `miembro`; nadie más escribe en ellos hasta el próximo `pedir`.
        let (u, mm, fila) = unsafe {
            (std::slice::from_raw_parts(q.u, q.k * n), std::slice::from_raw_parts(q.m, q.k * n), std::slice::from_raw_parts_mut(q.buf.add(q.espera * n), n))
        };
        // SEGURIDAD: un f64 cada uno.
        let (pot, potencia) = unsafe { (&mut *q.pot, &mut *q.potencia) };
        if observar {
            fila.copy_from_slice(xh);
        }
        for (a, b) in x8.iter_mut().zip(&*xh) {
            *a = *b as f64;
        }
        dgemv(mm, x8, y);
        let p = suma64(n, &|i| x8[i] * x8[i]);
        if q.con_estadistica {
            let mm = *pot / n as f64;
            let (num, em) = ((1.0 + m.eps) * mm, m.eps * mm);
            let z = &mut t.u8[..q.k];
            for ((z, y), lam) in z.iter_mut().zip(&*y).zip(&*q.lam) {
                *z = y * (1.0 - (num / (lam + em)).min(1.0));
            }
            let freno = &mut t.freno[..n];
            dgevm(z, u, freno);
            for ((p, x), f) in xh.iter_mut().zip(&*x8).zip(&*freno) {
                *p = (x - f) as f32;
            }
            if !observar {
                return;
            }
            let w = 1.0 - (1.0 - m.a);
            for (l, y) in q.lam.iter_mut().zip(&*y) {
                *l += w * (y * y - *l);
            }
            *pot += w * (p - *pot);
            *potencia += (1.0 - (1.0 - 1e-3)) * (p - *potencia);
        } else {
            if !observar {
                return;
            }
            for (l, y) in q.lam.iter_mut().zip(&*y) {
                *l = y * y;
            }
            (*pot, *potencia) = (p, p);
            q.con_estadistica = true;
        }
        q.espera += 1;
        if q.espera >= m.lote {
            q.espera = 0;
            // SEGURIDAD: la de arriba; lee además `buf` y `potencia`.
            unsafe { pedir(self.s, j, 1) };
        }
    }

    /// Llegó un estado: cada capa corrige, en el estado de antes, lo que anticipaba de la de abajo (`Pila._anticipar_lo_que_viene`).
    fn anticipar(&mut self, c: &Conf, q: &Siguiente, t: &mut Trabajo, i: usize, pedir: AlDia) {
        let total = self.antes.len();
        let mut viene = std::mem::take(&mut t.viene);
        if q.blanco == Blanco::Barajado {
            // la lista se corre de a uno: los últimos 200, el más viejo primero
            if self.n_guardados == GUARDA {
                self.guardados.copy_within(total.., 0);
                self.n_guardados -= 1;
            }
            self.guardados[self.n_guardados * total..][..total].copy_from_slice(&viene);
            self.n_guardados += 1;
            viene.copy_from_slice(&self.guardados[self.baraja[i] as usize * total..][..total]);
        }
        if self.sigue[i] != 0 {
            let antes = std::mem::take(&mut self.antes);
            let mut de = 0;
            for j in 0..c.n.len() {
                let (ent, n) = (self.w[j].len() / c.n[j], c.n[j]);
                self.anticipar_capa(c, q, t, j, &antes[de..de + ent], &antes[de + ent..de + ent + n], &viene[de..de + ent], pedir);
                de += ent;
            }
            self.antes = antes;
        }
        t.viene = viene;
    }

    #[allow(clippy::too_many_arguments)]
    fn anticipar_capa(&mut self, c: &Conf, q: &Siguiente, t: &mut Trabajo, j: usize, x: &[f32], z: &[f32], viene: &[f32], pedir: AlDia) {
        let (m, n) = (x.len(), z.len());
        let paso = |v: &[f32]| q.eta_p as f32 / (1.0 + suma32(v.len(), &|i| v[i] * v[i]));
        let (nx, nz) = (paso(x), paso(z));
        let [a, ps, cs, qs] = &mut self.sig[j];
        let (err, v) = (&mut t.err[..m], &mut t.v2[..m]);
        err.copy_from_slice(viene);
        if q.blanco != Blanco::Estado {
            // lo que la de abajo no anticipa sola
            sgemv(a, x, v);
            err.iter_mut().zip(&*v).for_each(|(e, v)| *e -= v);
            hebb(a, err, x, nx);
        }
        sgemv(ps, z, v);
        for ((e, v), c) in err.iter_mut().zip(&*v).zip(&**cs) {
            *e = *e - v - c;
        }
        let d = &mut t.u[..n];
        sgevm(err, qs, n, d);
        let (ag, amp) = ((c.amp * c.gain) as f32, c.amp as f32);
        for (d, z) in d.iter_mut().zip(z) {
            let p: f32 = recortar!(0.5 + ag * (1.0 - z) * (q.peso[self.s] * *d));
            *d = (p - 0.5) * z / amp * c.eta[self.s];
        }
        hebb(ps, err, z, nz);
        hebb(qs, err, z, nz);
        cs.iter_mut().zip(&*err).for_each(|(c, e)| *c += nz * e);
        let d = std::mem::take(&mut t.u);
        let uno = if c.modos.is_some() {
            self.frenar(c, t, j, x, false, pedir);
            Some(t.xh[m])
        } else {
            None
        };
        hebb(self.w[j], &d[..n], if uno.is_some() { &t.xh[..m] } else { x }, 1.0);
        for (b, d) in self.b[j].iter_mut().zip(&d[..n]) {
            *b += uno.map_or(*d, |u| d * u);
        }
        t.u = d;
    }

    fn aprender(&mut self, c: &Conf, t: &mut Trabajo, i: usize, fx: &Funciones, pedir: AlDia) {
        let l = c.n.len();
        let x = &self.xs[i * c.n_in..(i + 1) * c.n_in];
        let clase = self.ys[i] as usize;
        if let Some(q) = &c.siguiente {
            if self.con_antes && self.baraja[i] >= 0 {
                self.pasada(c, t, 0, x, fx);
                t.viene[..c.n_in].copy_from_slice(x);
                t.viene[c.n_in..].copy_from_slice(&t.e[0]);
                self.anticipar(c, q, t, i, pedir);
            }
        }
        for k in 0..c.vueltas {
            self.pasada(c, t, k, x, fx);
        }
        for k in (0..c.vueltas).rev() {
            self.deltas(c, t, k, x, clase, self.llega[i] != 0, fx);
        }
        if c.siguiente.is_some() {
            self.antes[..c.n_in].copy_from_slice(x);
            self.antes[c.n_in..].copy_from_slice(&t.e[0]);
            self.con_antes = true;
        }
        let eta = c.eta[self.s] / c.vueltas as f32;
        let f = c.kp.as_ref().map(|k| 1.0 - k[self.s]);
        for k in (0..c.vueltas).rev() {
            if c.con_abajo {
                for j in 0..l {
                    self.error_abajo(c, t, k, j, x, fx);
                }
            }
            for j in 0..=l {
                if j < l && c.regla == Regla::Res {
                    continue;
                }
                if c.modos.is_some() {
                    self.traza(c, t, k, j, x, pedir);
                }
                let g = entrada(c, &t.corte, x, &t.e[k], j);
                let (xh, uno) = if c.modos.is_some() { (&t.xh[..g.len()], Some(t.xh[g.len()])) } else { (g, None) };
                let d = if j < l { &t.d[k][t.corte[j]..t.corte[j + 1]] } else { &t.dl[k][..] };
                match f {
                    None => hebb(self.w[j], d, xh, eta),
                    Some(f) => hebb_decae(self.w[j], d, xh, eta, f),
                }
                for (b, d) in self.b[j].iter_mut().zip(d) {
                    *b += eta * uno.map_or(*d, |u| d * u);
                }
                if j < l && k > 0 {
                    hebb(self.r[j], d, &t.e[k - 1][t.corte[j]..t.corte[j + 1]], eta);
                }
                if let Some(f) = f {
                    if j == l && c.lee_todas {
                        for q in 0..l {
                            vuelta_aprende(self.f[q], d, &xh[t.corte[q]..t.corte[q + 1]], eta, f);
                        }
                    } else if j == l {
                        vuelta_aprende(self.f[l - 1], d, xh, eta, f);
                    } else if j > 0 {
                        vuelta_aprende(self.y[j - 1], d, xh, eta, f);
                    }
                }
            }
            if c.con_abajo {
                for j in 0..l {
                    let err = &t.ab[t.corte_ab[j]..t.corte_ab[j + 1]];
                    let e = &t.e[k][t.corte[j]..t.corte[j + 1]];
                    match f {
                        None => hebb(self.p[j], e, err, eta),
                        Some(f) => {
                            hebb_decae(self.p[j], e, err, eta, f);
                            vuelta_aprende(self.q[j], e, err, eta, f);
                        }
                    }
                    for (c, e) in self.c[j].iter_mut().zip(err) {
                        *c += eta * e;
                    }
                }
            }
        }
        // argmax de NumPy: el primero de los iguales, y un NaN gana
        let o = &t.o[c.vueltas - 1];
        let mut m = 0;
        for (i, v) in o.iter().enumerate() {
            if !o[m].is_nan() && (*v > o[m] || v.is_nan()) {
                m = i;
            }
        }
        self.ok[i] = (m == clase) as u8;
    }
}

/// Aprende las muestras dadas, en orden, en cada miembro. Devuelve, por capa, el estado del circuito lateral.
///
/// # Safety
/// `json` son `n` bytes de UTF-8; `punteros`, los de cada miembro uno después de otro, `por_miembro` cada uno, con los tamaños de la
/// configuración y sin compartir memoria entre miembros; `pedir` escribe solo en U, M y H del miembro y la capa que recibe.
#[no_mangle]
pub unsafe extern "C" fn tasas_capas(
    json: *const u8,
    n: usize,
    punteros: *const *mut c_void,
    por_miembro: usize,
    hilos: usize,
    lazos: Lazos,
    pedir: AlDia,
) -> *mut std::ffi::c_char {
    // SEGURIDAD: lo garantiza quien llama.
    let (datos, fx) = unsafe { (std::slice::from_raw_parts(json, n), lazos.funciones()) };
    a_c(protegida(|| {
        let c: Conf = serde_json::from_slice(datos).map_err(|e| e.to_string())?;
        // SEGURIDAD: lo garantiza quien llama.
        let miembros: Vec<Miembro> =
            (0..c.eta.len()).map(|s| unsafe { miembro(&c, s, std::slice::from_raw_parts(punteros.add(s * por_miembro), por_miembro)) }).collect();
        let r = en_paralelo(miembros, hilos, |mut m| {
            protegida(|| {
                let mut t = Trabajo::nuevo(&c);
                for i in 0..c.muestras {
                    m.aprender(&c, &mut t, i, &fx, pedir);
                }
                Ok(json!([m.lat.iter().map(|q| (q.espera, q.con_estadistica, q.al_dia)).collect::<Vec<_>>(), m.con_antes, m.n_guardados]))
            })
        });
        r.iter().find(|v| v.get("error").is_some()).map_or_else(|| Ok(r[0].clone()), |e| Err(e["error"].to_string()))
    }))
}

/// Las hojas percibidas de `bancos_capas.FlujoPercibido`, muestra por muestra: para cada clase, y en el orden de las hojas, un ejemplo al azar.
/// `estado` es el de su PCG64, y queda como lo dejaría NumPy.
///
/// # Safety
/// `h` y `j` son n x hojas; `cuantos`, los ejemplos de cada una de las 4 clases; `estado`, 6 palabras.
#[no_mangle]
pub unsafe extern "C" fn tasas_hojas(estado: *mut u64, h: *const i64, n: usize, hojas: usize, cuantos: *const u64, j: *mut i64) {
    // SEGURIDAD: lo garantiza quien llama.
    let (e, h, cuantos, j) = unsafe {
        (
            &mut *(estado as *mut [u64; 6]),
            std::slice::from_raw_parts(h, n * hojas),
            &*(cuantos as *const [u64; 4]),
            std::slice::from_raw_parts_mut(j, n * hojas),
        )
    };
    let mut a = Azar::de_estado(e);
    for (h, j) in h.chunks_exact(hojas).zip(j.chunks_exact_mut(hojas)) {
        for (c, m) in cuantos.iter().enumerate() {
            for (h, j) in h.iter().zip(j.iter_mut()) {
                if *h == c as i64 {
                    *j = a.entero(*m as usize) as i64;
                }
            }
        }
    }
    *e = a.a_estado();
}

/// `bancos_capas.FlujoRelato._paso`, n veces, para un miembro con 8 hojas: los símbolos que se ven y la consecuencia. `propias` y `otras` son
/// las tablas de los tres niveles de cada árbol, 4 + 2 + 1 de 4 x 4; si `ajeno`, la consecuencia sale del otro árbol entero.
///
/// # Safety
/// `estado`, 6 palabras; `v`, 8 símbolos de 0 a 3; las tablas, 112 enteros; `visto`, n x 8; `y`, n.
#[no_mangle]
pub unsafe extern "C" fn tasas_relato(
    estado: *mut u64,
    v: *mut i64,
    propias: *const i64,
    otras: *const i64,
    ajeno: i32,
    ruido: f64,
    n: usize,
    visto: *mut i64,
    y: *mut i64,
) {
    // SEGURIDAD: lo garantiza quien llama.
    let (e, v, propias, otras, visto, y) = unsafe {
        (
            &mut *(estado as *mut [u64; 6]),
            &mut *(v as *mut [i64; 8]),
            &*(propias as *const [i64; 112]),
            &*(otras as *const [i64; 112]),
            std::slice::from_raw_parts_mut(visto, n * 8),
            std::slice::from_raw_parts_mut(y, n),
        )
    };
    let mira = |t: &[i64; 112], q: usize, a: i64, b: i64| t[16 * q + (4 * a + b) as usize];
    let sube = |t: &[i64; 112], v: &[i64; 8]| {
        let a: [i64; 4] = std::array::from_fn(|i| mira(t, i, v[2 * i], v[2 * i + 1]));
        [mira(t, 4, a[0], a[1]), mira(t, 5, a[2], a[3])]
    };
    let mut z = Azar::de_estado(e);
    for (f, y) in visto.chunks_exact_mut(8).zip(y) {
        f.copy_from_slice(v);
        let a = sube(propias, v);
        *y = if ajeno != 0 {
            let b = sube(otras, v);
            mira(otras, 6, b[0], b[1])
        } else {
            mira(otras, 6, a[0], a[1])
        };
        let sigue = if z.uniforme01() < ruido { z.entero(4) as i64 } else { mira(propias, 6, a[0], a[1]) };
        v.copy_within(1.., 0);
        v[7] = sigue;
    }
    *e = z.a_estado();
}
