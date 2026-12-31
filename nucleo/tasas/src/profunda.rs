//! Que las capas de más paguen (`dendritas/profunda.py`): la vuelta que aprende, el nacimiento en columna y anticipar lo que viene.

use crate::azar::Azar;
use crate::blas::{sdot, sgemv};
use crate::red::{Forma, Red};
use crate::suma::suma_f;

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConfProfundidad {
    pub columna: f64,
    pub azar: f64,
    pub olvido: f64,
    pub siguiente: f64,
    /// Al nacer la vuelta es la ida al revés, con el signo cambiado; y cuántas veces más grande nace.
    pub opuesta: bool,
    pub escala: f64,
    /// Cada sinapsis de la vuelta cambia 1 + desigual u veces lo que la ida, con u fija entre -1 y 1; y la parte de los eventos que se pierde.
    pub desigual: f64,
    pub pierde: f64,
}

impl Default for ConfProfundidad {
    fn default() -> Self {
        Self { columna: 1.0, azar: 0.3, olvido: 0.0, siguiente: 0.0, opuesta: false, escala: 1.0, desigual: 0.0, pierde: 0.0 }
    }
}

/// Entre ocultas del mismo ancho, la ida y la vuelta nacen en columna: el azar achicado más una sinapsis fuerte con su par.
pub fn nacer(r: &mut Red, c: &ConfProfundidad) {
    let f = &r.forma;
    for l in 2..=f.capas() {
        let (n, m) = (f.tam[l - 1], f.tam[l]);
        let (w, y) = (&r.w[f.rw(l)], &mut r.y[f.ry(l - 1)]);
        if c.opuesta {
            (0..n * m).for_each(|k| y[k] = -w[k % m * n + k / m]);
        }
        if c.escala != 1.0 {
            y.iter_mut().for_each(|v| *v *= c.escala as f32);
        }
    }
    if c.columna == 0.0 {
        return;
    }
    for l in 2..f.capas() {
        let n = f.tam[l];
        if n != f.tam[l - 1] {
            continue;
        }
        for m in [&mut r.w[f.rw(l)], &mut r.y[f.ry(l - 1)]] {
            m.iter_mut().for_each(|v| *v *= c.azar as f32);
            for i in 0..n {
                m[i * n + i] += c.columna as f32;
            }
        }
    }
}

/// La vuelta que no cambia igual que la ida: cada sinapsis con su ganancia, o eventos que no le llegan.
#[derive(Clone)]
pub struct Desigual {
    g: Vec<f32>,
    pierde: f64,
    azar: Azar,
}

impl Desigual {
    pub fn nueva(f: &Forma, c: &ConfProfundidad, semilla: u64) -> Option<Self> {
        if c.desigual == 0.0 && c.pierde == 0.0 {
            return None;
        }
        let mut r = Azar::nuevo(&[semilla, 8231]);
        let n = f.ry(f.capas() - 1).end;
        Some(Self { g: (0..n).map(|_| (1.0 + c.desigual * (2.0 * r.uniforme01() - 1.0)) as f32).collect(), pierde: c.pierde, azar: Azar::nuevo(&[semilla, 8232]) })
    }
}

/// La vuelta de la capa l a la de abajo, después de que la ida cambió en dw. Devuelve las sinapsis de la vuelta que cambian.
pub fn volver(r: &mut Red, l: usize, dw: &[f32], olvido: f64, desigual: Option<&mut Desigual>) -> u64 {
    let f = &r.forma;
    let g = (1.0 - olvido) as f32;
    if olvido != 0.0 {
        r.w[f.rw(l)].iter_mut().for_each(|v| *v *= g);
    }
    if l < 2 {
        return 0;
    }
    let y = &mut r.y[f.ry(l - 1)];
    if olvido != 0.0 {
        y.iter_mut().for_each(|v| *v *= g);
    }
    let (n, m) = (f.tam[l - 1], f.tam[l]);
    let mut k = 0;
    if let Some(q) = desigual {
        if q.pierde > 0.0 && q.azar.uniforme01() < q.pierde {
            return 0;
        }
        let g = &q.g[f.ry(l - 1)];
        for (i, fila) in dw.chunks_exact(n).enumerate() {
            for (j, v) in fila.iter().enumerate() {
                y[j * m + i] += v * g[j * m + i];
                k += (*v != 0.0) as u64;
            }
        }
        return k;
    }
    for (i, fila) in dw.chunks_exact(n).enumerate() {
        for (j, v) in fila.iter().enumerate() {
            y[j * m + i] += v;
            k += (*v != 0.0) as u64;
        }
    }
    k
}

/// Las sinapsis de anticipar lo que viene en una capa: A (la de abajo, sola), P (desde la capa), c y Q (el error, de vuelta).
#[derive(Clone)]
pub(crate) struct Capa {
    pub(crate) a: Vec<f32>,
    pub(crate) p: Vec<f32>,
    pub(crate) c: Vec<f32>,
    pub(crate) q: Vec<f32>,
}

#[derive(Clone)]
pub struct Siguiente {
    pub(crate) peso: f32,
    pub(crate) eta: f64,
    pub(crate) capas: Vec<Capa>,
    pub(crate) sola: Vec<f32>,
    pub(crate) err: Vec<f32>,
}

impl Siguiente {
    pub fn nueva(f: &Forma, peso: f64, semilla: u64) -> Self {
        let mut r = Azar::nuevo(&[semilla, 8221]);
        let capas = (1..f.capas())
            .map(|l| {
                let (n, m) = (f.tam[l - 1], f.tam[l]);
                let mut a = vec![0.0; n * n];
                (0..n).for_each(|i| a[i * n + i] = 1.0);
                let raiz = (m as f64).sqrt();
                Capa { a, p: vec![0.0; n * m], c: vec![0.0; n], q: (0..m * n).map(|_| (r.normal() / raiz) as f32).collect() }
            })
            .collect();
        let ancho = *f.tam.iter().max().unwrap();
        Self { peso: peso as f32, eta: 0.1, capas, sola: vec![0.0; ancho], err: vec![0.0; ancho] }
    }

    /// Llegó la percepción `ahora` después de `antes`: aprende a anticiparla y escribe en d lo que pide cada oculta para la de antes.
    /// Devuelve (actividad del error, sinapsis cambiadas).
    pub fn llega(&mut self, f: &Forma, amp: f64, antes: &[f32], ahora: &[f32], res: f32, d: &mut [f32]) -> (f64, u64) {
        let (mut act, mut syn) = (0.0, 0u64);
        let g = (amp * 4.0) as f32;
        for (l, k) in (1..f.capas()).zip(self.capas.iter_mut()) {
            let (x, z, y) = (&antes[f.re(l - 1)], &antes[f.re(l)], &ahora[f.re(l - 1)]);
            let (n, m) = (x.len(), z.len());
            let (sola, err) = (&mut self.sola[..n], &mut self.err[..n]);
            sgemv(&k.a, x, sola);
            sgemv(&k.p, z, err);
            for (((s, e), y), c) in sola.iter_mut().zip(err.iter_mut()).zip(y).zip(&k.c) {
                *s = y - *s;
                *e = *s - *e - c;
            }
            let dl = &mut d[f.re(l)];
            sgemv(&k.q, err, dl);
            for (v, z) in dl.iter_mut().zip(z) {
                let p = (0.5 + g * (1.0 - z) * (self.peso * *v)).clamp(0.0, 1.0);
                *v = (p - 0.5) * z / amp as f32;
            }
            let ex = (self.eta / (1.0 + sdot(x, x) as f64)) as f32;
            let ez = (self.eta / (1.0 + sdot(z, z) as f64)) as f32;
            for i in 0..n {
                let (gs, ge) = (ex * sola[i], ez * err[i]);
                for (w, v) in k.a[i * n..(i + 1) * n].iter_mut().zip(x) {
                    let u = gs * v;
                    let si = u.abs() >= res;
                    *w += if si { u } else { 0.0 };
                    syn += si as u64;
                }
                for j in 0..m {
                    let u = ge * z[j];
                    if u.abs() >= res {
                        k.p[i * m + j] += u;
                        k.q[j * n + i] += u;
                        syn += 2;
                    }
                }
                k.c[i] += ge;
            }
            err.iter_mut().for_each(|e| *e = e.abs());
            act += suma_f(err) as f64;
        }
        (act, syn)
    }
}
