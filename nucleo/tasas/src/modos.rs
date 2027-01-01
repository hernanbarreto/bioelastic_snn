//! Velocidad propia por modo (`dendritas/modos.py` sobre `proyeccion.CircuitoLateral`, sin consolidar): el circuito lateral de una capa.

use crate::azar::Azar;
use crate::blas::{dgemv, dgevm, dsyrk_inferior, resolver_unitaria, sgemm, sgemv, ssyrk_inferior, trasponer};
use crate::suma::{suma, suma32, suma64, suma_cuad_f, suma_f};

pub const SPK_POR_UNIDAD: f64 = 25.0;
const NORMA_MAX: f64 = 1.5;
const LOTE: usize = 64;
const ALFA: f64 = 0.5;

#[derive(Clone)]
pub struct Circuito {
    /// Entradas (con el 1 del sesgo) y neuronas laterales.
    pub n: usize,
    pub k: usize,
    pub h: Vec<f32>,
    /// Filas de H normalizadas, y la matriz de la desinflación; valen mientras H no cambie.
    pub(crate) u: Vec<f64>,
    pub(crate) a: Vec<f64>,
    pub(crate) base_al_dia: bool,
    /// Media móvil de y_i^2 y de |x|^2; None antes de la primera muestra.
    pub lam: Vec<f64>,
    pub pot: Option<f64>,
    pub(crate) potencia: Option<f64>,
    pub(crate) buf: Vec<f32>,
    pub(crate) nbuf: usize,
    pub spk: f64,
    pub spk_sin_observar: f64,
    pub syn: u64,
    pub acotados: u64,
    // lugar de trabajo
    pub(crate) y: Vec<f64>,
    pub(crate) z: Vec<f64>,
    pub(crate) hd: Vec<f64>,
    pub(crate) yf: Vec<f32>,
    pub(crate) xd: Vec<f64>,
    pub(crate) freno: Vec<f64>,
    pub(crate) ht: Vec<f32>,
    pub(crate) yb: Vec<f32>,
    pub(crate) ybt: Vec<f32>,
    pub(crate) c: Vec<f32>,
    pub(crate) dh1: Vec<f32>,
    pub(crate) dh2: Vec<f32>,
}

impl Circuito {
    pub fn nuevo(n: usize, tope: usize, r: &mut Azar) -> Self {
        let k = ((n as f64 * 0.25).ceil() as usize).min(if tope > 0 { tope } else { usize::MAX });
        let mut h = Vec::with_capacity(k * n);
        for _ in 0..k {
            let f: Vec<f64> = (0..n).map(|_| r.normal()).collect();
            let norma = suma64(n, &|j| f[j] * f[j]).sqrt();
            h.extend(f.iter().map(|v| (v / norma) as f32));
        }
        Self {
            n,
            k,
            h,
            u: vec![0.0; k * n],
            a: vec![0.0; k * k],
            base_al_dia: false,
            lam: vec![0.0; k],
            pot: None,
            potencia: None,
            buf: vec![0.0; LOTE * n],
            nbuf: 0,
            spk: 0.0,
            spk_sin_observar: 0.0,
            syn: 0,
            acotados: 0,
            y: vec![0.0; k],
            z: vec![0.0; k],
            hd: vec![0.0; k * n],
            yf: vec![0.0; k],
            xd: vec![0.0; n],
            freno: vec![0.0; n],
            ht: vec![0.0; k * n],
            yb: vec![0.0; LOTE * k],
            ybt: vec![0.0; LOTE * k],
            c: vec![0.0; k * k],
            dh1: vec![0.0; k * n],
            dh2: vec![0.0; k * n],
        }
    }

    fn base(&mut self) {
        if self.base_al_dia {
            return;
        }
        let n = self.n;
        for (fu, fh) in self.u.chunks_exact_mut(n).zip(self.h.chunks_exact(n)) {
            let norma = suma_cuad_f(fh).sqrt() + 1e-12;
            for (u, h) in fu.iter_mut().zip(fh) {
                *u = *h as f64 / norma;
            }
        }
        dsyrk_inferior(&self.u, n, &mut self.a);
        self.base_al_dia = true;
    }

    /// La traza de la plasticidad de la entrada x (con el 1): los modos fuertes, frenados. Con `observar`, después actualiza las
    /// estadísticas y el circuito; dormida, no. Devuelve los spikes laterales que se cobran.
    pub fn traza(&mut self, x: &[f32], eps: f64, tau_media: f64, observar: bool, xp: &mut [f32]) -> f64 {
        self.base();
        for (a, b) in self.xd.iter_mut().zip(x) {
            *a = *b as f64;
        }
        dgemv(&self.u, &self.xd, &mut self.y);
        resolver_unitaria(&self.a, &mut self.y);
        match self.pot {
            None => xp.copy_from_slice(x),
            Some(pot) => {
                let m = pot / self.n as f64;
                let (num, em) = ((1.0 + eps) * m, eps * m);
                for ((z, y), lam) in self.z.iter_mut().zip(&self.y).zip(&self.lam) {
                    let g = (num / (lam + em)).min(1.0);
                    *z = y * (1.0 - g);
                }
                dgevm(&self.z, &self.u, &mut self.freno);
                for ((p, x), f) in xp.iter_mut().zip(&self.xd).zip(&self.freno) {
                    *p = (x - f) as f32;
                }
            }
        }
        let pot = suma64(self.n, &|i| self.xd[i] * self.xd[i]);
        let nx = pot.sqrt() + 1e-12;
        if !observar {
            // la actividad lateral de la referencia dormida se calcula en f64
            for (a, b) in self.hd.iter_mut().zip(&self.h) {
                *a = *b as f64;
            }
            dgemv(&self.hd, &self.xd, &mut self.y);
            for v in self.y.iter_mut() {
                *v = v.abs();
            }
            let s0 = self.spk_sin_observar;
            self.spk_sin_observar += SPK_POR_UNIDAD * (suma(&self.y) / nx);
            return (self.spk_sin_observar - s0).round_ties_even();
        }
        match self.pot {
            None => {
                for (l, y) in self.lam.iter_mut().zip(&self.y) {
                    *l = y * y;
                }
                self.pot = Some(pot);
            }
            Some(p) => {
                let w = 1.0 - (1.0 - 1.0 / tau_media);
                for (l, y) in self.lam.iter_mut().zip(&self.y) {
                    *l += w * (y * y - *l);
                }
                self.pot = Some(p + w * (pot - p));
            }
        }
        self.potencia = Some(match self.potencia {
            None => pot,
            Some(p) => p + (1.0 - (1.0 - 1e-3)) * (pot - p),
        });
        sgemv(&self.h, x, &mut self.yf);
        for v in self.yf.iter_mut() {
            *v = v.abs();
        }
        let s0 = self.spk;
        self.spk += SPK_POR_UNIDAD * (suma_f(&self.yf) as f64 / nx);
        let s = (self.spk - s0).round_ties_even();
        self.buf[self.nbuf * self.n..(self.nbuf + 1) * self.n].copy_from_slice(x);
        self.nbuf += 1;
        if self.nbuf == LOTE {
            self.nbuf = 0;
            self.hebb();
        }
        s
    }

    /// Un paso de la regla de Sanger sobre las últimas 64 entradas.
    fn hebb(&mut self) {
        let Some(p) = self.potencia.filter(|p| *p != 0.0) else { return };
        let (n, k) = (self.n, self.k);
        trasponer(&self.h, n, &mut self.ht);
        sgemm(&self.buf, &self.ht, n, k, &mut self.yb);
        trasponer(&self.yb, k, &mut self.ybt);
        ssyrk_inferior(&self.ybt, k, &mut self.c);
        sgemm(&self.ybt, &self.buf, LOTE, n, &mut self.dh1);
        sgemm(&self.c, &self.h, k, n, &mut self.dh2);
        let g = ((ALFA / p) / LOTE as f64) as f32;
        for ((h, a), b) in self.h.iter_mut().zip(&self.dh1).zip(&self.dh2) {
            *h += (a - b) * g;
        }
        let mut max = f32::NEG_INFINITY;
        for (f, v) in self.h.chunks_exact(n).zip(self.yf.iter_mut()) {
            *v = suma32(n, &|j| f[j] * f[j]).sqrt();
            max = max.max(*v);
        }
        if max > NORMA_MAX as f32 {
            for (f, v) in self.h.chunks_exact_mut(n).zip(&self.yf) {
                let q = (NORMA_MAX as f32 / v.max(1e-12)).min(1.0);
                f.iter_mut().for_each(|h| *h *= q);
            }
            self.acotados += 1;
        }
        self.syn += (k * n) as u64;
        self.base_al_dia = false;
    }
}
