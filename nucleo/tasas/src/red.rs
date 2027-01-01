//! La corteza en tasas (`cerebro._RedH3c`): N capas de tamaños cualesquiera. Los pesos de todas las capas van en un solo arreglo por
//! clase (W, b, Y), con el lugar de cada capa en `Forma`: así un lote de vidas es el mismo arreglo con una dimensión más.

use crate::azar::Azar;
use crate::blas::sgemv;
use crate::grande::Grande;
use crate::mate::Funciones;
use crate::suma::{redondear, suma_f};

/// Dónde está cada capa en los arreglos contiguos. Las capas se numeran como en la referencia: 0 la entrada, L la salida.
#[derive(Clone, Debug)]
pub struct Forma {
    pub tam: Vec<usize>,
    /// Inicio de W[l] (tam[l] x tam[l-1]), de b[l] y de Y[l] (tam[l] x tam[l+1]); el índice 0 no se usa.
    pub w: Vec<usize>,
    pub b: Vec<usize>,
    pub y: Vec<usize>,
    /// Inicio de las actividades de cada capa.
    pub e: Vec<usize>,
}

impl Forma {
    pub fn nueva(tam: &[usize]) -> Self {
        assert!(tam.len() >= 2 && tam.iter().all(|&n| n > 0), "la red pide al menos una entrada y una salida");
        let c = tam.len() - 1;
        let acum = |f: &dyn Fn(usize) -> usize, desde: usize, hasta: usize| {
            let mut v = vec![0; desde + 1];
            for l in desde..=hasta {
                let u = *v.last().unwrap();
                v.push(u + f(l));
            }
            v
        };
        Self {
            w: acum(&|l| tam[l] * tam[l - 1], 1, c),
            b: acum(&|l| tam[l], 1, c),
            y: if c > 1 { acum(&|l| tam[l] * tam[l + 1], 1, c - 1) } else { vec![0, 0] },
            e: acum(&|l| tam[l], 0, c),
            tam: tam.to_vec(),
        }
    }

    pub fn capas(&self) -> usize {
        self.tam.len() - 1
    }

    #[inline]
    pub fn rw(&self, l: usize) -> std::ops::Range<usize> {
        self.w[l]..self.w[l + 1]
    }
    #[inline]
    pub fn rb(&self, l: usize) -> std::ops::Range<usize> {
        self.b[l]..self.b[l + 1]
    }
    #[inline]
    pub fn ry(&self, l: usize) -> std::ops::Range<usize> {
        self.y[l]..self.y[l + 1]
    }
    #[inline]
    pub fn re(&self, l: usize) -> std::ops::Range<usize> {
        self.e[l]..self.e[l + 1]
    }
    pub fn n_act(&self) -> usize {
        *self.e.last().unwrap()
    }
    /// Unidades ocultas, todas juntas.
    pub fn ocultas(&self) -> usize {
        self.tam[1..self.capas()].iter().sum()
    }
}

#[derive(Clone)]
pub struct Red {
    pub forma: Forma,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub y: Vec<f32>,
    pub eta: f32,
    pub amp: f32,
    /// Salida en el dominio log-odds (el default) o con la regla de ráfagas.
    pub logodds: bool,
    /// Sin la ráfaga de base: el error de las ocultas, sin recorte.
    pub lineal: bool,
    /// Spikes esperados por unidad con tasa 1.
    pub k_spk: f64,
    /// Los pesos viven afuera (grande.rs), y acá w, b e y quedan vacíos.
    pub grande: Option<Grande>,
}

const GAIN: f32 = 4.0;
const PB: f32 = 0.5;

impl Red {
    pub fn nueva(tam: &[usize], eta: f64, amp: f64, semilla: u64, logodds: bool, lineal: bool) -> Self {
        let forma = Forma::nueva(tam);
        let mut r = Azar::semilla(semilla);
        let c = forma.capas();
        let (mut w, mut y) = (Vec::new(), Vec::new());
        for l in 1..=c {
            let f = (tam[l - 1] as f64).sqrt();
            w.extend((0..tam[l] * tam[l - 1]).map(|_| (r.normal() / f) as f32));
        }
        for l in 1..c {
            let f = (tam[l] as f64).sqrt();
            y.extend((0..tam[l] * tam[l + 1]).map(|_| (r.normal() * 1.0 / f) as f32));
        }
        let b = vec![0.0; tam[1..].iter().sum()];
        let k_spk = 10.0 * if lineal { 1.0 } else { 1.0 + 3.0 * PB as f64 };
        Self { forma, w, b, y, eta: eta as f32, amp: amp as f32, logodds, lineal, k_spk, grande: None }
    }

    /// Las actividades de todas las capas con la entrada que ya está en e[0].
    pub fn propagar(&self, e: &mut [f32], fx: &Funciones) {
        match &self.grande {
            Some(g) => g.propagar(e),
            None => propagar(&self.forma, &self.w, &self.b, e, fx),
        }
    }

    /// Spikes esperados de una propagación: ocultas y salida.
    pub fn spikes(&self, e: &[f32]) -> f64 {
        spikes(&self.forma, self.k_spk, e)
    }

    /// El error de cada capa (d[l] en el lugar de e[l]) cuando llega `simbolo` a la salida de 4.
    pub fn deltas(&self, e: &[f32], simbolo: usize, d: &mut [f32]) {
        let f = &self.forma;
        let c = f.capas();
        let s = f.re(c);
        for (i, (v, x)) in d[s.clone()].iter_mut().zip(&e[s]).enumerate() {
            let t = if i == simbolo { 1.0f32 } else { 0.0 };
            *v = if self.logodds {
                t - x
            } else {
                let h = GAIN * (1.0 - x);
                let p = (PB + self.amp * h * 1.0 * (t - x)).clamp(0.0, 1.0);
                (p - PB) * x / self.amp
            };
        }
        for l in (1..c).rev() {
            let (de, arriba) = d.split_at_mut(f.e[l + 1]);
            let de = &mut de[f.e[l]..];
            sgemv(&self.y[f.ry(l)], &arriba[..f.tam[l + 1]], de);
            for (v, x) in de.iter_mut().zip(&e[f.re(l)]) {
                let h = GAIN * (1.0 - x);
                *v = if self.lineal {
                    h * *v * x
                } else {
                    let p = (PB + self.amp * h * *v).clamp(0.0, 1.0);
                    (p - PB) * x / self.amp
                };
            }
        }
    }

    /// W[l] += eta d x^T y b[l] += eta d x_sesgo, sinapsis por sinapsis si el cambio llega a la resolución. Devuelve cuántas cambian.
    /// `traza` es la entrada de la capa con el 1 del sesgo al final (frenada por modos, o no).
    pub fn aplicar(&mut self, l: usize, d: &[f32], traza: &[f32], res: f32, sesgos: bool) -> u64 {
        let f = &self.forma;
        let n = f.tam[l - 1];
        let (rw, rb) = (f.rw(l), f.rb(l));
        let eta = self.eta;
        let mut total = 0u64;
        for (fila, di) in self.w[rw].chunks_exact_mut(n).zip(d) {
            let mut k = 0u32;
            for (w, x) in fila.iter_mut().zip(&traza[..n]) {
                let u = eta * (di * x);
                let m = u.abs() >= res;
                *w += if m { u } else { 0.0 };
                k += m as u32;
            }
            total += k as u64;
        }
        if sesgos {
            for (b, di) in self.b[rb].iter_mut().zip(d) {
                *b += eta * (di * traza[n]);
            }
        }
        total
    }

    /// Lo mismo, y deja en dw el cambio de cada sinapsis. Con `mas` = (d, traza), suma ese otro producto.
    #[allow(clippy::too_many_arguments)]
    pub fn aplicar_y_anotar(&mut self, l: usize, d: &[f32], traza: &[f32], mas: Option<(&[f32], &[f32])>, res: f32, sesgos: bool, dw: &mut [f32]) -> u64 {
        let f = &self.forma;
        let n = f.tam[l - 1];
        let (rw, rb) = (f.rw(l), f.rb(l));
        let eta = self.eta;
        let u = |i: usize, j: usize| {
            let a = eta * (d[i] * traza[j]);
            mas.map_or(a, |(d2, t2)| a + eta * (d2[i] * t2[j]))
        };
        let mut total = 0u64;
        for (i, (fila, c)) in self.w[rw].chunks_exact_mut(n).zip(dw.chunks_exact_mut(n)).enumerate() {
            for (j, (w, c)) in fila.iter_mut().zip(c).enumerate() {
                let v = u(i, j);
                let m = v.abs() >= res;
                *c = if m { v } else { 0.0 };
                *w += *c;
                total += m as u64;
            }
        }
        if sesgos {
            for (i, b) in self.b[rb].iter_mut().enumerate() {
                *b += u(i, n);
            }
        }
        total
    }
}

/// Una propagación con los pesos w y b.
pub fn propagar(f: &Forma, w: &[f32], b: &[f32], e: &mut [f32], fx: &Funciones) {
    for l in 1..=f.capas() {
        let (abajo, arriba) = e.split_at_mut(f.e[l]);
        let (x, z) = (&abajo[f.e[l - 1]..], &mut arriba[..f.tam[l]]);
        sgemv(&w[f.rw(l)], x, z);
        for (v, b) in z.iter_mut().zip(&b[f.rb(l)]) {
            *v = -(GAIN * (*v + *b) - 2.0);
        }
        fx.exp_f(z);
        for v in z.iter_mut() {
            *v = 1.0 / (1.0 + *v);
        }
    }
}

pub fn spikes(f: &Forma, k_spk: f64, e: &[f32]) -> f64 {
    let mut s = 0f32;
    for l in 1..=f.capas() {
        s += suma_f(&e[f.re(l)]);
    }
    redondear(k_spk * s as f64)
}
