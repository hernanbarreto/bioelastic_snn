//! En estudio: una capa oculta propia del crítico, al lado de su lectura. Aprende en línea y local: cada sinapsis lleva una huella de lo que hizo, y el
//! error del crítico, un solo número para todas, la convierte en cambio.

use crate::azar::Azar;

#[derive(Clone)]
pub struct CapaCritico {
    n: usize,
    eta: (f64, f64),
    w: Vec<f64>,
    b: Vec<f64>,
    sale: Vec<f64>,
    ew: Vec<f64>,
    eb: Vec<f64>,
    es: Vec<f64>,
    x: Vec<f64>,
    h: Vec<f64>,
}

impl CapaCritico {
    /// eta: con cuánto paso aprenden la lectura y las ocultas.
    pub fn nueva(ent: usize, n: usize, eta: (f64, f64), semilla: u64) -> Self {
        let mut r = Azar::nuevo(&[semilla, 9173]);
        let raiz = (ent as f64).sqrt();
        Self {
            n,
            eta,
            w: (0..n * ent).map(|_| r.normal() / raiz * 3.0).collect(),
            b: (0..n).map(|_| r.normal()).collect(),
            sale: vec![0.0; n],
            ew: vec![0.0; n * ent],
            eb: vec![0.0; n],
            es: vec![0.0; n],
            x: vec![0.0; ent],
            h: vec![0.0; n],
        }
    }

    fn activar(&self, x: &[f64], h: &mut [f64]) -> f64 {
        let mut v = 0.0;
        for (i, h) in h.iter_mut().enumerate() {
            let z: f64 = self.w[i * x.len()..(i + 1) * x.len()].iter().zip(x).map(|(a, b)| a * b).sum::<f64>() + self.b[i];
            *h = 1.0 / (1.0 + (-z).exp());
            v += self.sale[i] * *h;
        }
        v
    }

    /// Lo que agrega a lo que el crítico espera, sin tocar nada.
    pub fn valor(&self, x: &[f64]) -> f64 {
        self.activar(&normal(x), &mut vec![0.0; self.n])
    }

    /// Percibe: devuelve lo que agrega. Las huellas se suman al anotar.
    pub fn ver(&mut self, x: &[f64]) -> f64 {
        self.x = normal(x);
        let mut h = std::mem::take(&mut self.h);
        let v = self.activar(&self.x, &mut h);
        self.h = h;
        v
    }

    /// El error del crítico llegó: cambia lo que dejó huella.
    pub fn aprender(&mut self, delta: f64) {
        let kx = self.eta.1 * delta / (1.0 + self.x.iter().map(|v| v * v).sum::<f64>());
        let kh = self.eta.0 * delta / (1.0 + self.h.iter().map(|v| v * v).sum::<f64>());
        self.sale.iter_mut().zip(&self.es).for_each(|(w, e)| *w += kh * e);
        self.w.iter_mut().zip(&self.ew).for_each(|(w, e)| *w += kx * e);
        self.b.iter_mut().zip(&self.eb).for_each(|(w, e)| *w += kx * e);
    }

    /// La huella de lo que acaba de percibir; las de antes se apagan en `k`.
    pub fn anotar(&mut self, k: f64) {
        let m = self.x.len();
        for i in 0..self.n {
            let g = self.sale[i] * self.h[i] * (1.0 - self.h[i]);
            self.es[i] = k * self.es[i] + self.h[i];
            self.eb[i] = k * self.eb[i] + g;
            for (e, x) in self.ew[i * m..(i + 1) * m].iter_mut().zip(&self.x) {
                *e = k * *e + g * x;
            }
        }
    }
}

/// En estudio: el mismo crítico de una capa, pero aparte: valora solo, con su propio horizonte, y repasa transiciones guardadas mientras vive.
#[derive(Clone)]
pub struct CriticoAparte {
    capa: CapaCritico,
    gamma: f64,
    repasos: usize,
    guarda: Vec<(Vec<f64>, f64, Vec<f64>)>,
    sigue: usize,
    azar: Azar,
    antes: Option<Vec<f64>>,
    /// Su error típico (la media del cuadrado): cuánto duda.
    duda2: f64,
}

const GUARDA: usize = 20_000;

impl CriticoAparte {
    pub fn nuevo(ent: usize, n: usize, eta: (f64, f64), gamma: f64, repasos: usize, semilla: u64) -> Self {
        Self { capa: CapaCritico::nueva(ent, n, eta, semilla), gamma, repasos, guarda: Vec::new(), sigue: 0, azar: Azar::nuevo(&[semilla, 9174]), antes: None, duda2: 1.0 }
    }
    pub fn duda(&self) -> f64 {
        self.duda2.sqrt()
    }
    pub fn valor(&self, x: &[f64]) -> f64 {
        self.capa.valor(x)
    }
    /// Llegó x con el premio r: guarda la transición y repasa unas cuantas, al azar entre las últimas.
    pub fn paso(&mut self, x: &[f64], r: f64) {
        let x = normal(x);
        if let Some(a) = self.antes.replace(x.clone()) {
            if self.guarda.len() < GUARDA {
                self.guarda.push((a, r, x));
            } else {
                self.guarda[self.sigue] = (a, r, x);
            }
            self.sigue = (self.sigue + 1) % GUARDA;
        }
        if self.guarda.len() < 100 {
            return;
        }
        let q = &mut self.capa;
        let m = q.x.len();
        let mut h = vec![0.0; q.n];
        for _ in 0..self.repasos {
            let (x, r, y) = &self.guarda[self.azar.entero(self.guarda.len())];
            let v = q.activar(y, &mut h);
            let d = (r + self.gamma * v - q.activar(x, &mut h)).clamp(-5.0, 5.0);
            self.duda2 += 0.001 * (d * d - self.duda2);
            let (kx, kh) = (q.eta.1 * d / 10.0, q.eta.0 * d / (1.0 + h.iter().map(|v| v * v).sum::<f64>()));
            for i in 0..q.n {
                let g = kx * q.sale[i] * h[i] * (1.0 - h[i]);
                q.w[i * m..(i + 1) * m].iter_mut().zip(x).for_each(|(w, x)| *w += g * x);
                q.b[i] += g;
                q.sale[i] += kh * h[i];
            }
        }
    }
}

fn normal(x: &[f64]) -> Vec<f64> {
    let n = x.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-9;
    x.iter().map(|v| 3.0 * v / n).collect()
}
