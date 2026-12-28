//! Una red densa chica con retropropagación, en 32 bits, y Adam. Todos los pesos en un solo vector: los optimizadores no saben de capas.

use nucleo_tasas::azar::Azar;

#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Act {
    Relu,
    Tanh,
    /// LeakyReLU con 0.01.
    Fuga,
    Dsilu,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Nace {
    /// `nn.Linear` de PyTorch: uniforme en ±1/√entradas, también los umbrales.
    Torch,
    /// Stable-Baselines3 en PPO: ortogonal, ganancia √2 en las ocultas y la dada en la salida, umbrales en 0.
    Orto(f32),
    /// Uniforme en ±1/√entradas con esta fracción de cada fila en 0, y umbrales en 0 (Elsayed et al. 2024).
    Rala(f32),
}

const FRANJA: usize = 16;

#[inline]
pub fn punto(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; FRANJA];
    let (ca, cb) = (a.chunks_exact(FRANJA), b.chunks_exact(FRANJA));
    let r: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..FRANJA {
            s[i] += x[i] * y[i];
        }
    }
    s.iter().sum::<f32>() + r
}

#[inline]
fn sumar(y: &mut [f32], k: f32, x: &[f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += k * x;
    }
}

#[derive(Clone)]
pub struct Red {
    pub forma: Vec<usize>,
    act: Act,
    /// Normaliza cada oculta (LayerNorm sin pesos) antes de la activación.
    norma: bool,
    pub p: Vec<f32>,
}

/// Lo que una pasada deja para volver.
#[derive(Clone, Default)]
pub struct Cinta {
    a: Vec<Vec<f32>>,
    d: Vec<Vec<f32>>,
    y: Vec<Vec<f32>>,
    sigma: Vec<f32>,
    dz: Vec<f32>,
    da: Vec<f32>,
}

impl Cinta {
    pub fn salida(&self) -> &[f32] {
        self.a.last().unwrap()
    }
}

impl Red {
    pub fn nueva(forma: Vec<usize>, act: Act, norma: bool, nace: Nace, rng: &mut Azar) -> Self {
        let n = forma.windows(2).map(|f| (f[0] + 1) * f[1]).sum();
        let mut r = Self { forma, act, norma, p: vec![0.0; n] };
        let capas = r.capas();
        for l in 0..capas {
            let (ni, no) = (r.forma[l], r.forma[l + 1]);
            let w = r.des(l);
            let lim = 1.0 / (ni as f64).sqrt();
            match nace {
                Nace::Torch => r.p[w..w + (ni + 1) * no].iter_mut().for_each(|x| *x = rng.uniforme(-lim, lim) as f32),
                Nace::Orto(g) => {
                    let g = if l + 1 == capas { g } else { 2f32.sqrt() };
                    ortogonal(&mut r.p[w..w + ni * no], ni, no, g, rng)
                }
                Nace::Rala(q) => r.ralear(l, q as f64, rng),
            }
        }
        r
    }

    /// Los pesos de la capa l, uniformes, con esa fracción de las entradas de cada neurona en 0.
    pub fn ralear(&mut self, l: usize, fraccion: f64, rng: &mut Azar) {
        let (ni, no, w) = (self.forma[l], self.forma[l + 1], self.des(l));
        let lim = 1.0 / (ni as f64).sqrt();
        let ceros = ((fraccion * ni as f64).ceil() as usize).min(ni);
        let mut idx: Vec<usize> = (0..ni).collect();
        for j in 0..no {
            for i in 0..ni {
                self.p[w + i * no + j] = rng.uniforme(-lim, lim) as f32;
            }
            barajar(&mut idx, rng);
            for &i in &idx[..ceros] {
                self.p[w + i * no + j] = 0.0;
            }
        }
    }

    pub fn capas(&self) -> usize {
        self.forma.len() - 1
    }

    /// Dónde empieza la capa l: los pesos por entrada, y después los umbrales.
    fn des(&self, l: usize) -> usize {
        self.forma.windows(2).take(l).map(|f| (f[0] + 1) * f[1]).sum()
    }

    pub fn adelante<'a>(&self, x: &[f32], c: &'a mut Cinta) -> &'a [f32] {
        let n = self.capas();
        if c.a.len() != n + 1 {
            c.a = self.forma.iter().map(|k| vec![0.0; *k]).collect();
            c.d = c.a.clone();
            c.y = c.a.clone();
            c.sigma = vec![1.0; n + 1];
        }
        c.a[0].copy_from_slice(x);
        let mut w = 0;
        for l in 0..n {
            let (ni, no) = (self.forma[l], self.forma[l + 1]);
            let (pesos, b) = self.p[w..w + (ni + 1) * no].split_at(ni * no);
            w += (ni + 1) * no;
            let (antes, resto) = c.a.split_at_mut(l + 1);
            let z = &mut resto[0];
            z.copy_from_slice(b);
            for (v, f) in antes[l].iter().zip(pesos.chunks_exact(no)) {
                if *v != 0.0 {
                    sumar(z, *v, f);
                }
            }
            if l + 1 == n {
                break;
            }
            if self.norma {
                let k = no as f32;
                let m = z.iter().sum::<f32>() / k;
                let s = (z.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / k + 1e-5).sqrt();
                z.iter_mut().for_each(|v| *v = (*v - m) / s);
                c.sigma[l + 1] = s;
                c.y[l + 1].copy_from_slice(z);
            }
            activar(self.act, z, &mut c.d[l + 1]);
        }
        c.salida()
    }

    /// Suma en g el gradiente de Σ dsal·salida en el punto de la última pasada.
    pub fn atras(&self, c: &mut Cinta, dsal: &[f32], g: &mut [f32]) {
        c.dz.clear();
        c.dz.extend_from_slice(dsal);
        for l in (0..self.capas()).rev() {
            let (ni, no, w) = (self.forma[l], self.forma[l + 1], self.des(l));
            let (gw, gb) = g[w..w + (ni + 1) * no].split_at_mut(ni * no);
            sumar(gb, 1.0, &c.dz);
            for (v, f) in c.a[l].iter().zip(gw.chunks_exact_mut(no)) {
                if *v != 0.0 {
                    sumar(f, *v, &c.dz);
                }
            }
            if l == 0 {
                break;
            }
            c.da.clear();
            c.da.extend(self.p[w..w + ni * no].chunks_exact(no).zip(&c.d[l]).map(|(f, d)| if *d == 0.0 { 0.0 } else { d * punto(f, &c.dz) }));
            if self.norma {
                let k = ni as f32;
                let m = c.da.iter().sum::<f32>() / k;
                let q = punto(&c.da, &c.y[l]) / k;
                for (d, y) in c.da.iter_mut().zip(&c.y[l]) {
                    *d = (*d - m - y * q) / c.sigma[l];
                }
            }
            std::mem::swap(&mut c.dz, &mut c.da);
        }
    }
}

fn activar(act: Act, z: &mut [f32], d: &mut [f32]) {
    for (z, d) in z.iter_mut().zip(d) {
        (*z, *d) = match act {
            Act::Relu => (z.max(0.0), (*z > 0.0) as u8 as f32),
            Act::Fuga => if *z > 0.0 { (*z, 1.0) } else { (0.01 * *z, 0.01) },
            Act::Tanh => {
                let t = z.tanh();
                (t, 1.0 - t * t)
            }
            Act::Dsilu => {
                let s = 1.0 / (1.0 + (-*z).exp());
                let ds = s * (1.0 - s);
                (s * (1.0 + *z * (1.0 - s)), ds * (1.0 + *z * (1.0 - s)) + s * ((1.0 - s) - *z * ds))
            }
        };
    }
}

pub fn barajar(x: &mut [usize], rng: &mut Azar) {
    for i in (1..x.len()).rev() {
        x.swap(i, rng.entero(i + 1));
    }
}

/// Filas o columnas ortonormales, las que quepan, por la ganancia.
fn ortogonal(w: &mut [f32], ni: usize, no: usize, g: f32, rng: &mut Azar) {
    let (k, n) = (ni.min(no), ni.max(no));
    let mut q: Vec<Vec<f64>> = Vec::new();
    while q.len() < k {
        let mut v: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        for _ in 0..2 {
            for u in &q {
                let c: f64 = u.iter().zip(&v).map(|(a, b)| a * b).sum();
                v.iter_mut().zip(u).for_each(|(a, b)| *a -= c * b);
            }
        }
        let s = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        if s > 1e-6 {
            v.iter_mut().for_each(|a| *a /= s);
            q.push(v);
        }
    }
    for i in 0..ni {
        for j in 0..no {
            w[i * no + j] = g * if ni <= no { q[i][j] } else { q[j][i] } as f32;
        }
    }
}

#[derive(Clone)]
pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
    eps: f32,
}

impl Adam {
    pub fn nuevo(n: usize, eps: f32) -> Self {
        Self { m: vec![0.0; n], v: vec![0.0; n], t: 0, eps }
    }

    pub fn paso(&mut self, p: &mut [f32], g: &[f32], lr: f32) {
        self.t += 1;
        let (c1, c2) = (1.0 - 0.9f64.powi(self.t), 1.0 - 0.999f64.powi(self.t));
        let (k, r) = ((lr as f64 / c1) as f32, (1.0 / c2) as f32);
        for (((p, g), m), v) in p.iter_mut().zip(g).zip(&mut self.m).zip(&mut self.v) {
            *m += 0.1 * (g - *m);
            *v += 0.001 * (g * g - *v);
            *p -= k * *m / ((*v * r).sqrt() + self.eps);
        }
    }
}

/// Achica los gradientes si la norma de todos juntos pasa del tope.
pub fn recortar(gs: &mut [&mut [f32]], tope: f32) {
    let n = gs.iter().map(|g| punto(g, g)).sum::<f32>().sqrt();
    if n > tope {
        gs.iter_mut().for_each(|g| g.iter_mut().for_each(|v| *v *= tope / n));
    }
}

/// Las probabilidades de los actos, en p; devuelve la entropía.
pub fn softmax(z: &[f32], p: &mut Vec<f32>) -> f32 {
    let m = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    p.clear();
    p.extend(z.iter().map(|v| (v - m).exp()));
    let s: f32 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= s);
    -p.iter().map(|v| if *v > 0.0 { v * v.ln() } else { 0.0 }).sum::<f32>()
}

pub fn sortear(p: &[f32], rng: &mut Azar) -> usize {
    let u = rng.uniforme01() as f32;
    let mut c = 0.0;
    p.iter().position(|v| {
        c += v;
        u < c
    }).unwrap_or(p.len() - 1)
}

pub fn mayor(z: &[f32]) -> usize {
    (1..z.len()).fold(0, |m, i| if z[i] > z[m] { i } else { m })
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn el_gradiente_es_la_derivada() {
        let mut rng = Azar::nuevo(&[3]);
        for act in [Act::Relu, Act::Tanh, Act::Fuga, Act::Dsilu] {
            for norma in [false, true] {
                let mut r = Red::nueva(vec![5, 7, 6, 3], act, norma, Nace::Torch, &mut rng);
                let x: Vec<f32> = (0..5).map(|_| rng.normal() as f32).collect();
                let d = [0.7, -1.1, 0.4];
                let mut c = Cinta::default();
                r.adelante(&x, &mut c);
                let mut g = vec![0.0; r.p.len()];
                r.atras(&mut c, &d, &mut g);
                let mut mal = 0;
                for i in 0..r.p.len() {
                    let (h, v) = (3e-3, r.p[i]);
                    let mut f = |q| {
                        r.p[i] = q;
                        punto(r.adelante(&x, &mut c), &d)
                    };
                    let n = (f(v + h) - f(v - h)) / (2.0 * h);
                    r.p[i] = v;
                    mal += ((n - g[i]).abs() > 0.02 + 0.02 * g[i].abs()) as usize;
                }
                assert!(mal <= 2, "{act:?} {norma}: {mal} de {}", r.p.len());       // el codo de las rectas puede caer dentro del paso
            }
        }
    }

    #[test]
    fn nace_ortogonal() {
        let r = Red::nueva(vec![8, 5], Act::Tanh, false, Nace::Orto(2.0), &mut Azar::nuevo(&[1]));
        for a in 0..5 {
            for b in 0..5 {
                let s: f32 = (0..8).map(|i| r.p[i * 5 + a] * r.p[i * 5 + b]).sum();
                assert!((s - if a == b { 4.0 } else { 0.0 }).abs() < 1e-4);
            }
        }
    }
}
