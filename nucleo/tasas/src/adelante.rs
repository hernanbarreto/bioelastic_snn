//! Mirar adelante (`mundo/adelante.py`): cuánto va a cobrar y cuánto le van a pegar si hace cada acto, a uno, dos y más pasos, aprendido de lo que le pasó, y
//! cuánto le cree.

use crate::azar::Azar;
use crate::mate::Funciones;

/// Con cuántas sinapsis encendidas cada una aprende la mitad.
const MEDIO: f64 = 64.0;
/// El error desde el que enseña siempre.
const FINO: f64 = 0.1;
const NACE: f64 = -2.0;
const OLVIDA: f64 = 0.98;

#[derive(Clone)]
pub struct Adelante {
    n: usize,
    na: usize,
    h: usize,
    eta: f64,
    lento: f64,
    res: f64,
    fuerza: f64,
    azar: Azar,
    /// Par de líneas (el último, el sesgo) x (distancia, cobro o golpe, acto).
    pub w: Vec<f64>,
    /// Distancia x (cobro, golpe) x (error, error de no saber, lo habitual).
    pub medias: Vec<f64>,
    /// Lo que paga un acierto y lo que está en juego.
    pub juego: Vec<f64>,
    /// Lo que cobró y lo que le pegaron en este paso, de 0 a 1 de lo que está en juego.
    cuanto: [f64; 2],
    tope: f64,
    hay: bool,
    l: Vec<(usize, f64)>,
    on: Vec<(usize, f64)>,
    on0: Vec<(usize, f64)>,
    p: Vec<f64>,
    p0: Vec<f64>,
}

impl Adelante {
    #[allow(clippy::too_many_arguments)]
    pub fn nuevo(n: usize, na: usize, h: usize, eta: f64, lento: f64, res: f64, fuerza: f64, semilla: u64) -> Self {
        let (k, pares) = (2 * h * na, n * (n + 1) / 2);
        let mut w = vec![0.0; (pares + 1) * k];
        w[pares * k..].fill(NACE);
        let mut m = Self {
            n,
            na,
            h,
            eta,
            lento,
            res,
            fuerza,
            azar: Azar::nuevo(&[semilla, 5757]),
            w,
            medias: vec![0.0; 6 * h],
            juego: vec![0.0; 2],
            cuanto: [0.0; 2],
            tope: f64::NEG_INFINITY,
            hay: false,
            l: Vec::with_capacity(n),
            on: Vec::new(),
            on0: Vec::new(),
            p: vec![0.0; k],
            p0: vec![0.0; k],
        };
        m.desconfiar();
        m
    }

    pub fn sinapsis(&self) -> usize {
        self.w.len() + self.medias.len() + self.juego.len()
    }

    /// Lo que guarda cada rama.
    pub fn de_cada_rama(&mut self) -> [&mut [f64]; 3] {
        [&mut self.w, &mut self.medias, &mut self.juego]
    }

    /// En lo nuevo, lo que anuncia todavía no vale nada, y lo que está en juego es otra cosa.
    pub fn desconfiar(&mut self) {
        for m in self.medias.chunks_exact_mut(3) {
            (m[0], m[1], m[2]) = (0.25 * self.lento, 0.25 * self.lento, 0.0);
        }
        self.juego[1] = 0.0;
    }

    pub fn olvidar(&mut self) {
        self.hay = false;
        self.p.fill(0.0);
    }

    /// Lo que pasó no fue por lo que eligió: no se aprende.
    pub fn saltear(&mut self) {
        self.hay = false;
    }

    /// Qué le hizo el mundo en este paso, leído en su energía y su gasto.
    pub fn siente(&mut self, e: Option<f64>, antes: Option<f64>, gasto: f64) {
        self.cuanto = [0.0; 2];
        let Some(e) = e else { return };
        let lleno = e >= self.tope;
        self.tope = self.tope.max(e);
        let Some(antes) = antes else { return };
        let da = e - antes + gasto;
        if da.abs() <= 0.01 * gasto {
            return;
        }
        let mut v = da.abs();
        if da > 0.0 {
            self.juego[0] = da.max(self.juego[0] * if lleno { 1.0 } else { OLVIDA });
            v = if lleno { self.juego[0] } else { da };
        }
        self.juego[1] = v.max(self.juego[1]);
        self.cuanto[(da < 0.0) as usize] = v / self.juego[1];
    }

    fn sabe(&self) -> Vec<f64> {
        let mut s = vec![0.0; 2 * self.h];
        for k in 0..2 {
            let mut c = 1.0;
            for h in 0..self.h {
                let m = &self.medias[(h * 2 + k) * 3..];
                c *= (1.0 - m[0] / m[1]).max(0.0);
                s[h * 2 + k] = c;
            }
        }
        s
    }

    /// Llegó una percepción después de `acto`. Devuelve cuántas sinapsis cambiaron.
    pub fn ver(&mut self, x: &[f32], acto: usize, aprende: bool, fx: &Funciones) -> f64 {
        let (na, k) = (self.na, 2 * self.h * self.na);
        std::mem::swap(&mut self.on, &mut self.on0);
        std::mem::swap(&mut self.p, &mut self.p0);
        self.on.clear();
        self.l.clear();
        self.l.extend(x.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(i, v)| (i, *v as f64)));
        for (q, (i, a)) in self.l.iter().enumerate() {
            let fila = i * self.n + i - i * (i + 1) / 2;
            self.on.push((fila, *a));
            self.on.extend(self.l[q + 1..].iter().map(|(j, b)| (fila + j - i, a * b)));
        }
        self.on.push((self.n * (self.n + 1) / 2, 1.0));
        for (j, (i, x)) in self.on.iter().enumerate() {
            for (p, w) in self.p.iter_mut().zip(&self.w[i * k..(i + 1) * k]) {
                *p = if j == 0 { w * x } else { *p + w * x };
            }
        }
        self.p.iter_mut().for_each(|p| *p = -*p);
        fx.exp(&mut self.p);
        self.p.iter_mut().for_each(|p| *p = 1.0 / (1.0 + *p));
        let mut n = 0u64;
        if self.hay {
            let s = self.on0.iter().fold(0.0, |s, (_, x)| s + x * x);
            let (eta, [c, g]) = (self.eta * MEDIO / (MEDIO + s), self.cuanto);
            let suerte = if aprende { self.azar.uniforme01() } else { 0.0 };
            for h in 0..self.h {
                let mut y = [c, g];
                if h > 0 {
                    let (pc, pg) = self.p[(h - 1) * 2 * na..h * 2 * na].split_at(na);
                    let b = (0..na).fold(0, |b, a| if pc[a] - pg[a] > pc[b] - pg[b] { a } else { b });
                    y = [c + (1.0 - c) * (1.0 - g) * pc[b], g + (1.0 - g) * pg[b]];
                }
                for (q, y) in y.into_iter().enumerate() {
                    let u = h * 2 + q;
                    let m = &mut self.medias[u * 3..u * 3 + 3];
                    let (e, d) = (y - self.p0[u * na + acto], y - m[2]);
                    m[0] += self.lento * (e * e - m[0]);
                    m[1] += self.lento * (d * d - m[1]);
                    m[2] += self.lento * d;
                    if !aprende || suerte * FINO >= e.abs() {
                        continue;
                    }
                    let c = eta * e.abs().max(FINO).copysign(e);
                    for (i, x) in &self.on0 {
                        let c = c * x;
                        if c.abs() >= self.res {
                            self.w[i * k + u * na + acto] += c;
                            n += 1;
                        }
                    }
                }
            }
        }
        self.hay = true;
        n as f64
    }

    /// Le resta a cada acto lo que anuncia de menos que el mejor, si importa, tanto como le cree.
    pub fn prefiere(&self, logit: &mut [f64]) {
        if !self.hay || self.juego[1] <= 0.0 {
            return;
        }
        let s = self.sabe();
        let (min, max) = logit.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), l| (a.min(*l), b.max(*l)));
        let f = self.fuerza * (max - min);
        let us: Vec<f64> = (0..self.na)
            .map(|a| {
                let mut u = 0.0;
                for (k, v) in [1.0, -1.0].into_iter().enumerate() {
                    let mut ant = 0.0;
                    for h in 0..self.h {
                        let q = self.p[(h * 2 + k) * self.na + a];
                        u += v * s[h * 2 + k] * (q - ant);
                        ant = q;
                    }
                }
                u
            })
            .collect();
        let yerra = (self.medias[0] + self.medias[3]).sqrt();
        let mejor = us.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (l, u) in logit.iter_mut().zip(&us) {
            *l += f * (u - mejor + yerra).min(0.0);
        }
    }
}
