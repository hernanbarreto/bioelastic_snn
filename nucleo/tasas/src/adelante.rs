//! Mirar adelante (`mundo/adelante.py`): qué le va a pasar si hace cada acto, a uno, dos y tres pasos, aprendido de lo que le pasó, y cuánto le cree.

use crate::azar::Azar;
use crate::mate::Funciones;

/// Con cuántas sinapsis encendidas cada una aprende la mitad.
const MEDIO: f64 = 64.0;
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
    pub fuerza: f64,
    /// Lo que está en estudio: (propio, sortea, crece, precisa, norma, fija, importa, medida, juzga, parte, decima).
    como: [bool; 11],
    azar: Azar,
    /// Lo que paga un acierto y lo que cuesta un fallo, si es de cada rama.
    pub juego: Vec<f64>,
    /// Par de líneas (el último, el sesgo) x (distancia, cobro o golpe, acto).
    pub w: Vec<f64>,
    /// Distancia x (cobro, golpe) x (error, error de no saber, lo habitual).
    pub medias: Vec<f64>,
    pasa: i8,
    /// Cuánto cobró y cuánto le pegaron, de 0 a 1 de lo que está en juego.
    cuanto: [f64; 2],
    /// Lo que aconsejó en este paso por acto, su huella, el tamaño habitual del error del crítico, y cuánto le hace caso, de 0 a 1.
    consejo: Vec<f64>,
    huella: f64,
    delta2: f64,
    pub caso: f64,
    mayor: f64,
    pub paga: f64,
    pub cuesta: f64,
    tope: f64,
    hay: bool,
    l: Vec<(usize, f64)>,
    on: Vec<(usize, f64)>,
    on0: Vec<(usize, f64)>,
    p: Vec<f64>,
    p0: Vec<f64>,
}

impl Adelante {
    pub fn nuevo(n: usize, na: usize, h: usize, eta: f64, lento: f64, res: f64, fuerza: f64, como: &str, semilla: u64) -> Self {
        let k = 2 * h * na;
        let pares = n * (n + 1) / 2;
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
            como: ["propio", "sortea", "crece", "precisa", "norma", "fija", "importa", "medida", "juzga", "parte", "decima"].map(|q| como.split(',').any(|c| c == q)),
            azar: Azar::nuevo(&[semilla, 5757]),
            juego: vec![0.0, 0.0, 1.0],
            w,
            l: Vec::with_capacity(n),
            medias: vec![0.0; 6 * h],
            pasa: 0,
            cuanto: [0.0; 2],
            consejo: vec![0.0; na],
            huella: 0.0,
            delta2: 0.0,
            caso: 1.0,
            mayor: 0.0,
            paga: 0.0,
            cuesta: 0.0,
            tope: f64::NEG_INFINITY,
            hay: false,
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

    /// Lo que anuncia todavía no vale nada: las dos medias empiezan iguales.
    pub fn desconfiar(&mut self) {
        self.caso = 1.0;
        self.mayor = 0.0;           // en lo nuevo, lo que está en juego es otra cosa
        for m in self.medias.chunks_exact_mut(3) {
            (m[0], m[1], m[2]) = (0.25 * self.lento, 0.25 * self.lento, 0.0);
        }
    }

    pub fn olvidar(&mut self) {
        self.hay = false;
        self.huella = 0.0;
        self.p.fill(0.0);
    }

    /// Lo que pasó no fue por lo que eligió: no se aprende.
    pub fn saltear(&mut self) {
        self.hay = false;
    }

    /// Qué le hizo el mundo en este paso, leído en su energía y su gasto, y cuánto paga un acierto y cuesta un fallo.
    pub fn siente(&mut self, e: Option<f64>, antes: Option<f64>, gasto: f64) {
        self.pasa = 0;
        self.cuanto = [0.0; 2];
        let Some(e) = e else { return };
        let lleno = e >= self.tope;
        self.tope = self.tope.max(e);
        let Some(antes) = antes else { return };
        let da = e - antes + gasto;
        if da > 0.01 * gasto {
            self.pasa = 1;
            self.paga = da.max(if lleno { self.paga } else { OLVIDA * self.paga });
        } else if da < -0.01 * gasto {
            self.pasa = -1;
            self.cuesta = if self.cuesta == 0.0 { -da } else { self.cuesta + 0.1 * (-da - self.cuesta) };
        }
        if self.como[7] {
            let v = if self.pasa > 0 && lleno { self.paga } else { da.abs() };
            if self.pasa != 0 {
                self.mayor = v.max(self.mayor);
                self.cuanto[(self.pasa < 0) as usize] = v / self.mayor;
            }
        }
    }

    /// Lo que está en juego es de la rama abierta: antes de cambiar se guarda acá, y después se lee.
    pub fn anota_juego(&mut self) {
        self.juego[2] = self.caso;
        if self.como[0] {
            (self.juego[0], self.juego[1]) = (self.paga, if self.como[7] { self.mayor } else { self.cuesta });
        }
    }
    pub fn lee_juego(&mut self) {
        self.caso = self.juego[2];
        if self.como[0] {
            self.paga = self.juego[0];
            *if self.como[7] { &mut self.mayor } else { &mut self.cuesta } = self.juego[1];
        }
    }

    pub fn sabe(&self) -> Vec<f64> {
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
            let medio = if self.como[4] { self.on0.iter().filter(|q| q.0 < self.n * (self.n + 1) / 2).count() as f64 } else { MEDIO };
            let medio = if self.como[4] { (2.0 * medio).sqrt() } else { medio };
            let eta = self.eta * medio / (medio + s);
            let sabe = self.sabe();
            let suerte = if self.como[1] && aprende { self.azar.uniforme01() } else { 0.0 };
            for h in 0..self.h {
                // la distancia que sigue empieza a aprender cuando a la anterior ya se le puede creer
                if self.como[2] && h > 0 && sabe[h * 2 - 2].max(sabe[h * 2 - 1]) <= 0.0 {
                    break;
                }
                let y = if self.como[7] {
                    let [c, g] = self.cuanto;
                    if h == 0 {
                        [c, g]
                    } else {
                        let (pc, pg) = self.p[(h - 1) * 2 * na..h * 2 * na].split_at(na);
                        let b = (0..na).fold(0, |b, a| if pc[a] - pg[a] > pc[b] - pg[b] { a } else { b });
                        [c + (1.0 - c) * (1.0 - g) * pc[b], g + (1.0 - g) * pg[b]]
                    }
                } else if h == 0 {
                    [(self.pasa > 0) as u8 as f64, (self.pasa < 0) as u8 as f64]
                } else if self.pasa < 0 {
                    [0.0, 1.0]
                } else {
                    let (c, g) = self.p[(h - 1) * 2 * na..h * 2 * na].split_at(na);
                    let v = |a: usize| self.paga * c[a] - self.cuesta * g[a];
                    let b = (0..na).fold(0, |b, a| if v(a) > v(b) { a } else { b });
                    [if self.pasa > 0 { 1.0 } else { c[b] }, g[b]]
                };
                for (q, y) in y.into_iter().enumerate() {
                    let u = h * 2 + q;
                    let m = &mut self.medias[u * 3..u * 3 + 3];
                    let (e, d) = (y - self.p0[u * na + acto], y - m[2]);
                    m[0] += self.lento * (e * e - m[0]);
                    m[1] += self.lento * (d * d - m[1]);
                    m[2] += self.lento * d;
                    if !aprende {
                        continue;
                    }
                    // hasta qué error aprende siempre: 1, un cuarto o un décimo
                    let q = if self.como[10] { 10.0 } else if self.como[9] { 4.0 } else { 1.0 };
                    let c = if !self.como[1] {
                        eta * e
                    } else if suerte < q * e.abs() {
                        eta * e.signum() * if q > 1.0 { e.abs().max(1.0 / q) } else { 1.0 }          // aprende tantas veces como se equivoca, y siempre lo mismo
                    } else {
                        continue;
                    };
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

    /// Suma a cada acto lo que anuncia, tanto como le cree.
    pub fn prefiere(&mut self, logit: &mut [f64]) {
        self.consejo.fill(0.0);
        let (paga, cuesta) = if self.como[7] { (1.0, 1.0) } else { (self.paga, self.cuesta) };
        let juego = if self.como[7] && self.mayor == 0.0 { 0.0 } else { paga.max(cuesta) };
        if !self.hay || juego <= 0.0 {
            return;
        }
        let s = self.sabe();
        let (min, max) = logit.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), l| (a.min(*l), b.max(*l)));
        let fuerza = if self.como[3] {
            // cuánto se equivoca, en lo que está en juego: con eso se compara lo que separa a los actos
            let v: f64 = self.medias.chunks_exact(6).map(|m| (self.paga / juego).powi(2) * m[0] + (self.cuesta / juego).powi(2) * m[3]).sum::<f64>() / self.h as f64;
            1.0 / v.max(self.res)
        } else {
            self.fuerza
        };
        let f = if self.como[5] { fuerza } else { fuerza * (max - min) } / juego;
        let mut us = vec![0.0; self.na];
        for (a, u_) in us.iter_mut().enumerate() {
            let mut u = 0.0;
            for (k, v) in [paga, -cuesta].into_iter().enumerate() {
                let mut ant = 0.0;
                for h in 0..self.h {
                    let q = self.p[(h * 2 + k) * self.na + a];
                    u += v * s[h * 2 + k] * (q - ant);
                    ant = q;
                }
            }
            *u_ = u;
        }
        if self.como[6] {
            // solo lo que importa: lo que separa a dos actos menos que lo que suele errar a un paso no los separa
            let e: f64 = (paga * paga * self.medias[0] + cuesta * cuesta * self.medias[3]).sqrt();
            let m = us.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            us.iter_mut().for_each(|u| *u = (*u - m + e).min(0.0));
        }
        let f = if self.como[8] { f * self.caso } else { f };
        for (l, u) in logit.iter_mut().zip(&us) {
            *l += f * u;
        }
        self.consejo = us;
    }

    /// Eligió `a` con estas probabilidades: cuánto más de lo habitual siguió el consejo.
    pub fn eligio(&mut self, a: usize, pi: &[f64], gl: f64) {
        let media: f64 = pi.iter().zip(&self.consejo).map(|(p, u)| p * u).sum();
        self.huella = self.huella * gl + self.consejo[a] - media;
    }

    /// El crítico esperaba otra cosa. Seguir el consejo vale por lo que da de más sobre lo que la red ya esperaba: si da menos, deja de hacerle caso.
    pub fn juzgar(&mut self, delta: f64) {
        if self.como[8] {
            self.delta2 += self.lento * (delta * delta - self.delta2);
            if self.delta2 > 0.0 {
                self.caso = (self.caso + self.eta * delta / self.delta2.sqrt().max(delta.abs()) * self.huella).clamp(0.0, 1.0);
            }
        }
    }
}
